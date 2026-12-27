use std::collections::{HashMap, HashSet};
use std::collections::hash_map::RandomState;
use std::fs::File;
use std::hash::{BuildHasher, Hasher};
use std::io::{BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use motiq_core::{ColorMetadata, ColorRange};
use motiq_gpu::{primary_gpu_vendor, probe_gpu_adapters};
use motiq_media::{MediaInfo, probe_ffmpeg, probe_media, resolve_ffmpeg_bin, resolve_ffprobe_bin, silent_command};
use motiq_pipeline::{CHECKPOINT_MAX_AGE_SECS, resolve_unique_output_path};
use serde::{Deserialize, Serialize};

const PROXY_MAX_FPS: f64 = 30.0;
const STREAM_BUF_BYTES: usize = 64 * 1024;
const AE_CHUNK_SEC: f64 = 10.0;
const PROXY_CACHE_MAX_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GB auto-LRU cap

static CUTTER_CANCEL: AtomicBool = AtomicBool::new(false);
static CUTTER_GEN: AtomicU64 = AtomicU64::new(0);

static AE_STOP: AtomicBool = AtomicBool::new(false);
static AE_GEN: AtomicU64 = AtomicU64::new(0);
static AE_PRIORITY_CHUNK: AtomicU32 = AtomicU32::new(0);

pub fn cancel_prepare() {
    CUTTER_CANCEL.store(true, Ordering::Release);
}

pub fn stop_ae_cache() {
    AE_STOP.store(true, Ordering::Release);
    AE_GEN.fetch_add(1, Ordering::AcqRel);
}

pub fn set_ae_priority_chunk(chunk_index: u32) {
    AE_PRIORITY_CHUNK.store(chunk_index, Ordering::Release);
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct AeCacheSessionPayload {
    pub cache_id: String,
    pub source_path: String,
    pub quality: String, // "quarter" | "half"
    pub chunk_sec: f64,
    pub duration_sec: f64,
    pub total_chunks: u32,
    pub cached_chunks: Vec<u32>,
    pub has_audio: bool,
    pub mime_codec: String,
    pub chunk_base_url: String,
    pub total_cache_bytes: u64,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct AeCacheChunkEvent {
    pub cache_id: String,
    pub chunk_index: u32,
    pub cached_count: u32,
    pub total_chunks: u32,
    pub chunk_bytes: u64,
    pub total_cache_bytes: u64,
    pub running: bool,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct CutterProgressEvent {
    pub stage: String, // "remux" | "proxy"
    pub target_quality: String, // "full" | "half" | "quarter"
    pub percent: f64,
    pub fps: f64,
    pub speed: String,
    pub message: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PreviewStrategy {
    Direct,
    Remux,
    Proxy,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct CutterMediaPayload {
    pub media_id: String,
    pub source_path: String,
    pub preview_url: String,
    pub is_proxy: bool,
    pub preview_mode: String, // "direct" | "remux" | "proxy"
    pub preview_quality: String, // "full" | "half" | "quarter" | "quarter_window"
    pub preview_offset_sec: f64,
    pub proxy_path: Option<String>,
    pub proxy_size_bytes: u64,
    pub source_size_bytes: u64,
    pub media: MediaInfo,
    pub source_fps_float: f64,
    pub source_ext: String,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct CutterEncodeSettings {
    pub mode: String, // "lossless_copy" | "lightweight" | "high_quality" | "custom"
    pub container: String, // "mp4" | "mkv" | "mov"
    pub codec: String, // "auto" | "h264" | "hevc" | "prores"
    pub encoder_backend: String, // "auto" | "amf" | "nvenc" | "qsv" | "cpu"
    pub crf: u8,
    pub target_height: u32, // 0 = original
    #[serde(default)]
    pub target_fps: f64, // 0 = original
    pub audio_mode: String, // "copy" | "encode_aac" | "mute"
    pub preserve_color: bool,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct CutterExportRequest {
    pub source_path: String,
    pub output_dir: String,
    pub index: u32,
    pub start_sec: f64,
    pub end_sec: f64,
    pub settings: CutterEncodeSettings,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct CutterExportResult {
    pub output_path: String,
    pub size_bytes: u64,
    pub duration_sec: f64,
    pub encoder_used: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct ProxyCacheInfo {
    pub cache_dir: String,
    pub total_bytes: u64,
    pub file_count: u64,
    pub max_age_hours: u64,
}

struct MediaServerState {
    token: String,
    entries: Mutex<HashMap<String, PathBuf>>,
    ae_dirs: Mutex<HashMap<String, PathBuf>>,
    detect_dirs: Mutex<HashMap<String, PathBuf>>,
    scene_dirs: Mutex<HashMap<String, PathBuf>>,
}

struct LocalMediaServer {
    port: u16,
    state: Arc<MediaServerState>,
}

static MEDIA_SERVER: OnceLock<Result<LocalMediaServer, String>> = OnceLock::new();

fn random_hex_128() -> String {
    let mut h1 = RandomState::new().build_hasher();
    let mut h2 = RandomState::new().build_hasher();
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    h1.write_u128(nanos);
    h1.write_u64(pid);
    h2.write_u64(pid.wrapping_mul(0x9e37_79b9_7f4a_7c15));
    h2.write_u128(nanos.rotate_left(17));
    format!("{:016x}{:016x}", h1.finish(), h2.finish())
}

fn ensure_media_server() -> Result<&'static LocalMediaServer, String> {
    let entry = MEDIA_SERVER.get_or_init(|| {
        let listener = TcpListener::bind("127.0.0.1:0")
            .map_err(|e| format!("failed to start local preview server: {e}"))?;
        let port = listener
            .local_addr()
            .map_err(|e| format!("failed to read preview server port: {e}"))?
            .port();
        let state = Arc::new(MediaServerState {
            token: random_hex_128(),
            entries: Mutex::new(HashMap::new()),
            ae_dirs: Mutex::new(HashMap::new()),
            detect_dirs: Mutex::new(HashMap::new()),
            scene_dirs: Mutex::new(HashMap::new()),
        });
        let srv_state = Arc::clone(&state);
        thread::Builder::new()
            .name("motiq-preview-http".to_string())
            .spawn(move || {
                for incoming in listener.incoming() {
                    if let Ok(stream) = incoming {
                        let st = Arc::clone(&srv_state);
                        thread::spawn(move || {
                            let _ = handle_http_connection(stream, &st);
                        });
                    }
                }
            })
            .map_err(|e| format!("failed to spawn preview server thread: {e}"))?;
        Ok(LocalMediaServer { port, state })
    });

    match entry {
        Ok(srv) => Ok(srv),
        Err(msg) => Err(msg.clone()),
    }
}

pub fn register_direct_media_file(media_id: &str, path: PathBuf) -> Result<String, String> {
    register_media_file(media_id, path)
}

fn register_media_file(media_id: &str, path: PathBuf) -> Result<String, String> {
    let srv = ensure_media_server()?;
    if let Ok(mut map) = srv.state.entries.lock() {
        map.insert(media_id.to_string(), path);
    }
    Ok(format!(
        "http://127.0.0.1:{}/media/{}/{}",
        srv.port, srv.state.token, media_id
    ))
}

fn register_ae_cache_dir(cache_id: &str, dir: PathBuf) -> Result<String, String> {
    let srv = ensure_media_server()?;
    if let Ok(mut map) = srv.state.ae_dirs.lock() {
        map.insert(cache_id.to_string(), dir);
    }
    Ok(format!(
        "http://127.0.0.1:{}/ae/{}/{}",
        srv.port, srv.state.token, cache_id
    ))
}

pub fn register_detect_preview_dir(session_id: &str, dir: PathBuf) -> Result<String, String> {
    let srv = ensure_media_server()?;
    if let Ok(mut map) = srv.state.detect_dirs.lock() {
        map.insert(session_id.to_string(), dir);
    }
    Ok(format!(
        "http://127.0.0.1:{}/detect/{}/{}",
        srv.port, srv.state.token, session_id
    ))
}

pub fn register_scene_preview_dir(session_id: &str, dir: PathBuf) -> Result<String, String> {
    let srv = ensure_media_server()?;
    if let Ok(mut map) = srv.state.scene_dirs.lock() {
        map.insert(session_id.to_string(), dir);
    }
    Ok(format!(
        "http://127.0.0.1:{}/scene/{}/{}",
        srv.port, srv.state.token, session_id
    ))
}

fn content_type_for_path(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("bmp") => "image/bmp",
        Some("png") => "image/png",
        Some("mov") => "video/quicktime",
        Some("webm") | Some("mkv") => "video/webm",
        _ => "video/mp4",
    }
}

/// Parses an HTTP `Range: bytes=...` header into an inclusive `(start, end)` byte span.
fn parse_byte_range(header: &str, total_len: u64) -> Option<(u64, u64)> {
    if total_len == 0 {
        return None;
    }
    let trimmed = header.trim();
    let spec = trimmed
        .strip_prefix("bytes=")
        .or_else(|| trimmed.strip_prefix("BYTES="))?;
    // Ignore multi-range specs gracefully (video players use single ranges).
    let first = spec.split(',').next()?.trim();
    let (start_s, end_s) = first.split_once('-')?;

    if start_s.is_empty() {
        let suffix: u64 = end_s.trim().parse().ok()?;
        if suffix == 0 {
            return None;
        }
        let start = total_len.saturating_sub(suffix);
        return Some((start, total_len - 1));
    }

    let start: u64 = start_s.trim().parse().ok()?;
    if start >= total_len {
        return None;
    }
    let end = if end_s.trim().is_empty() {
        total_len - 1
    } else {
        let parsed: u64 = end_s.trim().parse().ok()?;
        if parsed < start {
            return None;
        }
        parsed.min(total_len - 1)
    };
    Some((start, end))
}

fn handle_http_connection(mut stream: TcpStream, state: &MediaServerState) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    let cloned = stream.try_clone()?;
    let mut reader = BufReader::new(cloned);
    let mut buf = vec![0u8; STREAM_BUF_BYTES];
    let mut cached_file: Option<(String, File, u64, &'static str)> = None;

    loop {
        let mut request_line = String::new();
        match reader.read_line(&mut request_line) {
            Ok(0) => return Ok(()),
            Ok(_) => {}
            Err(_) => return Ok(()),
        }
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let target = parts.next().unwrap_or("").to_string();

        let mut range_header: Option<String> = None;
        let mut client_wants_close = false;
        loop {
            let mut line = String::new();
            let n = match reader.read_line(&mut line) {
                Ok(n) => n,
                Err(_) => return Ok(()),
            };
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim();
                let val = v.trim();
                if key.eq_ignore_ascii_case("range") {
                    range_header = Some(val.to_string());
                } else if key.eq_ignore_ascii_case("connection")
                    && val.to_ascii_lowercase().contains("close")
                {
                    client_wants_close = true;
                }
            }
        }

        let conn_hdr = if client_wants_close {
            "close"
        } else {
            "keep-alive"
        };

        if method.eq_ignore_ascii_case("OPTIONS") {
            let resp = format!(
                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Range\r\nContent-Length: 0\r\nConnection: {conn_hdr}\r\n\r\n"
            );
            if stream.write_all(resp.as_bytes()).is_err() || client_wants_close {
                return Ok(());
            }
            continue;
        }

        if !method.eq_ignore_ascii_case("GET") && !method.eq_ignore_ascii_case("HEAD") {
            let _ = stream.write_all(
                b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return Ok(());
        }

        let path_only = target.split('?').next().unwrap_or("");
        let media_prefix = format!("/media/{}/", state.token);
        let ae_prefix = format!("/ae/{}/", state.token);
        let detect_prefix = format!("/detect/{}/", state.token);
        let scene_prefix = format!("/scene/{}/", state.token);

        let resolved: Option<(String, PathBuf)> = if let Some(media_id) =
            path_only.strip_prefix(&media_prefix)
        {
            state
                .entries
                .lock()
                .ok()
                .and_then(|map| map.get(media_id).cloned())
                .map(|p| (format!("m:{media_id}"), p))
        } else if let Some(rest) = path_only.strip_prefix(&ae_prefix) {
            rest.split_once('/').and_then(|(cache_id, idx_str)| {
                let idx: u32 = idx_str.parse().ok()?;
                let dir = state
                    .ae_dirs
                    .lock()
                    .ok()
                    .and_then(|map| map.get(cache_id).cloned())?;
                Some((
                    format!("ae:{cache_id}:{idx}"),
                    dir.join(format!("chunk_{idx:04}.mp4")),
                ))
            })
        } else if let Some(rest) = path_only.strip_prefix(&detect_prefix) {
            rest.split_once('/').and_then(|(session_id, idx_str)| {
                let idx: u32 = idx_str.parse().ok()?;
                let dir = state
                    .detect_dirs
                    .lock()
                    .ok()
                    .and_then(|map| map.get(session_id).cloned())?;
                Some((
                    format!("det:{session_id}:{idx}"),
                    dir.join(format!("f_{idx:06}.jpg")),
                ))
            })
        } else if let Some(rest) = path_only.strip_prefix(&scene_prefix) {
            rest.split_once('/').and_then(|(session_id, idx_str)| {
                let dir = state
                    .scene_dirs
                    .lock()
                    .ok()
                    .and_then(|map| map.get(session_id).cloned())?;
                if let Some(clip_span) = idx_str.strip_prefix("clip_") {
                    let (s_str, e_str) = clip_span.split_once('_')?;
                    let sf: u32 = s_str.parse().ok()?;
                    let ef: u32 = e_str.parse().ok()?;
                    return Some((
                        format!("scnclip:{session_id}:{sf}:{ef}"),
                        dir.join(format!("clip_{sf:06}_{ef:06}.mp4")),
                    ));
                }
                let idx: u32 = idx_str.parse().ok()?;
                let jpg = dir.join(format!("f_{idx:06}.jpg"));
                let bmp = dir.join(format!("f_{idx:06}.bmp"));
                let chosen = if jpg.is_file() {
                    jpg
                } else if bmp.is_file() {
                    bmp
                } else {
                    jpg
                };
                Some((format!("scn:{session_id}:{idx}"), chosen))
            })
        } else {
            None
        };

        let Some((cache_key, file_path)) = resolved else {
            let _ = stream.write_all(
                b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            );
            return Ok(());
        };

        let needs_open = cached_file
            .as_ref()
            .map(|(id, _, _, _)| id != &cache_key)
            .unwrap_or(true);
        if needs_open {
            let file = match File::open(&file_path) {
                Ok(f) => f,
                Err(_) => {
                    let _ = stream.write_all(
                        b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                    );
                    return Ok(());
                }
            };
            let total_len = file.metadata()?.len();
            let mime = content_type_for_path(&file_path);
            cached_file = Some((cache_key, file, total_len, mime));
        }

        let (_, file, total_len, mime) = cached_file.as_mut().expect("cached file set");
        let total_len = *total_len;
        let mime = *mime;

        let (status_line, start, end, is_partial) = if let Some(rh) = range_header.as_deref() {
            match parse_byte_range(rh, total_len) {
                Some((s, e)) => ("HTTP/1.1 206 Partial Content", s, e, true),
                None => {
                    let hdr = format!(
                        "HTTP/1.1 416 Range Not Satisfiable\r\nContent-Range: bytes */{total_len}\r\nContent-Length: 0\r\nConnection: {conn_hdr}\r\n\r\n"
                    );
                    if stream.write_all(hdr.as_bytes()).is_err() || client_wants_close {
                        return Ok(());
                    }
                    continue;
                }
            }
        } else {
            ("HTTP/1.1 200 OK", 0, total_len.saturating_sub(1), false)
        };

        let content_len = if total_len == 0 { 0 } else { end - start + 1 };
        let mut headers = format!(
            "{status_line}\r\nContent-Type: {mime}\r\nAccept-Ranges: bytes\r\nContent-Length: {content_len}\r\nAccess-Control-Allow-Origin: *\r\nCache-Control: no-store\r\nConnection: {conn_hdr}\r\n"
        );
        if is_partial {
            headers.push_str(&format!("Content-Range: bytes {start}-{end}/{total_len}\r\n"));
        }
        headers.push_str("\r\n");

        if stream.write_all(headers.as_bytes()).is_err() {
            return Ok(());
        }
        if method.eq_ignore_ascii_case("HEAD") || content_len == 0 {
            let _ = stream.flush();
            if client_wants_close {
                return Ok(());
            }
            continue;
        }

        file.seek(SeekFrom::Start(start))?;
        let mut remaining = content_len;
        while remaining > 0 {
            let to_read = (remaining as usize).min(buf.len());
            let n = file.read(&mut buf[..to_read])?;
            if n == 0 {
                return Ok(());
            }
            if stream.write_all(&buf[..n]).is_err() {
                return Ok(());
            }
            remaining -= n as u64;
        }
        let _ = stream.flush();
        if client_wants_close {
            return Ok(());
        }
    }
}

pub fn proxy_cache_dir() -> PathBuf {
    if let Some(custom) = std::env::var_os("MOTIQ_PROXY_CACHE_DIR") {
        if !custom.is_empty() {
            return PathBuf::from(custom);
        }
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        PathBuf::from(local).join("Motiq").join("cache").join("proxies")
    } else {
        std::env::temp_dir().join("motiq_proxies")
    }
}

fn dir_size_and_mtime(path: &Path) -> (u64, u64, u64) {
    let Ok(meta) = std::fs::metadata(path) else {
        return (0, 0, 0);
    };
    let self_mt = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    if meta.is_file() {
        return (meta.len(), 1, self_mt);
    }
    let mut bytes = 0u64;
    let mut files = 0u64;
    let mut newest_mt = self_mt;
    let mut stack = vec![path.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for e in entries.flatten() {
            let Ok(ft) = e.file_type() else { continue };
            if ft.is_dir() {
                stack.push(e.path());
            } else if ft.is_file() {
                if let Ok(m) = e.metadata() {
                    bytes = bytes.saturating_add(m.len());
                    files = files.saturating_add(1);
                    if let Some(mt) = m
                        .modified()
                        .ok()
                        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                        .map(|d| d.as_secs())
                    {
                        if mt > newest_mt {
                            newest_mt = mt;
                        }
                    }
                }
            }
        }
    }
    (bytes, files, newest_mt)
}

pub fn prune_expired_proxies() -> u64 {
    let dir = proxy_cache_dir();
    let now_secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    prune_expired_proxies_in_dir(&dir, now_secs, CHECKPOINT_MAX_AGE_SECS, PROXY_CACHE_MAX_BYTES)
}

const MAX_EPHEMERAL_SESSION_DIRS: usize = 6;

fn prune_expired_proxies_in_dir(
    dir: &Path,
    now_secs: u64,
    max_age_secs: u64,
    max_bytes: u64,
) -> u64 {
    let mut freed = 0u64;
    let Ok(entries) = std::fs::read_dir(dir) else {
        return 0;
    };

    let mut survivors: Vec<(PathBuf, u64, u64, bool)> = Vec::new();
    let mut ephemeral_dirs: Vec<(PathBuf, u64, u64)> = Vec::new();
    let mut total_bytes = 0u64;

    for entry in entries.flatten() {
        let path = entry.path();
        let is_dir = entry.file_type().map(|t| t.is_dir()).unwrap_or(false);
        let (sz, _, mtime) = dir_size_and_mtime(&path);
        if now_secs.saturating_sub(mtime) >= max_age_secs {
            let removed = if is_dir {
                std::fs::remove_dir_all(&path).is_ok()
            } else {
                std::fs::remove_file(&path).is_ok()
            };
            if removed {
                freed = freed.saturating_add(sz);
                continue;
            }
        }
        let name = entry.file_name().to_string_lossy().to_string();
        if is_dir && (name.starts_with("detect_") || name.starts_with("scene_")) {
            ephemeral_dirs.push((path, sz, mtime));
        } else {
            total_bytes = total_bytes.saturating_add(sz);
            survivors.push((path, sz, mtime, is_dir));
        }
    }

    // Keep only the newest few ephemeral Detect Frame / Scene Split frame-preview sessions
    // so thousands of temporary preview JPEGs never accumulate across runs.
    if ephemeral_dirs.len() > MAX_EPHEMERAL_SESSION_DIRS {
        ephemeral_dirs.sort_by_key(|(_, _, mt)| *mt);
        let drop_cnt = ephemeral_dirs.len() - MAX_EPHEMERAL_SESSION_DIRS;
        for (path, sz, _) in ephemeral_dirs.drain(0..drop_cnt) {
            if std::fs::remove_dir_all(&path).is_ok() {
                freed = freed.saturating_add(sz);
            }
        }
    }
    for (path, sz, mtime) in ephemeral_dirs {
        total_bytes = total_bytes.saturating_add(sz);
        survivors.push((path, sz, mtime, true));
    }

    // Enforce total proxy disk cap (LRU by newest modification timestamp).
    if total_bytes > max_bytes {
        survivors.sort_by_key(|(_, _, mt, _)| *mt);
        for (path, sz, _, is_dir) in survivors {
            if total_bytes <= max_bytes {
                break;
            }
            let removed = if is_dir {
                std::fs::remove_dir_all(&path).is_ok()
            } else {
                std::fs::remove_file(&path).is_ok()
            };
            if removed {
                total_bytes = total_bytes.saturating_sub(sz);
                freed = freed.saturating_add(sz);
            }
        }
    }
    freed
}

pub fn inspect_proxy_cache() -> ProxyCacheInfo {
    let dir = proxy_cache_dir();
    let (total_bytes, file_count, _) = dir_size_and_mtime(&dir);
    ProxyCacheInfo {
        cache_dir: dir.to_string_lossy().to_string(),
        total_bytes,
        file_count,
        max_age_hours: CHECKPOINT_MAX_AGE_SECS / 3600,
    }
}

pub fn clear_proxy_cache() -> u64 {
    stop_ae_cache();
    let dir = proxy_cache_dir();
    let mut freed = 0u64;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.flatten() {
            let p = entry.path();
            let (sz, _, _) = dir_size_and_mtime(&p);
            let ok = if p.is_dir() {
                std::fs::remove_dir_all(&p).is_ok()
            } else {
                std::fs::remove_file(&p).is_ok()
            };
            if ok {
                freed = freed.saturating_add(sz);
            }
        }
    }
    freed
}

fn fnv1a_proxy_key(path: &Path, size: u64, mtime: u64) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let norm = std::fs::canonicalize(path)
        .unwrap_or_else(|_| path.to_path_buf())
        .to_string_lossy()
        .to_ascii_lowercase();
    for b in norm.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    for v in [size, mtime, 2u64] {
        for b in v.to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0100_0000_01b3);
        }
    }
    format!("{h:016x}")
}

fn target_proxy_height(source_height: u32, quality: &str) -> u32 {
    let raw = match quality {
        "half" => (source_height / 2).clamp(480, 1080),
        _ => (source_height / 4).clamp(360, 540),
    };
    let capped = raw.min(source_height.max(240));
    (capped & !1).max(240)
}

fn choose_preview_strategy(path: &Path, media: &MediaInfo) -> PreviewStrategy {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let codec = media.codec_name.to_ascii_lowercase();
    let pix = media.color.pixel_format.to_ascii_lowercase();
    let is_8bit_420 = pix.starts_with("yuv420p") && media.color.bit_depth <= 8;

    // WebView2 (Edge Chromium) natively decodes H.264/VP9/AV1 8-bit in MP4/WebM via DXVA2/MF
    // with zero file-size or 1080p cap.
    if is_8bit_420 {
        if matches!(ext.as_str(), "mp4" | "m4v")
            && matches!(codec.as_str(), "h264" | "vp9" | "av1")
        {
            return PreviewStrategy::Direct;
        }
        if ext == "webm" && matches!(codec.as_str(), "vp8" | "vp9" | "av1") {
            return PreviewStrategy::Direct;
        }
        // Stream-copy remuxing MKV/MOV/TS into MP4 takes seconds instead of minutes of re-encoding.
        if matches!(ext.as_str(), "mkv" | "mov" | "ts" | "m2ts")
            && matches!(codec.as_str(), "h264" | "vp9" | "av1")
        {
            return PreviewStrategy::Remux;
        }
    }
    PreviewStrategy::Proxy
}

fn pick_proxy_h264_encoder(ffmpeg_bin: &str, ffprobe_bin: &str) -> String {
    let adapters = probe_gpu_adapters();
    let vendor = primary_gpu_vendor(&adapters);
    if let Ok(caps) = probe_ffmpeg(ffmpeg_bin, ffprobe_bin, vendor.as_deref()) {
        // NVENC P1 is vastly faster than CPU; on AMD/Intel integrated GPUs, libx264 ultrafast
        // 480p avoids GPU-encoder stalls and beat h264_amf by ~2x in local benchmarks.
        if caps.recommended.fast_h264_encode == "h264_nvenc" {
            return "h264_nvenc".to_string();
        }
    }
    "libx264".to_string()
}

fn is_prepare_cancelled(req_gen: u64) -> bool {
    CUTTER_CANCEL.load(Ordering::Acquire) || CUTTER_GEN.load(Ordering::Acquire) != req_gen
}

fn run_ffmpeg_with_progress(
    mut cmd: std::process::Command,
    part_path: &Path,
    stage: &str,
    target_quality: &str,
    label_msg: &str,
    duration_sec: f64,
    req_gen: u64,
    on_progress: Arc<dyn Fn(CutterProgressEvent) + Send + Sync>,
) -> Result<(), String> {
    cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn ffmpeg for {stage}: {e}"))?;

    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let stage_owned = stage.to_string();
    let quality_owned = target_quality.to_string();
    let label_owned = label_msg.to_string();
    let on_prog = Arc::clone(&on_progress);

    let reader_handle = stdout.map(|out| {
        thread::spawn(move || {
            let reader = BufReader::new(out);
            let mut fps = 0.0_f64;
            let mut speed = String::new();
            let mut out_time_us = 0_u64;
            let mut last_emit = Instant::now() - Duration::from_secs(1);

            for line in reader.lines().map_while(Result::ok) {
                if let Some((k, v)) = line.split_once('=') {
                    let val = v.trim();
                    match k.trim() {
                        "fps" => {
                            if let Ok(parsed) = val.parse::<f64>() {
                                fps = parsed;
                            }
                        }
                        "speed" => {
                            speed = val.to_string();
                        }
                        "out_time_us" | "out_time_ms" => {
                            if let Ok(parsed) = val.parse::<u64>() {
                                out_time_us = parsed;
                            }
                        }
                        "progress" => {
                            if val == "end" || last_emit.elapsed() >= Duration::from_millis(120) {
                                let elapsed_sec = out_time_us as f64 / 1_000_000.0;
                                let pct = if duration_sec > 0.0 {
                                    (elapsed_sec / duration_sec * 100.0).clamp(0.0, 99.9)
                                } else {
                                    0.0
                                };
                                on_prog(CutterProgressEvent {
                                    stage: stage_owned.clone(),
                                    target_quality: quality_owned.clone(),
                                    percent: if val == "end" { 100.0 } else { pct },
                                    fps,
                                    speed: speed.clone(),
                                    message: label_owned.clone(),
                                });
                                last_emit = Instant::now();
                            }
                        }
                        _ => {}
                    }
                }
            }
        })
    });

    let stderr_handle = stderr.map(|err| {
        thread::spawn(move || {
            let mut buf = String::new();
            let _ = BufReader::new(err).read_to_string(&mut buf);
            buf
        })
    });

    let status = loop {
        if is_prepare_cancelled(req_gen) {
            let _ = child.kill();
            let _ = child.wait();
            if let Some(h) = reader_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            let _ = std::fs::remove_file(part_path);
            return Err("Cancelled by user.".to_string());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => thread::sleep(Duration::from_millis(80)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(part_path);
                return Err(format!("failed waiting on ffmpeg: {e}"));
            }
        }
    };

    if let Some(h) = reader_handle {
        let _ = h.join();
    }
    let stderr_text = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or_default();

    if !status.success() {
        let _ = std::fs::remove_file(part_path);
        return Err(stderr_text.trim().to_string());
    }
    Ok(())
}

fn finalize_part_file(part: &Path, dest: &Path) -> Result<(), String> {
    let len = std::fs::metadata(part).map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        let _ = std::fs::remove_file(part);
        return Err("output file was empty".to_string());
    }
    std::fs::rename(part, dest)
        .or_else(|_| {
            let r = std::fs::copy(part, dest).map(|_| ());
            let _ = std::fs::remove_file(part);
            r
        })
        .map_err(|e| e.to_string())
}

fn build_remux_mp4(
    ffmpeg_bin: &str,
    source: &Path,
    dest: &Path,
    media: &MediaInfo,
    reencode_audio_aac: bool,
    req_gen: u64,
    on_progress: Arc<dyn Fn(CutterProgressEvent) + Send + Sync>,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let part = dest.with_extension("part.mp4");
    let _ = std::fs::remove_file(&part);

    let mut cmd = silent_command(ffmpeg_bin);
    cmd.args(["-y", "-v", "error", "-nostdin", "-nostats", "-progress", "pipe:1"]);
    cmd.arg("-i").arg(source);
    cmd.args(["-map", "0:v:0"]);
    if media.audio_streams > 0 {
        cmd.args(["-map", "0:a:0?", "-c:v", "copy"]);
        if reencode_audio_aac {
            cmd.args(["-c:a", "aac", "-b:a", "96k", "-ac", "2"]);
        } else {
            cmd.args(["-c:a", "copy"]);
        }
    } else {
        cmd.args(["-c:v", "copy", "-an"]);
    }
    // Intentionally omit +faststart on local range-served remuxes so FFmpeg never rewrites
    // multi-GB files twice; Chromium fetches the tail moov atom in one HTTP 206 request.
    cmd.arg(&part);

    run_ffmpeg_with_progress(
        cmd,
        &part,
        "remux",
        "full",
        "Remuxing container (no re-encode)...",
        media.duration_sec.unwrap_or(0.0),
        req_gen,
        on_progress,
    )?;
    finalize_part_file(&part, dest)
}

fn compute_proxy_window(total_dur: f64, center_sec: f64, span_sec: f64) -> (f64, f64) {
    if !total_dur.is_finite() || total_dur <= 0.0 {
        return (0.0, span_sec.max(10.0));
    }
    let span = span_sec.min(total_dur).max(1.0);
    let half = span * 0.5;
    let clamped_center = center_sec.clamp(0.0, total_dur);
    let mut start = (clamped_center - half).max(0.0);
    if start + span > total_dur {
        start = (total_dur - span).max(0.0);
    }
    let start_floor = start.floor();
    let dur = (total_dur - start_floor).min(span).max(1.0);
    (start_floor, dur)
}

fn format_ffmpeg_fps(fps: f64) -> Option<String> {
    if !fps.is_finite() || fps <= 0.0 {
        return None;
    }
    let clamped = fps.clamp(1.0, 240.0);
    if (clamped - 23.976).abs() < 0.01 {
        return Some("24000/1001".to_string());
    }
    if (clamped - 29.97).abs() < 0.01 {
        return Some("30000/1001".to_string());
    }
    if (clamped - 59.94).abs() < 0.01 {
        return Some("60000/1001".to_string());
    }
    if (clamped - clamped.round()).abs() < 1e-4 {
        return Some(format!("{}", clamped.round() as u32));
    }
    Some(format!("{clamped:.3}"))
}

fn build_proxy_chunk_cmd(
    ffmpeg_bin: &str,
    source: &Path,
    out_path: &Path,
    media: &MediaInfo,
    encoder: &str,
    max_height: u32,
    reencode_audio_aac: bool,
    slice: Option<(f64, f64)>,
    threads_arg: &str,
    with_faststart: bool,
) -> std::process::Command {
    let in_matrix = color_matrix_token(&media.color);
    let src_fps = media.r_frame_rate.as_f64();
    let fps_clause = if src_fps > PROXY_MAX_FPS + 0.5 {
        "fps=30,"
    } else {
        ""
    };
    let vf = format!(
        "{fps_clause}scale=-2:'min({max_height},ih)':flags=fast_bilinear:in_color_matrix={in_matrix}:out_color_matrix=bt709,format=yuv420p"
    );

    let mut cmd = silent_command(ffmpeg_bin);
    cmd.args([
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-nostats",
        "-progress",
        "pipe:1",
        "-threads",
        threads_arg,
    ]);
    if let Some((ss, dur)) = slice {
        let ss_arg = format!("{ss:.6}");
        let t_arg = format!("{dur:.6}");
        cmd.args(["-ss", &ss_arg, "-t", &t_arg]);
    }
    cmd.arg("-i").arg(source);
    cmd.args(["-map", "0:v:0"]);
    if media.audio_streams > 0 {
        cmd.args(["-map", "0:a:0?"]);
    }
    cmd.args(["-vf", &vf, "-c:v", encoder]);

    match encoder {
        "h264_nvenc" => {
            cmd.args(["-preset", "p1", "-rc", "vbr", "-cq", "29", "-g", "10", "-bf", "0"]);
        }
        "h264_amf" => {
            cmd.args([
                "-usage",
                "transcoding",
                "-rc",
                "cqp",
                "-qp_i",
                "29",
                "-qp_p",
                "29",
                "-quality",
                "speed",
                "-g",
                "10",
                "-bf",
                "0",
            ]);
        }
        "h264_qsv" => {
            cmd.args(["-global_quality", "29", "-g", "10", "-bf", "0"]);
        }
        _ => {
            cmd.args([
                "-preset",
                "ultrafast",
                "-tune",
                "fastdecode",
                "-crf",
                "29",
                "-g",
                "10",
                "-bf",
                "0",
            ]);
        }
    }

    if media.audio_streams > 0 {
        if reencode_audio_aac {
            cmd.args(["-c:a", "aac", "-b:a", "64k", "-ac", "2", "-ar", "48000"]);
        } else {
            cmd.args(["-c:a", "copy"]);
        }
    } else {
        cmd.arg("-an");
    }
    if with_faststart {
        cmd.args(["-movflags", "+faststart"]);
    }
    cmd.arg(out_path);
    cmd
}

fn build_proxy_mp4(
    ffmpeg_bin: &str,
    source: &Path,
    dest: &Path,
    media: &MediaInfo,
    encoder: &str,
    quality: &str,
    max_height: u32,
    reencode_audio_aac: bool,
    slice: Option<(f64, f64)>,
    req_gen: u64,
    on_progress: Arc<dyn Fn(CutterProgressEvent) + Send + Sync>,
) -> Result<(), String> {
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let part = dest.with_extension("part.mp4");
    let _ = std::fs::remove_file(&part);

    let total_dur = slice
        .map(|(_, d)| d)
        .unwrap_or_else(|| media.duration_sec.unwrap_or(0.0));
    let label = match quality {
        "half" => format!("Building Half ({max_height}p) proxy..."),
        "quarter_window" => format!("Building Quarter ±1m ({max_height}p) proxy..."),
        _ => format!("Building Quarter ({max_height}p) proxy..."),
    };

    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let worker_count: usize = if encoder == "libx264" && total_dur >= 60.0 && cores >= 6 {
        3
    } else {
        1
    };

    if worker_count == 1 {
        let cmd = build_proxy_chunk_cmd(
            ffmpeg_bin,
            source,
            &part,
            media,
            encoder,
            max_height,
            reencode_audio_aac,
            slice,
            "0",
            true,
        );
        run_ffmpeg_with_progress(
            cmd,
            &part,
            "proxy",
            quality,
            &label,
            total_dur,
            req_gen,
            on_progress,
        )?;
        return finalize_part_file(&part, dest);
    }

    // Parallel multi-worker proxy build: splits timeline into equal slices to saturate
    // high-core CPUs when decoding tile-limited 4K VP9/H.264, then stream-copy concats.
    let base_start = slice.map(|(s, _)| s).unwrap_or(0.0);
    let chunk_dur = total_dur / worker_count as f64;
    let threads_per_worker = (cores / worker_count).clamp(2, 4).to_string();

    let progress_state = Arc::new(Mutex::new((
        vec![0.0_f64; worker_count],
        vec![0.0_f64; worker_count],
        Instant::now() - Duration::from_secs(1),
    )));
    let failed_flag = Arc::new(AtomicBool::new(false));
    let mut chunk_paths = Vec::with_capacity(worker_count);
    let mut handles = Vec::with_capacity(worker_count);

    for idx in 0..worker_count {
        let c_start = base_start + idx as f64 * chunk_dur;
        let c_dur = if idx + 1 == worker_count {
            (base_start + total_dur - c_start).max(0.5)
        } else {
            chunk_dur
        };
        let chunk_path = dest.with_extension(format!("chunk{idx}.mp4"));
        let _ = std::fs::remove_file(&chunk_path);
        chunk_paths.push(chunk_path.clone());

        let ff = ffmpeg_bin.to_string();
        let src_p = source.to_path_buf();
        let media_c = media.clone();
        let enc_c = encoder.to_string();
        let thr_c = threads_per_worker.clone();
        let qual_c = quality.to_string();
        let lbl_c = label.clone();
        let prog_st = Arc::clone(&progress_state);
        let on_prog = Arc::clone(&on_progress);
        let fail_c = Arc::clone(&failed_flag);

        handles.push(thread::spawn(move || -> Result<(), String> {
            let cmd = build_proxy_chunk_cmd(
                &ff,
                &src_p,
                &chunk_path,
                &media_c,
                &enc_c,
                max_height,
                reencode_audio_aac,
                Some((c_start, c_dur)),
                &thr_c,
                false,
            );
            let qual_cb = qual_c.clone();
            let lbl_cb = lbl_c.clone();
            let worker_cb = Arc::new(move |ev: CutterProgressEvent| {
                if let Ok(mut guard) = prog_st.lock() {
                    guard.0[idx] = ev.percent;
                    guard.1[idx] = ev.fps;
                    if guard.2.elapsed() >= Duration::from_millis(140) {
                        let avg_pct = guard.0.iter().sum::<f64>() / worker_count as f64;
                        let total_fps = guard.1.iter().sum::<f64>();
                        guard.2 = Instant::now();
                        on_prog(CutterProgressEvent {
                            stage: "proxy".to_string(),
                            target_quality: qual_cb.clone(),
                            percent: avg_pct.clamp(0.0, 99.0),
                            fps: total_fps,
                            speed: format!("{worker_count}x parallel"),
                            message: lbl_cb.clone(),
                        });
                    }
                }
            });
            let res = run_ffmpeg_with_progress(
                cmd,
                &chunk_path,
                "proxy",
                quality_tag_from_str(&qual_c),
                &lbl_c,
                c_dur,
                req_gen,
                worker_cb,
            );
            if res.is_err() {
                fail_c.store(true, Ordering::Release);
            }
            res
        }));
    }

    let mut first_err: Option<String> = None;
    for h in handles {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if first_err.is_none() {
                    first_err = Some(e);
                }
            }
            Err(_) => {
                if first_err.is_none() {
                    first_err = Some("parallel proxy worker panicked".to_string());
                }
            }
        }
    }

    if let Some(err) = first_err {
        for p in &chunk_paths {
            let _ = std::fs::remove_file(p);
        }
        return Err(err);
    }
    if is_prepare_cancelled(req_gen) || failed_flag.load(Ordering::Acquire) {
        for p in &chunk_paths {
            let _ = std::fs::remove_file(p);
        }
        return Err("Cancelled by user.".to_string());
    }

    let list_path = dest.with_extension("concat.txt");
    let mut list_body = String::new();
    for p in &chunk_paths {
        let escaped = p.to_string_lossy().replace('\'', "'\\''");
        list_body.push_str(&format!("file '{escaped}'\n"));
    }
    std::fs::write(&list_path, list_body).map_err(|e| e.to_string())?;

    let mut concat_cmd = silent_command(ffmpeg_bin);
    concat_cmd
        .args(["-y", "-v", "error", "-nostdin", "-f", "concat", "-safe", "0", "-i"])
        .arg(&list_path)
        .args(["-c", "copy", "-movflags", "+faststart"])
        .arg(&part);
    let concat_out = concat_cmd
        .output()
        .map_err(|e| format!("failed to concat proxy chunks: {e}"))?;

    let _ = std::fs::remove_file(&list_path);
    for p in &chunk_paths {
        let _ = std::fs::remove_file(p);
    }

    if !concat_out.status.success() {
        let _ = std::fs::remove_file(&part);
        return Err(String::from_utf8_lossy(&concat_out.stderr).trim().to_string());
    }
    finalize_part_file(&part, dest)
}

fn quality_tag_from_str(q: &str) -> &str {
    match q {
        "half" => "half",
        "quarter_window" => "quarter_window",
        "full" => "full",
        _ => "quarter",
    }
}

pub fn prepare_cutter_media(
    source_path: &str,
    preview_quality: &str,
    window_center_sec: Option<f64>,
    on_progress: Arc<dyn Fn(CutterProgressEvent) + Send + Sync>,
) -> Result<CutterMediaPayload, String> {
    let req_gen = CUTTER_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    CUTTER_CANCEL.store(false, Ordering::Release);

    let _ = prune_expired_proxies();
    let src = PathBuf::from(source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", src.display()));
    }
    let meta = std::fs::metadata(&src).map_err(|e| e.to_string())?;
    let source_size_bytes = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let ffprobe_bin = resolve_ffprobe_bin();
    let media = probe_media(&ffprobe_bin, &src).map_err(|e| e.to_string())?;
    let source_fps_float = media.r_frame_rate.as_f64();
    let source_ext = src
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "mp4".to_string());

    let key = fnv1a_proxy_key(&src, source_size_bytes, mtime);
    let requested = match preview_quality {
        "half" => "half",
        "quarter" => "quarter",
        "quarter_window" => "quarter_window",
        _ => "full",
    };
    let strategy = if requested == "full" {
        choose_preview_strategy(&src, &media)
    } else {
        PreviewStrategy::Proxy
    };

    let (
        preview_file,
        preview_mode,
        resolved_quality,
        preview_offset_sec,
        proxy_path,
        proxy_size_bytes,
    ) = match strategy {
        PreviewStrategy::Direct => (
            src.clone(),
            "direct".to_string(),
            "full".to_string(),
            0.0,
            None,
            0,
        ),
        PreviewStrategy::Remux => {
            let cache = proxy_cache_dir();
            let target = cache.join(format!("remux_{key}.mp4"));
            if !target.is_file()
                || std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0) == 0
            {
                on_progress(CutterProgressEvent {
                    stage: "remux".to_string(),
                    target_quality: "full".to_string(),
                    percent: 0.0,
                    fps: 0.0,
                    speed: String::new(),
                    message: "Remuxing container (no re-encode)...".to_string(),
                });
                let first = build_remux_mp4(
                    &ffmpeg_bin,
                    &src,
                    &target,
                    &media,
                    false,
                    req_gen,
                    Arc::clone(&on_progress),
                );
                if let Err(err) = first {
                    if is_prepare_cancelled(req_gen) {
                        return Err("Cancelled by user.".to_string());
                    }
                    build_remux_mp4(
                        &ffmpeg_bin,
                        &src,
                        &target,
                        &media,
                        true,
                        req_gen,
                        Arc::clone(&on_progress),
                    )
                    .map_err(|e2| format!("remux failed ({err}; audio aac retry: {e2})"))?;
                }
            }
            let psz = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
            (
                target.clone(),
                "remux".to_string(),
                "full".to_string(),
                0.0,
                Some(target.to_string_lossy().to_string()),
                psz,
            )
        }
        PreviewStrategy::Proxy => {
            let eff_q = match requested {
                "half" => "half",
                "quarter_window" => "quarter_window",
                _ => "quarter",
            };
            let max_h = target_proxy_height(media.height, eff_q);
            let cache = proxy_cache_dir();
            let (slice_opt, offset_sec, target) = if eff_q == "quarter_window" {
                let total_d = media.duration_sec.unwrap_or(120.0);
                let (w_start, w_dur) =
                    compute_proxy_window(total_d, window_center_sec.unwrap_or(0.0), 120.0);
                let fname = format!(
                    "proxy_qwin_{key}_{}s_{}s.mp4",
                    w_start as u64, w_dur.round() as u64
                );
                (Some((w_start, w_dur)), w_start, cache.join(fname))
            } else {
                (None, 0.0, cache.join(format!("proxy_{eff_q}_{key}.mp4")))
            };

            if !target.is_file()
                || std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0) == 0
            {
                let init_msg = match eff_q {
                    "half" => format!("Building Half ({max_h}p) proxy..."),
                    "quarter_window" => format!("Building Quarter ±1m ({max_h}p) proxy..."),
                    _ => format!("Building Quarter ({max_h}p) proxy..."),
                };
                on_progress(CutterProgressEvent {
                    stage: "proxy".to_string(),
                    target_quality: eff_q.to_string(),
                    percent: 0.0,
                    fps: 0.0,
                    speed: String::new(),
                    message: init_msg,
                });
                let primary_enc = pick_proxy_h264_encoder(&ffmpeg_bin, &ffprobe_bin);
                let first = build_proxy_mp4(
                    &ffmpeg_bin,
                    &src,
                    &target,
                    &media,
                    &primary_enc,
                    eff_q,
                    max_h,
                    true,
                    slice_opt,
                    req_gen,
                    Arc::clone(&on_progress),
                );
                if let Err(err) = first {
                    if is_prepare_cancelled(req_gen) {
                        return Err("Cancelled by user.".to_string());
                    }
                    if primary_enc != "libx264" {
                        build_proxy_mp4(
                            &ffmpeg_bin,
                            &src,
                            &target,
                            &media,
                            "libx264",
                            eff_q,
                            max_h,
                            true,
                            slice_opt,
                            req_gen,
                            Arc::clone(&on_progress),
                        )
                        .map_err(|e2| {
                            format!("proxy build failed ({primary_enc}: {err}; libx264: {e2})")
                        })?;
                    } else {
                        return Err(format!("proxy build failed: {err}"));
                    }
                }
            }
            let psz = std::fs::metadata(&target).map(|m| m.len()).unwrap_or(0);
            (
                target.clone(),
                "proxy".to_string(),
                eff_q.to_string(),
                offset_sec,
                Some(target.to_string_lossy().to_string()),
                psz,
            )
        }
    };

    let is_proxy = preview_mode != "direct";
    let media_id = match (preview_mode.as_str(), resolved_quality.as_str()) {
        ("direct", _) => format!("src_{key}"),
        ("remux", _) => format!("rmx_{key}"),
        (_, "half") => format!("pxh_{key}"),
        (_, "quarter_window") => format!("pxw_{key}_{}", preview_offset_sec as u64),
        _ => format!("pxq_{key}"),
    };
    let preview_url = register_media_file(&media_id, preview_file)?;

    Ok(CutterMediaPayload {
        media_id,
        source_path: src.to_string_lossy().to_string(),
        preview_url,
        is_proxy,
        preview_mode,
        preview_quality: resolved_quality,
        preview_offset_sec,
        proxy_path,
        proxy_size_bytes,
        source_size_bytes,
        media,
        source_fps_float,
        source_ext,
    })
}

fn resolve_cut_encoder(
    ffmpeg_bin: &str,
    ffprobe_bin: &str,
    codec: &str,
    backend: &str,
    is_hdr: bool,
) -> String {
    if codec == "prores" {
        return "prores_ks".to_string();
    }
    let eff_codec = match codec {
        "h264" | "hevc" => codec,
        _ => {
            if is_hdr {
                "hevc"
            } else {
                "h264"
            }
        }
    };
    let eff_backend = if backend == "auto" {
        let adapters = probe_gpu_adapters();
        let vendor = primary_gpu_vendor(&adapters);
        if let Ok(caps) = probe_ffmpeg(ffmpeg_bin, ffprobe_bin, vendor.as_deref()) {
            let fast = caps.recommended.fast_h264_encode;
            if fast.contains("nvenc") {
                "nvenc".to_string()
            } else if fast.contains("amf") {
                "amf".to_string()
            } else if fast.contains("qsv") {
                "qsv".to_string()
            } else {
                "cpu".to_string()
            }
        } else {
            "cpu".to_string()
        }
    } else {
        backend.to_string()
    };

    match (eff_codec, eff_backend.as_str()) {
        ("hevc", "amf") => "hevc_amf".to_string(),
        ("hevc", "nvenc") => "hevc_nvenc".to_string(),
        ("hevc", "qsv") => "hevc_qsv".to_string(),
        ("hevc", _) => "libx265".to_string(),
        (_, "amf") => "h264_amf".to_string(),
        (_, "nvenc") => "h264_nvenc".to_string(),
        (_, "qsv") => "h264_qsv".to_string(),
        _ => "libx264".to_string(),
    }
}

fn color_matrix_token(color: &ColorMetadata) -> &'static str {
    match color
        .color_space
        .as_deref()
        .map(|s| s.to_ascii_lowercase())
        .as_deref()
    {
        Some("bt2020nc" | "bt2020ncl" | "bt2020c" | "bt2020") => "bt2020",
        Some("smpte170m" | "bt470bg" | "fcc") => "bt601",
        _ => "bt709",
    }
}

fn run_cut_reencode(
    ffmpeg_bin: &str,
    src: &Path,
    out: &Path,
    media: &MediaInfo,
    start: f64,
    dur: f64,
    encoder: &str,
    crf: u8,
    target_height: u32,
    target_fps: f64,
    audio_mode: &str,
    preserve_color: bool,
) -> Result<(), String> {
    let ext = out
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "mp4".to_string());
    let is_mp4_mov = ext == "mp4" || ext == "mov";
    let is_mkv = ext == "mkv";
    let is_hdr = media.color.is_hdr();

    let mut cmd = silent_command(ffmpeg_bin);
    let ss_arg = format!("{start:.6}");
    let t_arg = format!("{dur:.6}");
    cmd.args(["-y", "-v", "error", "-nostdin", "-threads", "0"]);
    cmd.args(["-ss", &ss_arg, "-i"]).arg(src);
    cmd.args(["-t", &t_arg]);
    cmd.args(["-map", "0:v:0"]);

    if media.audio_streams > 0 && audio_mode != "mute" {
        cmd.args(["-map", "0:a?"]);
    }
    if is_mkv && media.subtitle_streams > 0 {
        cmd.args(["-map", "0:s?"]);
    }

    let out_pix_fmt = if encoder == "prores_ks" {
        "yuv422p10le"
    } else if is_hdr && (encoder.contains("hevc") || encoder.contains("x265")) {
        if encoder.contains("amf") || encoder.contains("nvenc") || encoder.contains("qsv") {
            "p010le"
        } else {
            "yuv420p10le"
        }
    } else {
        "yuv420p"
    };

    let mut filters = Vec::new();
    if let Some(fps_str) = format_ffmpeg_fps(target_fps) {
        filters.push(format!("fps={fps_str}"));
    }
    if target_height > 0 && target_height != media.height {
        let h_even = (target_height & !1).max(2);
        filters.push(format!("scale=-2:{h_even}:flags=lanczos"));
    }
    if preserve_color {
        let mat = color_matrix_token(&media.color);
        let range = match media.color.color_range {
            ColorRange::Full => "pc",
            ColorRange::Limited | ColorRange::Unknown => "tv",
        };
        filters.push(format!(
            "scale=in_color_matrix={mat}:out_color_matrix={mat}:in_range={range}:out_range={range},format={out_pix_fmt}"
        ));
    } else {
        filters.push(format!("format={out_pix_fmt}"));
    }
    cmd.args(["-vf", &filters.join(",")]);
    cmd.args(["-c:v", encoder]);

    let crf_clamped = crf.clamp(10, 35);
    let crf_str = crf_clamped.to_string();
    match encoder {
        "libx264" => {
            cmd.args(["-preset", "veryfast", "-profile:v", "high", "-crf", &crf_str]);
        }
        "libx265" => {
            cmd.args(["-preset", "superfast", "-crf", &crf_str]);
        }
        "h264_amf" | "hevc_amf" => {
            let qp = crf_clamped.clamp(16, 40).to_string();
            cmd.args([
                "-usage",
                "transcoding",
                "-rc",
                "cqp",
                "-qp_i",
                &qp,
                "-qp_p",
                &qp,
                "-quality",
                "balanced",
            ]);
        }
        "h264_nvenc" | "hevc_nvenc" => {
            cmd.args(["-preset", "p4", "-rc", "vbr", "-cq", &crf_str]);
        }
        "h264_qsv" | "hevc_qsv" => {
            cmd.args(["-global_quality", &crf_str]);
        }
        "prores_ks" => {
            cmd.args(["-profile:v", "3"]);
        }
        _ => {
            cmd.args(["-crf", &crf_str]);
        }
    }

    if preserve_color && encoder != "prores_ks" {
        for arg in media.color.to_ffmpeg_encode_args() {
            cmd.arg(arg);
        }
    }

    if media.audio_streams > 0 {
        match audio_mode {
            "mute" => {
                cmd.arg("-an");
            }
            "encode_aac" => {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            }
            _ => {
                // AAC/MP3 copies cleanly into MP4; PCM from ProRes MOV needs AAC when writing MP4.
                let needs_aac = ext == "mp4" && media.codec_name.eq_ignore_ascii_case("prores");
                if needs_aac {
                    cmd.args(["-c:a", "aac", "-b:a", "192k"]);
                } else {
                    cmd.args(["-c:a", "copy"]);
                }
            }
        }
    }
    if is_mkv && media.subtitle_streams > 0 {
        cmd.args(["-c:s", "copy"]);
    }
    if is_mp4_mov {
        if encoder.contains("hevc") || encoder.contains("x265") {
            cmd.args(["-tag:v", "hvc1"]);
        }
        cmd.args(["-movflags", "+faststart"]);
    }
    cmd.arg(out);

    let output = cmd
        .output()
        .map_err(|e| format!("failed to run ffmpeg for clip export: {e}"))?;
    if !output.status.success() {
        let _ = std::fs::remove_file(out);
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    let len = std::fs::metadata(out).map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        let _ = std::fs::remove_file(out);
        return Err("exported clip is empty".to_string());
    }
    Ok(())
}

pub fn export_cutter_clip(req: CutterExportRequest) -> Result<CutterExportResult, String> {
    let start = req.start_sec.max(0.0);
    let end = req.end_sec;
    if !start.is_finite() || !end.is_finite() || end <= start + 0.01 {
        return Err("Out point must be greater than In point.".to_string());
    }
    let dur = end - start;
    let src = PathBuf::from(&req.source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", src.display()));
    }

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let ffprobe_bin = resolve_ffprobe_bin();
    let media = probe_media(&ffprobe_bin, &src).map_err(|e| e.to_string())?;

    let src_ext = src
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| "mp4".to_string());
    let needs_resize =
        req.settings.target_height > 0 && req.settings.target_height != media.height;
    let mode = if req.settings.mode == "lossless_copy" && needs_resize {
        "high_quality"
    } else {
        req.settings.mode.as_str()
    };
    let (eff_codec, eff_crf, eff_height) = match mode {
        "lightweight" => ("h264", 22u8, req.settings.target_height),
        "high_quality" => (
            if req.settings.codec == "prores" {
                "prores"
            } else {
                "h264"
            },
            15u8,
            req.settings.target_height,
        ),
        _ => (
            req.settings.codec.as_str(),
            req.settings.crf,
            req.settings.target_height,
        ),
    };

    // Lossless stream copy preserves the source codec, so keep its container extension
    // to prevent incompatible muxing (e.g. ProRes into MP4).
    let out_ext = if mode == "lossless_copy" {
        src_ext.clone()
    } else if eff_codec == "prores" {
        "mov".to_string()
    } else {
        match req.settings.container.as_str() {
            "mkv" => "mkv".to_string(),
            "mov" => "mov".to_string(),
            _ => "mp4".to_string(),
        }
    };

    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("clip");
    let out_dir = if req.output_dir.trim().is_empty() {
        src.parent().unwrap_or_else(|| Path::new(".")).to_path_buf()
    } else {
        PathBuf::from(req.output_dir.trim())
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;

    let raw_out = out_dir.join(format!("{stem}_clip_{:02}.{out_ext}", req.index.max(1)));
    let out_path = resolve_unique_output_path(&raw_out, false);

    if mode == "lossless_copy" {
        let mut cmd = silent_command(&ffmpeg_bin);
        let ss_arg = format!("{start:.6}");
        let to_arg = format!("{end:.6}");
        cmd.args([
            "-y",
            "-v",
            "error",
            "-nostdin",
            "-ss",
            &ss_arg,
            "-to",
            &to_arg,
            "-i",
        ])
        .arg(&src)
        .args(["-map", "0:v:0"]);
        if media.audio_streams > 0 && req.settings.audio_mode != "mute" {
            cmd.args(["-map", "0:a?"]);
        }
        if out_ext == "mkv" && media.subtitle_streams > 0 {
            cmd.args(["-map", "0:s?"]);
        }
        cmd.args(["-c:v", "copy"]);
        if media.audio_streams > 0 && req.settings.audio_mode != "mute" {
            if req.settings.audio_mode == "encode_aac" {
                cmd.args(["-c:a", "aac", "-b:a", "192k"]);
            } else {
                cmd.args(["-c:a", "copy"]);
            }
        }
        if out_ext == "mkv" && media.subtitle_streams > 0 {
            cmd.args(["-c:s", "copy"]);
        }
        cmd.args(["-avoid_negative_ts", "make_zero"]);
        if out_ext == "mp4" || out_ext == "mov" {
            cmd.args(["-movflags", "+faststart"]);
        }
        cmd.arg(&out_path);

        let output = cmd
            .output()
            .map_err(|e| format!("failed to run ffmpeg for lossless cut: {e}"))?;
        if !output.status.success() {
            let _ = std::fs::remove_file(&out_path);
            return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
        }
        let size_bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
        return Ok(CutterExportResult {
            output_path: out_path.to_string_lossy().to_string(),
            size_bytes,
            duration_sec: dur,
            encoder_used: "copy (lossless)".to_string(),
        });
    }

    let primary_enc = resolve_cut_encoder(
        &ffmpeg_bin,
        &ffprobe_bin,
        eff_codec,
        &req.settings.encoder_backend,
        media.color.is_hdr(),
    );

    let mut used_enc = primary_enc.clone();
    if let Err(err) = run_cut_reencode(
        &ffmpeg_bin,
        &src,
        &out_path,
        &media,
        start,
        dur,
        &primary_enc,
        eff_crf,
        eff_height,
        req.settings.target_fps,
        &req.settings.audio_mode,
        req.settings.preserve_color,
    ) {
        let fallback = if primary_enc.contains("hevc") {
            "libx265"
        } else {
            "libx264"
        };
        if primary_enc != fallback && primary_enc != "prores_ks" {
            run_cut_reencode(
                &ffmpeg_bin,
                &src,
                &out_path,
                &media,
                start,
                dur,
                fallback,
                eff_crf,
                eff_height,
                req.settings.target_fps,
                &req.settings.audio_mode,
                req.settings.preserve_color,
            )
            .map_err(|e2| format!("export failed ({primary_enc}: {err}; {fallback}: {e2})"))?;
            used_enc = fallback.to_string();
        } else {
            return Err(format!("export failed ({primary_enc}): {err}"));
        }
    }

    let size_bytes = std::fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    Ok(CutterExportResult {
        output_path: out_path.to_string_lossy().to_string(),
        size_bytes,
        duration_sec: dur,
        encoder_used: used_enc,
    })
}

fn scan_ae_cached_chunks(dir: &Path, total_chunks: u32) -> (Vec<u32>, u64) {
    let mut found = Vec::new();
    let mut total_bytes = 0u64;
    if let Ok(entries) = std::fs::read_dir(dir) {
        for entry in entries.flatten() {
            let name = entry.file_name();
            let s = name.to_string_lossy();
            if let Some(rest) = s.strip_prefix("chunk_").and_then(|r| r.strip_suffix(".mp4")) {
                if let Ok(idx) = rest.parse::<u32>() {
                    if idx < total_chunks {
                        let sz = entry.metadata().map(|m| m.len()).unwrap_or(0);
                        if sz > 0 {
                            found.push(idx);
                            total_bytes = total_bytes.saturating_add(sz);
                        }
                    }
                }
            }
        }
    }
    found.sort_unstable();
    (found, total_bytes)
}

fn pick_next_ae_chunk(
    total_chunks: u32,
    priority: u32,
    cached: &HashSet<u32>,
    in_flight: &HashSet<u32>,
) -> Option<u32> {
    if total_chunks == 0 {
        return None;
    }
    let start = priority.min(total_chunks - 1);
    for offset in 0..total_chunks {
        let idx = (start + offset) % total_chunks;
        if !cached.contains(&idx) && !in_flight.contains(&idx) {
            return Some(idx);
        }
    }
    None
}

fn encode_ae_chunk(
    ffmpeg_bin: &str,
    input_file: &Path,
    dest: &Path,
    media: &MediaInfo,
    max_height: u32,
    chunk_index: u32,
    total_dur: f64,
    threads_arg: &str,
    ae_gen: u64,
) -> Result<u64, String> {
    let start = chunk_index as f64 * AE_CHUNK_SEC;
    let dur = (total_dur - start).min(AE_CHUNK_SEC).max(0.25);
    let part = dest.with_extension("part.mp4");
    let _ = std::fs::remove_file(&part);

    let in_matrix = color_matrix_token(&media.color);
    let src_fps = media.r_frame_rate.as_f64();
    let fps_clause = if src_fps > PROXY_MAX_FPS + 0.5 {
        "fps=30,"
    } else {
        ""
    };
    let vf = format!(
        "{fps_clause}scale=-2:'min({max_height},ih)':flags=fast_bilinear:in_color_matrix={in_matrix}:out_color_matrix=bt709,format=yuv420p"
    );

    let mut cmd = silent_command(ffmpeg_bin);
    let ss_arg = format!("{start:.6}");
    let t_arg = format!("{dur:.6}");
    cmd.args([
        "-y",
        "-v",
        "error",
        "-nostdin",
        "-threads",
        threads_arg,
        "-ss",
        &ss_arg,
        "-t",
        &t_arg,
        "-i",
    ])
    .arg(input_file)
    .args(["-map", "0:v:0"]);
    if media.audio_streams > 0 {
        cmd.args(["-map", "0:a:0?"]);
    }
    cmd.args([
        "-vf",
        &vf,
        "-c:v",
        "libx264",
        "-profile:v",
        "baseline",
        "-level",
        "4.0",
        "-preset",
        "ultrafast",
        "-tune",
        "fastdecode",
        "-crf",
        "29",
        "-g",
        "10",
        "-bf",
        "0",
    ]);
    if media.audio_streams > 0 {
        cmd.args(["-c:a", "aac", "-b:a", "64k", "-ac", "2", "-ar", "48000"]);
    } else {
        cmd.arg("-an");
    }
    cmd.args([
        "-avoid_negative_ts",
        "make_zero",
        "-movflags",
        "+frag_keyframe+empty_moov+default_base_moof",
    ])
    .arg(&part);

    cmd.stdout(Stdio::null()).stderr(Stdio::piped());
    let mut child = cmd
        .spawn()
        .map_err(|e| format!("failed to spawn ffmpeg for AE chunk {chunk_index}: {e}"))?;

    let status = loop {
        if AE_STOP.load(Ordering::Acquire) || AE_GEN.load(Ordering::Acquire) != ae_gen {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_file(&part);
            return Err("stopped".to_string());
        }
        match child.try_wait() {
            Ok(Some(st)) => break st,
            Ok(None) => thread::sleep(Duration::from_millis(60)),
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                let _ = std::fs::remove_file(&part);
                return Err(e.to_string());
            }
        }
    };

    if !status.success() {
        let mut stderr_msg = String::new();
        if let Some(mut err) = child.stderr.take() {
            let _ = err.read_to_string(&mut stderr_msg);
        }
        let _ = std::fs::remove_file(&part);
        return Err(stderr_msg.trim().to_string());
    }
    finalize_part_file(&part, dest)?;
    Ok(std::fs::metadata(dest).map(|m| m.len()).unwrap_or(0))
}

fn prepare_ae_session_meta(
    source_path: &str,
    quality: &str,
) -> Result<(AeCacheSessionPayload, PathBuf, PathBuf, MediaInfo, u32), String> {
    let src = PathBuf::from(source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", src.display()));
    }
    let meta = std::fs::metadata(&src).map_err(|e| e.to_string())?;
    let source_size_bytes = meta.len();
    let mtime = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let ffprobe_bin = resolve_ffprobe_bin();
    let media = probe_media(&ffprobe_bin, &src).map_err(|e| e.to_string())?;
    let duration_sec = media.duration_sec.unwrap_or(0.0);
    if duration_sec <= 0.1 {
        return Err("Video duration unavailable for Green Bar disk cache.".to_string());
    }

    let eff_q = if quality == "half" { "half" } else { "quarter" };
    let key = fnv1a_proxy_key(&src, source_size_bytes, mtime);
    let cache_id = format!("ae_{eff_q}_{key}");
    let cache_dir = proxy_cache_dir().join(&cache_id);
    std::fs::create_dir_all(&cache_dir).map_err(|e| e.to_string())?;

    // Clean any interrupted .part.mp4 from prior runs while keeping every finished chunk.
    if let Ok(entries) = std::fs::read_dir(&cache_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.ends_with(".part.mp4"))
                .unwrap_or(false)
            {
                let _ = std::fs::remove_file(&p);
            }
        }
    }

    let total_chunks = ((duration_sec / AE_CHUNK_SEC).ceil() as u32).max(1);
    let (cached_chunks, total_cache_bytes) = scan_ae_cached_chunks(&cache_dir, total_chunks);
    let has_audio = media.audio_streams > 0;
    let mime_codec = if has_audio {
        r#"video/mp4; codecs="avc1.42E028, mp4a.40.2""#.to_string()
    } else {
        r#"video/mp4; codecs="avc1.42E028""#.to_string()
    };
    let chunk_base_url = register_ae_cache_dir(&cache_id, cache_dir.clone())?;

    // Prefer already-remuxed MP4 when present so chunk seeking uses MP4's O(1) sample table.
    let remux_candidate = proxy_cache_dir().join(format!("remux_{key}.mp4"));
    let input_file = if remux_candidate.is_file()
        && std::fs::metadata(&remux_candidate).map(|m| m.len()).unwrap_or(0) > 0
    {
        remux_candidate
    } else {
        src
    };

    let max_h = target_proxy_height(media.height, eff_q);
    let payload = AeCacheSessionPayload {
        cache_id,
        source_path: source_path.to_string(),
        quality: eff_q.to_string(),
        chunk_sec: AE_CHUNK_SEC,
        duration_sec,
        total_chunks,
        cached_chunks,
        has_audio,
        mime_codec,
        chunk_base_url,
        total_cache_bytes,
    };
    Ok((payload, cache_dir, input_file, media, max_h))
}

pub fn inspect_ae_cache(source_path: &str, quality: &str) -> Result<AeCacheSessionPayload, String> {
    let (payload, _, _, _, _) = prepare_ae_session_meta(source_path, quality)?;
    Ok(payload)
}

pub fn start_ae_cache(
    source_path: &str,
    quality: &str,
    priority_chunk: u32,
    on_chunk: Arc<dyn Fn(AeCacheChunkEvent) + Send + Sync>,
) -> Result<AeCacheSessionPayload, String> {
    let _ = prune_expired_proxies();
    let ae_gen = AE_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    AE_STOP.store(false, Ordering::Release);
    AE_PRIORITY_CHUNK.store(priority_chunk, Ordering::Release);

    let (payload, cache_dir, input_file, media, max_h) =
        prepare_ae_session_meta(source_path, quality)?;

    let total_chunks = payload.total_chunks;
    if payload.cached_chunks.len() as u32 >= total_chunks {
        return Ok(payload);
    }

    let cached_set: HashSet<u32> = payload.cached_chunks.iter().copied().collect();
    let shared = Arc::new(Mutex::new((
        cached_set,
        HashSet::<u32>::new(),
        payload.total_cache_bytes,
    )));
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let worker_count: usize = if cores >= 8 { 2 } else { 1 };
    let threads_per_worker = (cores / worker_count).clamp(2, 4).to_string();
    let active_workers = Arc::new(AtomicU32::new(worker_count as u32));

    for w in 0..worker_count {
        let ff = ffmpeg_bin.clone();
        let inp = input_file.clone();
        let cdir = cache_dir.clone();
        let med = media.clone();
        let thr = threads_per_worker.clone();
        let st = Arc::clone(&shared);
        let cb = Arc::clone(&on_chunk);
        let rem_workers = Arc::clone(&active_workers);
        let cid = payload.cache_id.clone();
        let dur_sec = payload.duration_sec;

        let _ = thread::Builder::new()
            .name(format!("motiq-ae-cache-{w}"))
            .spawn(move || {
                loop {
                    if AE_STOP.load(Ordering::Acquire) || AE_GEN.load(Ordering::Acquire) != ae_gen {
                        break;
                    }
                    let next_idx = {
                        let Ok(mut guard) = st.lock() else { break };
                        let prio = AE_PRIORITY_CHUNK.load(Ordering::Acquire);
                        let (ref cached, ref mut in_flight, _) = *guard;
                        let picked = pick_next_ae_chunk(total_chunks, prio, cached, in_flight);
                        if let Some(i) = picked {
                            in_flight.insert(i);
                        }
                        picked
                    };
                    let Some(idx) = next_idx else {
                        break;
                    };

                    let dest = cdir.join(format!("chunk_{idx:04}.mp4"));
                    let res = encode_ae_chunk(
                        &ff,
                        &inp,
                        &dest,
                        &med,
                        max_h,
                        idx,
                        dur_sec,
                        &thr,
                        ae_gen,
                    );

                    match res {
                        Ok(bytes) => {
                            let (cached_count, total_bytes, done_all) = {
                                let Ok(mut guard) = st.lock() else { break };
                                guard.1.remove(&idx);
                                guard.0.insert(idx);
                                guard.2 = guard.2.saturating_add(bytes);
                                let cc = guard.0.len() as u32;
                                (cc, guard.2, cc >= total_chunks)
                            };
                            cb(AeCacheChunkEvent {
                                cache_id: cid.clone(),
                                chunk_index: idx,
                                cached_count,
                                total_chunks,
                                chunk_bytes: bytes,
                                total_cache_bytes: total_bytes,
                                running: !done_all,
                            });
                        }
                        Err(_) => {
                            if let Ok(mut guard) = st.lock() {
                                guard.1.remove(&idx);
                            }
                            if AE_STOP.load(Ordering::Acquire)
                                || AE_GEN.load(Ordering::Acquire) != ae_gen
                            {
                                break;
                            }
                        }
                    }
                }

                if rem_workers.fetch_sub(1, Ordering::AcqRel) == 1 {
                    let (cc, tb) = st
                        .lock()
                        .map(|g| (g.0.len() as u32, g.2))
                        .unwrap_or((0, 0));
                    cb(AeCacheChunkEvent {
                        cache_id: cid,
                        chunk_index: u32::MAX,
                        cached_count: cc,
                        total_chunks,
                        chunk_bytes: 0,
                        total_cache_bytes: tb,
                        running: false,
                    });
                }
            });
    }

    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_byte_range_handles_standard_and_edge_cases() {
        assert_eq!(parse_byte_range("bytes=0-10", 100), Some((0, 10)));
        assert_eq!(parse_byte_range("bytes=50-", 100), Some((50, 99)));
        assert_eq!(parse_byte_range("bytes=-25", 100), Some((75, 99)));
        assert_eq!(parse_byte_range("bytes=0-500", 100), Some((0, 99)));
        assert_eq!(parse_byte_range("bytes=100-120", 100), None);
        assert_eq!(parse_byte_range("bytes=20-10", 100), None);
        assert_eq!(parse_byte_range("bytes=0-0", 0), None);
    }

    #[test]
    fn preview_strategy_prefers_direct_and_remux_before_proxy() {
        let mut media = MediaInfo {
            path: "a.mp4".to_string(),
            format_name: "mp4".to_string(),
            duration_sec: Some(699.0),
            width: 3840,
            height: 2160,
            codec_name: "h264".to_string(),
            r_frame_rate: motiq_core::RationalFps::new(60, 1).unwrap(),
            avg_frame_rate: None,
            is_vfr: false,
            estimated_frames: Some(41940),
            color: ColorMetadata {
                pixel_format: "yuv420p".to_string(),
                bit_depth: 8,
                color_space: Some("bt709".to_string()),
                color_transfer: Some("bt709".to_string()),
                color_primaries: Some("bt709".to_string()),
                color_range: ColorRange::Limited,
                mastering_display: None,
                content_light_level: None,
            },
            audio_streams: 1,
            subtitle_streams: 0,
            attachment_streams: 0,
        };
        assert_eq!(choose_preview_strategy(Path::new("a.mp4"), &media), PreviewStrategy::Direct);
        media.codec_name = "vp9".to_string();
        assert_eq!(choose_preview_strategy(Path::new("a.mkv"), &media), PreviewStrategy::Remux);
        assert_eq!(choose_preview_strategy(Path::new("a.webm"), &media), PreviewStrategy::Direct);
        media.codec_name = "prores".to_string();
        assert_eq!(choose_preview_strategy(Path::new("a.mov"), &media), PreviewStrategy::Proxy);
        assert_eq!(target_proxy_height(2160, "half"), 1080);
        assert_eq!(target_proxy_height(2160, "quarter"), 540);
        assert_eq!(target_proxy_height(1080, "half"), 540);
        assert_eq!(target_proxy_height(1080, "quarter"), 360);
        assert_eq!(format_ffmpeg_fps(0.0), None);
        assert_eq!(format_ffmpeg_fps(23.976).as_deref(), Some("24000/1001"));
        assert_eq!(format_ffmpeg_fps(29.97).as_deref(), Some("30000/1001"));
        assert_eq!(format_ffmpeg_fps(30.0).as_deref(), Some("30"));
        assert_eq!(format_ffmpeg_fps(59.94).as_deref(), Some("60000/1001"));
        assert_eq!(compute_proxy_window(3600.0, 1200.0, 120.0), (1140.0, 120.0));
        assert_eq!(compute_proxy_window(3600.0, 10.0, 120.0), (0.0, 120.0));
        assert_eq!(compute_proxy_window(3600.0, 3590.0, 120.0), (3480.0, 120.0));

        let mut cached = HashSet::new();
        cached.insert(5);
        cached.insert(6);
        let mut inflight = HashSet::new();
        inflight.insert(7);
        assert_eq!(pick_next_ae_chunk(10, 5, &cached, &inflight), Some(8));
        assert_eq!(pick_next_ae_chunk(10, 9, &cached, &inflight), Some(9));
        cached.insert(9);
        cached.insert(8);
        assert_eq!(pick_next_ae_chunk(10, 8, &cached, &inflight), Some(0));
    }

    #[test]
    fn prune_expired_proxies_deletes_old_files_and_folders_and_keeps_fresh() {
        let root = std::env::temp_dir().join(format!("motiq_prune_test_{}", random_hex_128()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let old_file = root.join("old_remux.mp4");
        std::fs::write(&old_file, vec![1u8; 1024]).unwrap();

        let old_ae_dir = root.join("ae_deadbeef_quarter");
        std::fs::create_dir_all(&old_ae_dir).unwrap();
        std::fs::write(old_ae_dir.join("chunk_0000.mp4"), vec![2u8; 2048]).unwrap();

        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();

        // Simulate 49 hours later (> 48h expiry): both file and folder must be removed.
        let freed = prune_expired_proxies_in_dir(
            &root,
            now_secs + CHECKPOINT_MAX_AGE_SECS + 3600,
            CHECKPOINT_MAX_AGE_SECS,
            PROXY_CACHE_MAX_BYTES,
        );
        assert_eq!(freed, 3072);
        assert!(!old_file.exists());
        assert!(!old_ae_dir.exists());

        // Fresh files stay when within 48h and under byte cap.
        let fresh_file = root.join("fresh_proxy.mp4");
        std::fs::write(&fresh_file, vec![3u8; 512]).unwrap();
        let freed_fresh = prune_expired_proxies_in_dir(
            &root,
            now_secs + 60,
            CHECKPOINT_MAX_AGE_SECS,
            PROXY_CACHE_MAX_BYTES,
        );
        assert_eq!(freed_fresh, 0);
        assert!(fresh_file.exists());

        let _ = std::fs::remove_dir_all(&root);
    }
}
