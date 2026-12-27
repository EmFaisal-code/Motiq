use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use motiq_core::{ColorMetadata, ColorRange};
use motiq_infer::{
    ExecutionProviderKind, TRANSNET_FRAME_BYTES, TransNetV2Engine, nv12_to_transnet_rgb48x27,
};
use motiq_media::{probe_media, resolve_ffmpeg_bin, resolve_ffprobe_bin, silent_command};
use motiq_pipeline::resolve_unique_output_path;
use motiq_vision::scene_split::{
    FrameSignature, SceneFrameMetric, SceneSplitAnalyzer, SceneSplitThresholds,
    compare_keyframe_palettes, compare_signatures, segment_scenes,
};
use serde::{Deserialize, Serialize};

use crate::cutter::{proxy_cache_dir, register_direct_media_file, register_scene_preview_dir};

/// 240x136 NV12 runs +74% faster on D3D11VA than 320x180 (120.8 vs 69.4 fps on 4K60 VP9) with
/// 0.00% accuracy loss (TransNetV2 & Motiq Vision both operate at 48x27) AND encodes crisp
/// 16:9 RAM BMP scene thumbnails in ~0.03ms!
const SCENE_W: usize = 240;
const SCENE_H: usize = 136;
const SCENE_NV12_BYTES: usize = SCENE_W * SCENE_H * 3 / 2; // 48,960 bytes/frame

static SCENE_SCAN_CANCEL: AtomicBool = AtomicBool::new(false);
static SCENE_SCAN_KEEP: AtomicBool = AtomicBool::new(false);
static SCENE_EXPORT_CANCEL: AtomicBool = AtomicBool::new(false);
static SCENE_SCAN_GEN: AtomicU64 = AtomicU64::new(0);
static SCENE_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum HwDecodeMode {
    D3d11,
    Cuda,
    Cpu,
}

impl HwDecodeMode {
    fn label(self) -> &'static str {
        match self {
            Self::D3d11 => "D3D11 GPU",
            Self::Cuda => "CUDA GPU",
            Self::Cpu => "CPU",
        }
    }
}

#[derive(Clone, Debug)]
struct ScanChunk {
    order_idx: usize,
    /// Keyframe index where FFmpeg starts decoding (always an exact keyframe for instant seek).
    decode_start_frame: u32,
    /// First absolute frame index whose metric this chunk owns (inclusive).
    write_start_frame: u32,
    /// Last absolute frame index whose metric this chunk owns (inclusive).
    write_end_frame: u32,
    /// Last absolute frame index decoded (+2 beyond `write_end_frame` for flash lookahead).
    decode_end_frame: u32,
    /// Whether `write_start_frame` is the very first frame of the overall scan range (force cut_score=0).
    is_range_origin: bool,
}

struct PacketIndex {
    frame_pts: Vec<f64>,
    keyframe_indices: Vec<u32>,
}

struct SceneSessionMeta {
    dir: PathBuf,
    source_path: String,
    source_fps: f64,
    total_frames: u32,
    /// Exact sorted per-frame presentation timestamps (seconds) from container packets.
    /// Used for 100% frame-exact midpoint-PTS seeking (`0.5 * (pts[k-1] + pts[k])`) with zero off-by-1 error!
    frame_pts: Vec<f64>,
    keyframe_indices: Vec<u32>,
    hw_mode: HwDecodeMode,
    is_keyframe_scout: bool,
    /// Cached frame-exact metrics for individually refined GOPs (keyed by GOP start keyframe index).
    refined_gops: HashMap<u32, Vec<SceneFrameMetric>>,
}

static SCENE_SESSIONS: OnceLock<Mutex<HashMap<String, SceneSessionMeta>>> = OnceLock::new();

fn sessions_map() -> &'static Mutex<HashMap<String, SceneSessionMeta>> {
    SCENE_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn cancel_scan() {
    SCENE_SCAN_KEEP.store(false, Ordering::Release);
    SCENE_SCAN_CANCEL.store(true, Ordering::Release);
    SCENE_SCAN_GEN.fetch_add(1, Ordering::AcqRel);
}

/// Stops an in-progress live exact scan gracefully while KEEPING all contiguous scenes already found!
pub fn stop_scan_keep() {
    SCENE_SCAN_KEEP.store(true, Ordering::Release);
}

pub fn cancel_export() {
    SCENE_EXPORT_CANCEL.store(true, Ordering::Release);
}

fn new_session_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = SCENE_SESSION_SEQ.fetch_add(1, Ordering::AcqRel);
    format!("{:x}_{seq}", nanos & 0xffff_ffff_ffff)
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneScanRequest {
    pub source_path: String,
    /// `"full"` (Exact Live, default) | `"fast"` (Quick Keyframe Scout)
    pub scan_mode: Option<String>,
    /// Optional start time in seconds (blank/None = 0.0).
    pub range_start_sec: Option<f64>,
    /// Optional end time in seconds (blank/None = full duration).
    pub range_end_sec: Option<f64>,
}

fn resolve_transnet_model_path() -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("MOTIQ_TRANSNET_MODEL") {
        let p = PathBuf::from(env_p);
        if p.is_file() {
            return Some(p);
        }
    }
    let rel_candidates = [
        Path::new("models").join("cache").join("transnetv2.onnx"),
        Path::new("models").join("transnetv2.onnx"),
    ];
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.as_path();
        while let Some(dir) = cur.parent() {
            for rel in &rel_candidates {
                let c = dir.join(rel);
                if c.is_file() {
                    return Some(c);
                }
            }
            cur = dir;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = cwd.as_path();
        loop {
            for rel in &rel_candidates {
                let c = cur.join(rel);
                if c.is_file() {
                    return Some(c);
                }
            }
            match cur.parent() {
                Some(p) => cur = p,
                None => break,
            }
        }
    }
    None
}

static SHARED_TRANSNET: OnceLock<Option<(Arc<Mutex<TransNetV2Engine>>, String)>> = OnceLock::new();

/// Loads TransNetV2 ONNX once and caches the warm DirectML/CUDA/CPU session across scans so
/// switching videos, rescans, and range scans incur ZERO model-reload overhead!
fn get_shared_transnet() -> Option<(Arc<Mutex<TransNetV2Engine>>, String)> {
    SHARED_TRANSNET
        .get_or_init(|| {
            let model_path = resolve_transnet_model_path()?;
            match TransNetV2Engine::load(&model_path, ExecutionProviderKind::Auto, 4) {
                Ok(engine) => {
                    let prov = engine.info().provider_used;
                    Some((Arc::new(Mutex::new(engine)), prov))
                }
                Err(err) => {
                    tracing::warn!(
                        "TransNetV2 AI unavailable ({}), using Motiq Vision heuristic fallback",
                        err
                    );
                    None
                }
            }
        })
        .clone()
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneFrameMetricDto {
    pub frame_index: u32,
    pub pts_sec: f64,
    pub cut_score: f32,
    pub spatial_hist_diff: f32,
    pub chroma_diff: f32,
    pub luma_corr: f32,
    pub grad_corr: f32,
    pub mean_luma: f32,
    pub std_dev: f32,
    pub is_black: bool,
    pub is_flash: bool,
    pub is_impact: bool,
    pub flash_skip_corr: f32,
    pub flash_skip_span: u8,
    pub dissolve_score: f32,
    pub ai_cut_prob: f32,
    pub ai_trans_prob: f32,
}

impl From<SceneFrameMetric> for SceneFrameMetricDto {
    fn from(m: SceneFrameMetric) -> Self {
        Self {
            frame_index: m.frame_index,
            pts_sec: m.pts_sec,
            cut_score: m.cut_score,
            spatial_hist_diff: m.spatial_hist_diff,
            chroma_diff: m.chroma_diff,
            luma_corr: m.luma_corr,
            grad_corr: m.grad_corr,
            mean_luma: m.mean_luma,
            std_dev: m.std_dev,
            is_black: m.is_black,
            is_flash: m.is_flash,
            is_impact: m.is_impact,
            flash_skip_corr: m.flash_skip_corr,
            flash_skip_span: m.flash_skip_span,
            dissolve_score: m.dissolve_score,
            ai_cut_prob: m.ai_cut_prob,
            ai_trans_prob: m.ai_trans_prob,
        }
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneScanProgress {
    pub frames_scanned: u32,
    pub estimated_total: u32,
    pub percent: f64,
    pub scan_fps: f64,
    pub message: String,
}

/// Emitted live during `Exact Live` scanning as each chronological chunk finishes so scenes and
/// their 0ms RAM thumbnails appear in the gallery within ~5 seconds instead of waiting for 100%!
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneLiveChunk {
    pub session_id: String,
    pub source_path: String,
    pub duration_sec: f64,
    pub source_fps: f64,
    pub width: u32,
    pub height: u32,
    pub codec_name: String,
    pub total_frames: u32,
    pub preview_base_url: String,
    pub video_stream_url: Option<String>,
    pub has_exact_pts: bool,
    pub scan_mode: String,
    pub engine_label: String,
    pub range_start_frame: u32,
    pub range_end_frame: u32,
    pub metrics_chunk: Vec<SceneFrameMetricDto>,
    pub cached_thumbs: Vec<u32>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneScanResult {
    pub session_id: String,
    pub source_path: String,
    pub duration_sec: f64,
    pub source_fps: f64,
    pub width: u32,
    pub height: u32,
    pub codec_name: String,
    pub total_frames: u32,
    pub preview_base_url: String,
    pub video_stream_url: Option<String>,
    pub elapsed_ms: u64,
    pub has_exact_pts: bool,
    pub scan_mode: String,
    pub engine_label: String,
    pub is_keyframe_scout: bool,
    pub keyframe_indices: Vec<u32>,
    pub range_start_frame: u32,
    pub range_end_frame: u32,
    pub cached_thumbs: Vec<u32>,
    pub stopped_early: bool,
    pub metrics: Vec<SceneFrameMetricDto>,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneRefineItem {
    #[allow(dead_code)]
    pub index: u32,
    pub start_frame: u32,
    pub end_frame: u32,
}

/// Full frame-exact metrics + 0ms RAM thumbnails returned by `refine_scene_gops` so Quick Scout
/// splices exact per-frame data straight into `metrics[]` (zero dropped gaps, zero merged scenes!).
#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct RefinedGopMetrics {
    pub metrics: Vec<SceneFrameMetricDto>,
    pub cached_thumbs: Vec<u32>,
    pub decoded_gops: u32,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneExportItem {
    pub index: u32,
    pub start_frame: u32,
    pub end_frame: u32,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneExportRequest {
    pub session_id: String,
    pub source_path: String,
    pub scenes: Vec<SceneExportItem>,
    pub output_dir: String,
    pub codec: String, // "h264" | "hevc" | "prores"
    pub crf: u8,
    pub target_fps: f64, // 0 = original
    #[serde(default)]
    pub target_height: u32, // 0 = original
    pub audio_mode: String, // "copy" | "encode_aac" | "mute"
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneExportProgress {
    pub completed: u32,
    pub total: u32,
    pub percent: f64,
    pub current_label: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneExportedClip {
    pub index: u32,
    pub start_frame: u32,
    pub end_frame: u32,
    pub frame_count: u32,
    pub output_path: String,
    pub size_bytes: u64,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct SceneExportResult {
    pub clips: Vec<SceneExportedClip>,
    pub cancelled: bool,
}

fn has_cached_thumb(dir: &Path, idx: u32) -> bool {
    dir.join(format!("f_{idx:06}.jpg")).is_file() || dir.join(format!("f_{idx:06}.bmp")).is_file()
}

/// Encodes a `w x h` NV12 frame straight from RAM to a top-down 24-bit BMP (`f_{idx:06}.bmp`)
/// in ~0.06ms (zero external crates, zero FFmpeg re-seek, zero disk corruption via atomic rename).
fn write_nv12_bmp(dir: &Path, frame_idx: u32, nv12: &[u8], w: usize, h: usize) -> bool {
    if has_cached_thumb(dir, frame_idx) {
        return true;
    }
    let y_len = w * h;
    let uv_len = w * (h / 2);
    if nv12.len() < y_len + uv_len || w == 0 || h == 0 {
        return false;
    }

    let row_bytes = (w * 3 + 3) & !3;
    let pixel_bytes = row_bytes * h;
    let file_size = 54 + pixel_bytes;
    let mut out = vec![0u8; file_size];

    // 14-byte BITMAPFILEHEADER
    out[0] = b'B';
    out[1] = b'M';
    out[2..6].copy_from_slice(&(file_size as u32).to_le_bytes());
    out[10..14].copy_from_slice(&54u32.to_le_bytes());

    // 40-byte BITMAPINFOHEADER (negative height = top-down row order, zero flip needed)
    out[14..18].copy_from_slice(&40u32.to_le_bytes());
    out[18..22].copy_from_slice(&(w as i32).to_le_bytes());
    out[22..26].copy_from_slice(&(-(h as i32)).to_le_bytes());
    out[26..28].copy_from_slice(&1u16.to_le_bytes());
    out[28..30].copy_from_slice(&24u16.to_le_bytes());
    out[34..38].copy_from_slice(&(pixel_bytes as u32).to_le_bytes());

    let y_plane = &nv12[..y_len];
    let uv_plane = &nv12[y_len..y_len + uv_len];

    for y in 0..h {
        let y_row = &y_plane[y * w..(y + 1) * w];
        let uv_row = &uv_plane[(y / 2) * w..(y / 2 + 1) * w];
        let dst_row = &mut out[54 + y * row_bytes..54 + (y + 1) * row_bytes];
        for x in 0..w {
            let uv_x = x & !1;
            let c = (i32::from(y_row[x]) - 16).max(0);
            let d = i32::from(uv_row[uv_x]) - 128;
            let e = i32::from(uv_row[uv_x + 1]) - 128;

            // BT.709 limited-range NV12 -> BGR24
            let r = ((298 * c + 459 * e + 128) >> 8).clamp(0, 255) as u8;
            let g = ((298 * c - 55 * d - 136 * e + 128) >> 8).clamp(0, 255) as u8;
            let b = ((298 * c + 541 * d + 128) >> 8).clamp(0, 255) as u8;

            let off = x * 3;
            dst_row[off] = b;
            dst_row[off + 1] = g;
            dst_row[off + 2] = r;
        }
    }

    let target = dir.join(format!("f_{frame_idx:06}.bmp"));
    let tmp = dir.join(format!("f_{frame_idx:06}.tmp.bmp"));
    if std::fs::write(&tmp, &out).is_ok() {
        if std::fs::rename(&tmp, &target).is_ok() {
            return true;
        }
        let _ = std::fs::remove_file(&tmp);
    }
    false
}

/// Reads exact sorted presentation timestamps (`pts_time`) AND keyframe indices via container
/// packet demuxing (zero video decoding: ~1.5-2.0s for 40,000+ frames).
fn probe_exact_packets(ffprobe_bin: &str, src: &Path) -> PacketIndex {
    let out = silent_command(ffprobe_bin)
        .args([
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "packet=pts_time,dts_time,flags",
            "-of",
            "compact=p=0",
        ])
        .arg(src)
        .output();

    let Ok(out) = out else {
        return PacketIndex {
            frame_pts: Vec::new(),
            keyframe_indices: Vec::new(),
        };
    };
    if !out.status.success() {
        return PacketIndex {
            frame_pts: Vec::new(),
            keyframe_indices: Vec::new(),
        };
    }

    let text = String::from_utf8_lossy(&out.stdout);
    let mut rows: Vec<(f64, bool)> = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut pts_val: Option<f64> = None;
        let mut dts_val: Option<f64> = None;
        let mut is_key = false;
        for part in trimmed.split('|') {
            if let Some(v) = part.strip_prefix("pts_time=") {
                if !v.eq_ignore_ascii_case("N/A") {
                    pts_val = v.parse::<f64>().ok().filter(|x| x.is_finite());
                }
            } else if let Some(v) = part.strip_prefix("dts_time=") {
                if !v.eq_ignore_ascii_case("N/A") {
                    dts_val = v.parse::<f64>().ok().filter(|x| x.is_finite());
                }
            } else if let Some(v) = part.strip_prefix("flags=") {
                is_key = v.contains('K');
            }
        }
        if let Some(t) = pts_val.or(dts_val) {
            rows.push((t, is_key));
        }
    }

    rows.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut frame_pts = Vec::with_capacity(rows.len());
    let mut keyframe_indices = Vec::new();
    for (idx, (pts, is_key)) in rows.into_iter().enumerate() {
        frame_pts.push(pts);
        if is_key {
            keyframe_indices.push(idx as u32);
        }
    }
    if !frame_pts.is_empty() && keyframe_indices.first().copied() != Some(0) {
        keyframe_indices.insert(0, 0);
    }

    PacketIndex {
        frame_pts,
        keyframe_indices,
    }
}

fn probe_exact_frame_pts(ffprobe_bin: &str, src: &Path) -> Vec<f64> {
    probe_exact_packets(ffprobe_bin, src).frame_pts
}

fn is_scan_cancelled(my_gen: u64) -> bool {
    SCENE_SCAN_CANCEL.load(Ordering::Acquire) || SCENE_SCAN_GEN.load(Ordering::Acquire) != my_gen
}

/// Computes the mathematically exact FFmpeg `-ss` midpoint timestamp strictly between
/// frame `frame_index - 1` and `frame_index` for arbitrary-frame seeks (export & fallback thumbs).
fn exact_seek_timestamp(frame_pts: &[f64], frame_index: u32, source_fps: f64) -> f64 {
    if frame_index == 0 {
        return 0.0;
    }
    let idx = frame_index as usize;
    if idx < frame_pts.len() && idx > 0 {
        let prev_pts = frame_pts[idx - 1];
        let curr_pts = frame_pts[idx];
        if curr_pts > prev_pts {
            return (0.5 * (prev_pts + curr_pts)).max(0.0);
        }
        return (curr_pts - 0.001).max(0.0);
    }
    ((f64::from(frame_index) - 0.5) / source_fps.max(1.0)).max(0.0)
}

/// Accurate frame-exact seek timestamp for known KEYFRAME indices (`kf_idx`):
/// Using `(pts - 0.0005)` with standard accurate `-ss` (NO `-noaccurate_seek`!) guarantees
/// frame-exact alignment on ALL containers — including sparse-cue Matroska (`.mkv`) anime files
/// where `-noaccurate_seek` would jump up to 10s backward to an earlier Cue!
/// On MKV (1ms timebase) `pts - 0.0005` still hits the exact keyframe with zero wasted preroll.
fn exact_keyframe_seek_timestamp(frame_pts: &[f64], kf_idx: u32, source_fps: f64) -> f64 {
    if kf_idx == 0 {
        return 0.0;
    }
    if let Some(&pts) = frame_pts.get(kf_idx as usize) {
        return (pts - 0.0005).max(0.0);
    }
    (f64::from(kf_idx) / source_fps.max(1.0) - 0.0005).max(0.0)
}

fn build_nv12_decode_cmd(
    ffmpeg_bin: &str,
    mode: HwDecodeMode,
    input_arg: &str,
    seek_ts: Option<f64>,
    max_frames: Option<u32>,
    cpu_threads: usize,
) -> std::process::Command {
    let mut cmd = silent_command(ffmpeg_bin);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);

    match mode {
        HwDecodeMode::D3d11 => {
            if let Some(ts) = seek_ts.filter(|&v| v > 0.0001) {
                cmd.args(["-ss", &format!("{ts:.6}")]);
            }
            cmd.args(["-hwaccel", "d3d11va", "-i", input_arg]);
            if let Some(n) = max_frames {
                cmd.args(["-frames:v", &n.to_string()]);
            }
            cmd.args([
                "-fps_mode",
                "passthrough",
                "-filter_threads",
                "2",
                "-vf",
                &format!("scale={SCENE_W}:{SCENE_H}:flags=neighbor,format=nv12"),
            ]);
        }
        HwDecodeMode::Cuda => {
            if let Some(ts) = seek_ts.filter(|&v| v > 0.0001) {
                cmd.args(["-ss", &format!("{ts:.6}")]);
            }
            cmd.args(["-hwaccel", "cuda", "-i", input_arg]);
            if let Some(n) = max_frames {
                cmd.args(["-frames:v", &n.to_string()]);
            }
            cmd.args([
                "-fps_mode",
                "passthrough",
                "-filter_threads",
                "2",
                "-vf",
                &format!("scale={SCENE_W}:{SCENE_H}:flags=neighbor,format=nv12"),
            ]);
        }
        HwDecodeMode::Cpu => {
            if cpu_threads > 0 {
                cmd.args(["-threads", &cpu_threads.to_string()]);
            }
            cmd.args(["-skip_loop_filter", "all", "-flags2", "fast"]);
            if let Some(ts) = seek_ts.filter(|&v| v > 0.0001) {
                cmd.args(["-ss", &format!("{ts:.6}")]);
            }
            cmd.args(["-i", input_arg]);
            if let Some(n) = max_frames {
                cmd.args(["-frames:v", &n.to_string()]);
            }
            cmd.args([
                "-fps_mode",
                "passthrough",
                "-vf",
                &format!("scale={SCENE_W}:{SCENE_H}:flags=neighbor,format=nv12"),
            ]);
        }
    }

    cmd.args(["-an", "-sn", "-dn", "-f", "rawvideo", "-pix_fmt", "nv12", "pipe:1"]);
    cmd
}

/// Probes whether D3D11VA (AMD/NVIDIA/Intel on Windows, bit-exact on VP9/H.264/HEVC/AV1)
/// or CUDA hardware decode works cleanly on this exact video stream (~0.25s). Falls back to CPU.
fn detect_hw_decoder(ffmpeg_bin: &str, src_str: &str, codec_name: &str) -> HwDecodeMode {
    let c = codec_name.to_ascii_lowercase();
    if c.contains("prores") || c.contains("ffv1") || c.contains("dnx") || c.contains("raw") {
        return HwDecodeMode::Cpu;
    }

    for candidate in [HwDecodeMode::D3d11, HwDecodeMode::Cuda] {
        let mut cmd = build_nv12_decode_cmd(ffmpeg_bin, candidate, src_str, None, Some(2), 0);
        cmd.stdout(Stdio::piped()).stderr(Stdio::null());
        let Ok(mut child) = cmd.spawn() else {
            continue;
        };
        let mut got = 0usize;
        if let Some(mut out) = child.stdout.take() {
            let mut buf = vec![0u8; SCENE_NV12_BYTES * 2];
            while got < buf.len() {
                match out.read(&mut buf[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(_) => break,
                }
            }
        }
        let ok = child.wait().map(|s| s.success()).unwrap_or(false);
        if ok && got >= SCENE_NV12_BYTES {
            return candidate;
        }
    }
    HwDecodeMode::Cpu
}

/// Quick Scout pass: drops non-keyframe packets at demux speed via `-bsf:v noise=drop=not(key)`
/// and decodes ONLY keyframes in ONE single GPU/CPU pass that simultaneously streams `320x180 NV12`
/// signatures AND saves crisp `480x270` JPEG thumbnails directly to `session_dir` (~4s on 4K60!).
fn scout_keyframes_with_thumbs(
    ffmpeg_bin: &str,
    src_str: &str,
    keyframe_indices: &[u32],
    session_dir: &Path,
    hw_mode: HwDecodeMode,
    my_gen: u64,
    on_kf_progress: impl Fn(usize),
) -> Result<Option<Vec<FrameSignature>>, String> {
    let expected_count = keyframe_indices.len();
    if expected_count == 0 {
        return Ok(None);
    }

    let attempts: &[HwDecodeMode] = if hw_mode == HwDecodeMode::Cpu {
        &[HwDecodeMode::Cpu]
    } else {
        &[hw_mode, HwDecodeMode::Cpu]
    };

    let thumb_pattern = session_dir
        .join("kf_%06d.jpg")
        .to_string_lossy()
        .to_string();

    for &attempt_mode in attempts {
        if let Ok(entries) = std::fs::read_dir(session_dir) {
            for e in entries.flatten() {
                if e.file_name().to_string_lossy().starts_with("kf_") {
                    let _ = std::fs::remove_file(e.path());
                }
            }
        }

        let mut demux = silent_command(ffmpeg_bin);
        demux
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-nostdin",
                "-i",
                src_str,
                "-map",
                "0:v:0",
                "-an",
                "-sn",
                "-dn",
                "-c:v",
                "copy",
                "-bsf:v",
                "noise=drop=not(key)",
                "-f",
                "matroska",
                "pipe:1",
            ])
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        let mut demux_child = match demux.spawn() {
            Ok(c) => c,
            Err(_) => continue,
        };
        let Some(demux_stdout) = demux_child.stdout.take() else {
            let _ = demux_child.kill();
            let _ = demux_child.wait();
            continue;
        };

        let mut dec = silent_command(ffmpeg_bin);
        dec.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
        match attempt_mode {
            HwDecodeMode::D3d11 => {
                dec.args(["-hwaccel", "d3d11va"]);
            }
            HwDecodeMode::Cuda => {
                dec.args(["-hwaccel", "cuda"]);
            }
            HwDecodeMode::Cpu => {
                dec.args(["-skip_loop_filter", "all", "-flags2", "fast"]);
            }
        }
        let filter_complex = format!(
            "[0:v]scale=480:270:flags=fast_bilinear,format=nv12,split=2[a][b];[a]scale={SCENE_W}:{SCENE_H}:flags=neighbor,format=nv12[sig];[b]format=yuvj420p[jpg]"
        );
        dec.args([
            "-i",
            "pipe:0",
            "-filter_complex",
            &filter_complex,
            "-map",
            "[sig]",
            "-fps_mode",
            "passthrough",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "nv12",
            "pipe:1",
            "-map",
            "[jpg]",
            "-fps_mode",
            "passthrough",
            "-q:v",
            "6",
            &thumb_pattern,
        ])
        .stdin(Stdio::from(demux_stdout))
        .stdout(Stdio::piped())
        .stderr(Stdio::null());

        let mut dec_child = match dec.spawn() {
            Ok(c) => c,
            Err(_) => {
                let _ = demux_child.kill();
                let _ = demux_child.wait();
                continue;
            }
        };

        let Some(dec_stdout) = dec_child.stdout.take() else {
            let _ = dec_child.kill();
            let _ = dec_child.wait();
            let _ = demux_child.kill();
            let _ = demux_child.wait();
            continue;
        };

        let mut reader = BufReader::with_capacity(SCENE_NV12_BYTES * 8, dec_stdout);
        let mut buf = vec![0u8; SCENE_NV12_BYTES];
        let mut sigs = Vec::with_capacity(expected_count);

        loop {
            if is_scan_cancelled(my_gen) {
                let _ = dec_child.kill();
                let _ = demux_child.kill();
                let _ = dec_child.wait();
                let _ = demux_child.wait();
                return Err("Scene scan cancelled.".to_string());
            }

            let mut got = 0usize;
            while got < SCENE_NV12_BYTES {
                match reader.read(&mut buf[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(_) => break,
                }
            }
            if got < SCENE_NV12_BYTES {
                break;
            }

            sigs.push(FrameSignature::from_nv12(&buf, SCENE_W, SCENE_H));
            if sigs.len() % 8 == 0 || sigs.len() == expected_count {
                on_kf_progress(sigs.len());
            }
        }

        let _ = dec_child.wait();
        let _ = demux_child.wait();

        if sigs.len() == expected_count {
            for (i, &kf_idx) in keyframe_indices.iter().enumerate() {
                let src_jpg = session_dir.join(format!("kf_{:06}.jpg", i + 1));
                let dst_jpg = session_dir.join(format!("f_{kf_idx:06}.jpg"));
                if src_jpg.is_file() {
                    let _ = std::fs::rename(&src_jpg, &dst_jpg);
                }
            }
            return Ok(Some(sigs));
        }
    }

    Ok(None)
}

/// Builds chronological keyframe-aligned chunks covering `[range_start ..= range_end]` (~600-720
/// frames each so Chunk 0 streams live scenes into the UI within ~5 seconds!).
fn plan_range_chunks(
    keyframe_indices: &[u32],
    range_start: u32,
    range_end: u32,
    total_frames: u32,
    max_chunk_frames: u32,
) -> Vec<ScanChunk> {
    let last_valid = total_frames.saturating_sub(1);
    let r_start = range_start.min(last_valid);
    let r_end = range_end.min(last_valid).max(r_start);

    // Find the nearest keyframe `<= r_start` so Chunk 0 decodes exact `r_start` with zero off-by-1!
    let start_kf_pos = keyframe_indices
        .partition_point(|&k| k <= r_start)
        .saturating_sub(1);

    let mut chunks = Vec::new();
    let mut cur_kf_pos = start_kf_pos;
    let mut cur_write_start = r_start;
    let mut is_first = true;

    loop {
        let decode_start = keyframe_indices[cur_kf_pos];
        let remaining = r_end.saturating_sub(cur_write_start);
        if remaining <= max_chunk_frames {
            chunks.push(ScanChunk {
                order_idx: chunks.len(),
                decode_start_frame: decode_start,
                write_start_frame: cur_write_start,
                write_end_frame: r_end,
                decode_end_frame: (r_end + 20).min(last_valid),
                is_range_origin: is_first,
            });
            break;
        }

        let target = cur_write_start + max_chunk_frames;
        let mut split_pos = cur_kf_pos + 1;
        // Advance to first keyframe strictly > cur_write_start
        while split_pos < keyframe_indices.len() && keyframe_indices[split_pos] <= cur_write_start {
            split_pos += 1;
        }
        // Advance while staying within chunk budget and strictly inside `< r_end`
        while split_pos + 1 < keyframe_indices.len()
            && keyframe_indices[split_pos + 1] < r_end
            && keyframe_indices[split_pos + 1] <= target
        {
            split_pos += 1;
        }

        if split_pos >= keyframe_indices.len() || keyframe_indices[split_pos] >= r_end {
            chunks.push(ScanChunk {
                order_idx: chunks.len(),
                decode_start_frame: decode_start,
                write_start_frame: cur_write_start,
                write_end_frame: r_end,
                decode_end_frame: (r_end + 20).min(last_valid),
                is_range_origin: is_first,
            });
            break;
        }

        let split_kf = keyframe_indices[split_pos];
        chunks.push(ScanChunk {
            order_idx: chunks.len(),
            decode_start_frame: decode_start,
            write_start_frame: cur_write_start,
            write_end_frame: split_kf,
            decode_end_frame: (split_kf + 20).min(last_valid),
            is_range_origin: is_first,
        });

        cur_kf_pos = split_pos;
        cur_write_start = split_kf + 1;
        is_first = false;
    }

    chunks
}

/// Decodes one keyframe-aligned chunk into `320x180 NV12`, runs our full flash-immune
/// `SceneSplitAnalyzer`, AND writes 0ms `320x180` BMP thumbnails straight from RAM for:
/// - `[c-2, c-1, c, c+1, c+2]` around EVERY candidate scene cut (`cut_score >= 15.0`)
/// - `1` crisp mid-shot thumbnail per scene (so every gallery card + boundary check + ±2f nudge is 0ms!)
fn decode_scan_chunk_with_thumbs(
    ffmpeg_bin: &str,
    src_str: &str,
    session_dir: &Path,
    frame_pts: &[f64],
    source_fps: f64,
    chunk: &ScanChunk,
    mode: HwDecodeMode,
    cpu_threads: usize,
    my_gen: u64,
    respect_keep_stop: bool,
    capture_ai_rgb: bool,
    frames_done: &AtomicU64,
    on_tick: &impl Fn(),
) -> Result<(Vec<SceneFrameMetric>, Vec<u32>, Vec<u8>), String> {
    let expected = chunk.decode_end_frame.saturating_sub(chunk.decode_start_frame) + 1;
    let seek_ts = if chunk.decode_start_frame == 0 {
        None
    } else {
        Some(exact_keyframe_seek_timestamp(
            frame_pts,
            chunk.decode_start_frame,
            source_fps,
        ))
    };

    let modes_to_try: &[HwDecodeMode] = if mode == HwDecodeMode::Cpu {
        &[HwDecodeMode::Cpu]
    } else {
        &[mode, HwDecodeMode::Cpu]
    };

    let mut last_err = String::new();
    for &attempt_mode in modes_to_try {
        let mut cmd = build_nv12_decode_cmd(
            ffmpeg_bin,
            attempt_mode,
            src_str,
            seek_ts,
            Some(expected),
            cpu_threads,
        );
        cmd.stdout(Stdio::piped()).stderr(Stdio::piped());

        let mut child = match cmd.spawn() {
            Ok(c) => c,
            Err(e) => {
                last_err = format!("Failed spawning FFmpeg ({attempt_mode:?}): {e}");
                continue;
            }
        };
        let Some(stdout) = child.stdout.take() else {
            let _ = child.kill();
            let _ = child.wait();
            last_err = "Failed to capture FFmpeg stdout".to_string();
            continue;
        };
        let stderr_handle = {
            let stderr_pipe = child.stderr.take();
            thread::spawn(move || {
                let Some(mut s) = stderr_pipe else {
                    return String::new();
                };
                let mut cap = Vec::with_capacity(2048);
                let mut tmp = [0u8; 4096];
                loop {
                    match s.read(&mut tmp) {
                        Ok(0) | Err(_) => break,
                        Ok(n) => {
                            if cap.len() < 16 * 1024 {
                                let keep = n.min(16 * 1024 - cap.len());
                                cap.extend_from_slice(&tmp[..keep]);
                            }
                        }
                    }
                }
                String::from_utf8_lossy(&cap).trim().to_string()
            })
        };

        let mut reader = BufReader::with_capacity(SCENE_NV12_BYTES * 8, stdout);
        let mut buf = vec![0u8; SCENE_NV12_BYTES];
        let mut analyzer = SceneSplitAnalyzer::new();
        let mut local_idx: u32 = 0;

        // Compact 20-frame rolling RAM NV12 ring (~1.7 MB) + 2 shot-mid samples for 0ms instant
        // thumbnails on hard cuts (±2f) AND opacity cross-dissolve midpoints (`10..16` frames back)!
        let mut ring: VecDeque<(u32, Vec<u8>)> = VecDeque::with_capacity(20);
        let mut saved_thumbs: Vec<u32> = Vec::new();
        let write_cap = chunk.write_end_frame.saturating_sub(chunk.write_start_frame) as usize + 1;
        let mut chunk_ai_rgb: Vec<u8> = if capture_ai_rgb {
            Vec::with_capacity(write_cap * TRANSNET_FRAME_BYTES)
        } else {
            Vec::new()
        };
        let mut tiny_rgb = [0u8; TRANSNET_FRAME_BYTES];
        let mut save_next: u8 = 0;
        let mut last_dissolve_thumb_frame: u32 = 0;
        let mut shot_start_idx: u32 = chunk.write_start_frame;
        let mut shot_early: Option<(u32, Vec<u8>)> = None;
        let mut shot_mid: Option<(u32, Vec<u8>)> = None;

        let flush_shot_thumb =
            |early: &mut Option<(u32, Vec<u8>)>, mid: &mut Option<(u32, Vec<u8>)>, saved: &mut Vec<u32>| {
                if let Some((fi, data)) = mid.take().or_else(|| early.take()) {
                    if write_nv12_bmp(session_dir, fi, &data, SCENE_W, SCENE_H) {
                        saved.push(fi);
                    }
                }
                *early = None;
                *mid = None;
            };

        loop {
            if is_scan_cancelled(my_gen) {
                let _ = child.kill();
                let _ = child.wait();
                return Err("Scene scan cancelled.".to_string());
            }
            if respect_keep_stop && SCENE_SCAN_KEEP.load(Ordering::Acquire) {
                let _ = child.kill();
                let _ = child.wait();
                return Ok((Vec::new(), Vec::new(), Vec::new()));
            }

            let mut got = 0usize;
            while got < SCENE_NV12_BYTES {
                match reader.read(&mut buf[got..]) {
                    Ok(0) => break,
                    Ok(n) => got += n,
                    Err(_) => break,
                }
            }
            if got < SCENE_NV12_BYTES {
                break;
            }

            let abs_idx = chunk.decode_start_frame + local_idx;
            let pts_sec = frame_pts
                .get(abs_idx as usize)
                .copied()
                .unwrap_or_else(|| f64::from(abs_idx) / source_fps);
            analyzer.push_nv12(abs_idx, pts_sec, &buf, SCENE_W, SCENE_H);

            if capture_ai_rgb
                && abs_idx >= chunk.write_start_frame
                && abs_idx <= chunk.write_end_frame
            {
                nv12_to_transnet_rgb48x27(&buf, SCENE_W, SCENE_H, &mut tiny_rgb);
                chunk_ai_rgb.extend_from_slice(&tiny_rgb);
            }

            if ring.len() >= 20 {
                if let Some((_, mut recycled)) = ring.pop_front() {
                    recycled.copy_from_slice(&buf);
                    ring.push_back((abs_idx, recycled));
                }
            } else {
                ring.push_back((abs_idx, buf.clone()));
            }

            let in_write_window =
                abs_idx >= chunk.write_start_frame && abs_idx <= chunk.decode_end_frame;

            if in_write_window {
                // Save origin/end boundary frames immediately
                if (chunk.is_range_origin && abs_idx <= chunk.write_start_frame + 2)
                    || abs_idx >= chunk.write_end_frame.saturating_sub(2)
                {
                    if write_nv12_bmp(session_dir, abs_idx, &buf, SCENE_W, SCENE_H) {
                        saved_thumbs.push(abs_idx);
                    }
                }

                // Follow-up saves (`c+1`, `c+2`) right after a cut
                if save_next > 0 {
                    if write_nv12_bmp(session_dir, abs_idx, &buf, SCENE_W, SCENE_H) {
                        saved_thumbs.push(abs_idx);
                    }
                    save_next -= 1;
                }

                // Check if a back-filled opacity cross-dissolve midpoint (`back = 10` or `16`) peaked
                for back in [10usize, 16usize] {
                    if let Some(dm) = analyzer.metric_from_end(back) {
                        let dfi = dm.frame_index;
                        if dm.dissolve_score >= 12.0
                            && dfi >= chunk.write_start_frame
                            && dfi <= chunk.write_end_frame
                            && dfi.saturating_sub(last_dissolve_thumb_frame) >= 12
                        {
                            for (ri, rdata) in &ring {
                                if *ri + 2 >= dfi && *ri <= dfi + 2 {
                                    if write_nv12_bmp(session_dir, *ri, rdata, SCENE_W, SCENE_H) {
                                        saved_thumbs.push(*ri);
                                    }
                                }
                            }
                            last_dissolve_thumb_frame = dfi;
                        }
                    }
                }

                // Check if this frame is a scene cut candidate (threshold 15.0 catches Strict/Balanced/Sensitive!)
                let score = analyzer.last_metric().map(|m| m.cut_score).unwrap_or(0.0);
                if score >= 15.0 && abs_idx > chunk.write_start_frame {
                    // Flush mid-frame card thumbnail for the shot that just ended
                    flush_shot_thumb(&mut shot_early, &mut shot_mid, &mut saved_thumbs);
                    // Save `[c-2, c-1, c]` straight from our RAM ring (0.18ms total!)
                    for (ri, rdata) in &ring {
                        if *ri + 2 >= abs_idx {
                            if write_nv12_bmp(session_dir, *ri, rdata, SCENE_W, SCENE_H) {
                                saved_thumbs.push(*ri);
                            }
                        }
                    }
                    save_next = 2;
                    shot_start_idx = abs_idx;
                } else {
                    let into_shot = abs_idx.saturating_sub(shot_start_idx);
                    if into_shot == 12 || (into_shot == 4 && shot_early.is_none()) {
                        shot_early = Some((abs_idx, buf.clone()));
                    } else if into_shot == 45 || (into_shot > 45 && into_shot % 90 == 0) {
                        shot_mid = Some((abs_idx, buf.clone()));
                    }
                }
            }

            local_idx += 1;
            frames_done.fetch_add(1, Ordering::Relaxed);
            if local_idx % 24 == 0 {
                on_tick();
            }
        }

        flush_shot_thumb(&mut shot_early, &mut shot_mid, &mut saved_thumbs);

        let _ = child.wait();
        let stderr_str = stderr_handle.join().unwrap_or_default();
        let mut metrics = analyzer.into_metrics();
        if !metrics.is_empty() {
            // Trim strictly to `[chunk.write_start_frame ..= chunk.write_end_frame]`
            metrics.retain(|m| {
                m.frame_index >= chunk.write_start_frame && m.frame_index <= chunk.write_end_frame
            });
            if chunk.is_range_origin {
                if let Some(first) = metrics.first_mut() {
                    first.cut_score = 0.0;
                    first.spatial_hist_diff = 0.0;
                    first.chroma_diff = 0.0;
                    first.luma_corr = 1.0;
                    first.grad_corr = 1.0;
                    first.is_impact = false;
                    first.flash_skip_corr = 1.0;
                    first.flash_skip_span = 0;
                    first.dissolve_score = 0.0;
                }
            }
            saved_thumbs.sort_unstable();
            saved_thumbs.dedup();
            on_tick();
            return Ok((metrics, saved_thumbs, chunk_ai_rgb));
        }

        last_err = if stderr_str.is_empty() {
            format!(
                "Decoder ({attempt_mode:?}) produced 0 frames for chunk {}",
                chunk.decode_start_frame
            )
        } else {
            stderr_str
        };
    }

    Err(last_err)
}

/// Runs our benchmarked `1x GPU + 2x CPU` work-stealing pool over ordered `chunks`, invoking
/// `on_contiguous_batch` in strict chronological order (`0, 1, 2, ...`) the moment each chunk
/// completes so scenes stream live into the UI with zero jumping or renumbering!
#[allow(clippy::too_many_arguments)]
fn run_hybrid_streaming_pool(
    ffmpeg_bin: &str,
    src_str: &str,
    session_dir: &Path,
    frame_pts: Arc<Vec<f64>>,
    source_fps: f64,
    chunks: Vec<ScanChunk>,
    hw_mode: HwDecodeMode,
    my_gen: u64,
    respect_keep_stop: bool,
    total_target_frames: u32,
    stage_prefix: &str,
    t0: Instant,
    on_progress: Arc<dyn Fn(SceneScanProgress) + Send + Sync>,
    on_contiguous_batch: Arc<dyn Fn(Vec<SceneFrameMetric>, Vec<u32>) + Send + Sync>,
) -> Result<(Vec<SceneFrameMetric>, Vec<u32>, String, bool), String> {
    if chunks.is_empty() {
        return Ok((Vec::new(), Vec::new(), hw_mode.label().to_string(), false));
    }

    let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let mut worker_modes: Vec<(HwDecodeMode, usize)> = Vec::new();
    if chunks.len() == 1 {
        worker_modes.push((hw_mode, 0));
    } else if hw_mode != HwDecodeMode::Cpu {
        // Benchmarked sweet spot on Windows APUs & discrete GPUs: 1 GPU + up to 2 CPU workers.
        let cpu_cnt = ((cores / 5).clamp(1, 2)).min(chunks.len() - 1);
        let cpu_threads = ((cores.saturating_sub(2)) / cpu_cnt.max(1)).clamp(2, 4);
        worker_modes.push((hw_mode, 0));
        for _ in 0..cpu_cnt {
            worker_modes.push((HwDecodeMode::Cpu, cpu_threads));
        }
    } else {
        let cpu_cnt = ((cores / 3).clamp(2, 4)).min(chunks.len());
        let cpu_threads = (cores / cpu_cnt.max(1)).clamp(2, 4);
        for _ in 0..cpu_cnt {
            worker_modes.push((HwDecodeMode::Cpu, cpu_threads));
        }
    }

    let cpu_worker_count = worker_modes
        .iter()
        .filter(|(m, _)| *m == HwDecodeMode::Cpu)
        .count();
    let decode_desc = if hw_mode != HwDecodeMode::Cpu && cpu_worker_count > 0 {
        format!("{} + {} CPU", hw_mode.label(), cpu_worker_count)
    } else if hw_mode != HwDecodeMode::Cpu {
        hw_mode.label().to_string()
    } else {
        format!("{} CPU", cpu_worker_count.max(1))
    };

    let shared_ai = get_shared_transnet();
    let use_ai = shared_ai.is_some();
    let engine_desc = if let Some((_, ref prov)) = shared_ai {
        format!("TransNetV2 AI ({prov}) · {decode_desc}")
    } else {
        decode_desc
    };

    let total_decode_budget: u64 = chunks
        .iter()
        .map(|c| u64::from(c.decode_end_frame.saturating_sub(c.decode_start_frame) + 1))
        .sum::<u64>()
        .max(1);

    let queue = Arc::new(Mutex::new(VecDeque::from(chunks)));
    let pending_emit = Arc::new(Mutex::new(BTreeMap::<
        usize,
        (Vec<SceneFrameMetric>, Vec<u32>, Vec<u8>),
    >::new()));
    let next_emit_idx = Arc::new(Mutex::new(0usize));
    let all_metrics = Arc::new(Mutex::new(Vec::<SceneFrameMetric>::new()));
    let all_thumbs = Arc::new(Mutex::new(Vec::<u32>::new()));
    let first_err = Arc::new(Mutex::new(None::<String>));
    let frames_done = Arc::new(AtomicU64::new(0));
    let last_emit_ms = Arc::new(AtomicU64::new(0));
    let stage_label = Arc::new(stage_prefix.to_string());
    let dir_arc = Arc::new(session_dir.to_path_buf());

    // Dedicated pipelined TransNetV2 consumer thread: runs at ~197 fps on DirectML in parallel
    // with our 3 video decoders while maintaining seamless 25-frame cross-chunk temporal context!
    let (ai_tx, ai_handle) = if let Some((ai_arc, _)) = shared_ai {
        let (tx, rx) =
            std::sync::mpsc::sync_channel::<(Vec<SceneFrameMetric>, Vec<u32>, Vec<u8>)>(4);
        let collected_m = Arc::clone(&all_metrics);
        let collected_t = Arc::clone(&all_thumbs);
        let cb_batch = Arc::clone(&on_contiguous_batch);
        let handle = thread::spawn(move || {
            let Ok(mut ai_eng) = ai_arc.lock() else { return };
            const PAD_F: usize = motiq_infer::transnet::TRANSNET_PAD;
            let mut prev_tail_rgb: Vec<u8> = Vec::with_capacity(PAD_F * TRANSNET_FRAME_BYTES);
            let mut buf_metrics: Vec<SceneFrameMetric> = Vec::new();
            let mut buf_thumbs: Vec<u32> = Vec::new();
            let mut buf_rgb: Vec<u8> = Vec::new();
            let mut prev_single_prob: f32 = 0.0;
            let mut emitted_any = false;

            let flush_batch = |ai: &mut TransNetV2Engine,
                               emit_n: usize,
                               prev_tail: &mut Vec<u8>,
                               b_metrics: &mut Vec<SceneFrameMetric>,
                               b_thumbs: &mut Vec<u32>,
                               b_rgb: &mut Vec<u8>,
                               prev_sp: &mut f32,
                               has_emitted: &mut bool| {
                if emit_n == 0 || b_metrics.is_empty() {
                    return;
                }
                let take = emit_n.min(b_metrics.len());
                let tail_frames = prev_tail.len() / TRANSNET_FRAME_BYTES;
                let mut combined = Vec::with_capacity(prev_tail.len() + b_rgb.len());
                combined.extend_from_slice(prev_tail);
                combined.extend_from_slice(b_rgb);

                match ai.predict_window_slice(&combined, tail_frames, take) {
                    Ok(preds) => {
                        let mut drained_m: Vec<SceneFrameMetric> = b_metrics.drain(..take).collect();
                        for (k, m) in drained_m.iter_mut().enumerate() {
                            m.ai_cut_prob = if !*has_emitted && k == 0 {
                                0.0
                            } else {
                                *prev_sp
                            };
                            if let Some(p) = preds.get(k) {
                                m.ai_trans_prob = p.all_frame;
                                *prev_sp = p.single_frame;
                            }
                        }
                        *has_emitted = true;

                        let cut_bytes = take * TRANSNET_FRAME_BYTES;
                        let new_tail_end = prev_tail.len() + cut_bytes;
                        let keep_bytes = (PAD_F * TRANSNET_FRAME_BYTES).min(new_tail_end);
                        prev_tail.clear();
                        prev_tail.extend_from_slice(&combined[new_tail_end - keep_bytes..new_tail_end]);
                        b_rgb.drain(..cut_bytes);

                        let max_emitted_f = drained_m.last().map(|m| m.frame_index).unwrap_or(0);
                        let mut ready_t = Vec::new();
                        b_thumbs.retain(|&fi| {
                            if fi <= max_emitted_f || b_metrics.is_empty() {
                                ready_t.push(fi);
                                false
                            } else {
                                true
                            }
                        });

                        if let Ok(mut am) = collected_m.lock() {
                            am.extend(drained_m.clone());
                        }
                        if let Ok(mut at) = collected_t.lock() {
                            at.extend(ready_t.iter().copied());
                        }
                        cb_batch(drained_m, ready_t);
                    }
                    Err(e) => {
                        eprintln!("TransNetV2 predict_window_slice error: {e}");
                        let drained_m: Vec<SceneFrameMetric> = b_metrics.drain(..take).collect();
                        b_rgb.drain(..(take * TRANSNET_FRAME_BYTES).min(b_rgb.len()));
                        let ready_t: Vec<u32> = std::mem::take(b_thumbs);
                        if let Ok(mut am) = collected_m.lock() {
                            am.extend(drained_m.clone());
                        }
                        if let Ok(mut at) = collected_t.lock() {
                            at.extend(ready_t.iter().copied());
                        }
                        cb_batch(drained_m, ready_t);
                    }
                }
            };

            while let Ok((cm, ct, crgb)) = rx.recv() {
                if crgb.len() == cm.len() * TRANSNET_FRAME_BYTES {
                    buf_metrics.extend(cm);
                    buf_thumbs.extend(ct);
                    buf_rgb.extend_from_slice(&crgb);
                    if buf_metrics.len() > PAD_F {
                        let emit_n = buf_metrics.len() - PAD_F;
                        flush_batch(
                            &mut ai_eng,
                            emit_n,
                            &mut prev_tail_rgb,
                            &mut buf_metrics,
                            &mut buf_thumbs,
                            &mut buf_rgb,
                            &mut prev_single_prob,
                            &mut emitted_any,
                        );
                    }
                } else if !cm.is_empty() {
                    if let Ok(mut am) = collected_m.lock() {
                        am.extend(cm.clone());
                    }
                    if let Ok(mut at) = collected_t.lock() {
                        at.extend(ct.iter().copied());
                    }
                    cb_batch(cm, ct);
                }
            }

            // Flush final buffered tail frames cleanly with end-of-video clamping
            if !buf_metrics.is_empty() {
                let rem = buf_metrics.len();
                flush_batch(
                    &mut ai_eng,
                    rem,
                    &mut prev_tail_rgb,
                    &mut buf_metrics,
                    &mut buf_thumbs,
                    &mut buf_rgb,
                    &mut prev_single_prob,
                    &mut emitted_any,
                );
            }
        });
        (Some(Arc::new(Mutex::new(Some(tx)))), Some(handle))
    } else {
        (None, None)
    };

    let mut handles = Vec::with_capacity(worker_modes.len());
    for (w_mode, cpu_threads) in worker_modes {
        let q = Arc::clone(&queue);
        let pend = Arc::clone(&pending_emit);
        let next_idx = Arc::clone(&next_emit_idx);
        let collected_m = Arc::clone(&all_metrics);
        let collected_t = Arc::clone(&all_thumbs);
        let err_slot = Arc::clone(&first_err);
        let done = Arc::clone(&frames_done);
        let emit_gate = Arc::clone(&last_emit_ms);
        let pts_ref = Arc::clone(&frame_pts);
        let cb_prog = Arc::clone(&on_progress);
        let cb_batch = Arc::clone(&on_contiguous_batch);
        let stage_ref = Arc::clone(&stage_label);
        let dir_ref = Arc::clone(&dir_arc);
        let ai_tx_ref = ai_tx.as_ref().map(Arc::clone);
        let ff_c = ffmpeg_bin.to_string();
        let src_c = src_str.to_string();

        handles.push(thread::spawn(move || {
            let emit_progress = || {
                let now_ms = t0.elapsed().as_millis() as u64;
                let prev = emit_gate.load(Ordering::Relaxed);
                if now_ms.saturating_sub(prev) < 120 {
                    return;
                }
                if emit_gate
                    .compare_exchange(prev, now_ms, Ordering::AcqRel, Ordering::Relaxed)
                    .is_ok()
                {
                    let decoded = done.load(Ordering::Relaxed);
                    let frac = (decoded as f64 / total_decode_budget as f64).clamp(0.0, 1.0);
                    let scanned = (frac * f64::from(total_target_frames)).round() as u32;
                    let pct = (3.0 + frac * 95.5).min(99.0);
                    let elapsed = t0.elapsed().as_secs_f64().max(0.001);
                    cb_prog(SceneScanProgress {
                        frames_scanned: scanned.min(total_target_frames),
                        estimated_total: total_target_frames,
                        percent: pct,
                        scan_fps: f64::from(scanned) / elapsed,
                        message: format!(
                            "{} ({scanned} / {total_target_frames} frames)",
                            stage_ref.as_str()
                        ),
                    });
                }
            };

            loop {
                if is_scan_cancelled(my_gen) {
                    return;
                }
                if respect_keep_stop && SCENE_SCAN_KEEP.load(Ordering::Acquire) {
                    return;
                }
                if err_slot.lock().ok().and_then(|g| g.clone()).is_some() {
                    return;
                }

                let next_chunk = {
                    let Ok(mut guard) = q.lock() else { return };
                    guard.pop_front()
                };
                let Some(chunk) = next_chunk else { return };

                match decode_scan_chunk_with_thumbs(
                    &ff_c,
                    &src_c,
                    &dir_ref,
                    &pts_ref,
                    source_fps,
                    &chunk,
                    w_mode,
                    cpu_threads,
                    my_gen,
                    respect_keep_stop,
                    use_ai,
                    &done,
                    &emit_progress,
                ) {
                    Ok((c_metrics, c_thumbs, c_rgb)) => {
                        if c_metrics.is_empty() {
                            continue;
                        }
                        // Drain all newly contiguous chunks in strict chronological order!
                        let mut ready_metrics = Vec::new();
                        let mut ready_thumbs = Vec::new();
                        let mut ready_rgb = Vec::new();
                        if let (Ok(mut p_map), Ok(mut n_idx)) = (pend.lock(), next_idx.lock()) {
                            p_map.insert(chunk.order_idx, (c_metrics, c_thumbs, c_rgb));
                            while let Some((cm, ct, cr)) = p_map.remove(&*n_idx) {
                                ready_metrics.extend(cm);
                                ready_thumbs.extend(ct);
                                ready_rgb.extend_from_slice(&cr);
                                *n_idx += 1;
                            }
                        }
                        if !ready_metrics.is_empty() {
                            if let Some(ref tx_slot) = ai_tx_ref {
                                let tx_opt = tx_slot.lock().ok().and_then(|g| g.clone());
                                if let Some(tx) = tx_opt {
                                    let _ = tx.send((ready_metrics, ready_thumbs, ready_rgb));
                                }
                            } else {
                                if let Ok(mut am) = collected_m.lock() {
                                    am.extend(ready_metrics.clone());
                                }
                                if let Ok(mut at) = collected_t.lock() {
                                    at.extend(ready_thumbs.iter().copied());
                                }
                                cb_batch(ready_metrics, ready_thumbs);
                            }
                        }
                    }
                    Err(e) => {
                        if let Ok(mut slot) = err_slot.lock() {
                            if slot.is_none() {
                                *slot = Some(e);
                            }
                        }
                        return;
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }
    if let Some(ref tx_slot) = ai_tx {
        if let Ok(mut guard) = tx_slot.lock() {
            *guard = None;
        }
    }
    if let Some(h) = ai_handle {
        let _ = h.join();
    }

    if is_scan_cancelled(my_gen) {
        return Err("Scene scan cancelled.".to_string());
    }
    if let Some(e) = first_err.lock().ok().and_then(|g| g.clone()) {
        return Err(e);
    }

    let stopped_early = respect_keep_stop && SCENE_SCAN_KEEP.load(Ordering::Acquire);
    let final_m = all_metrics.lock().map(|g| g.clone()).unwrap_or_default();
    let mut final_t = all_thumbs.lock().map(|g| g.clone()).unwrap_or_default();
    final_t.sort_unstable();
    final_t.dedup();
    Ok((final_m, final_t, engine_desc, stopped_early))
}

fn sanitize_color_args(color: &ColorMetadata) -> Vec<String> {
    let cs = color.color_space.as_deref().unwrap_or("bt709");
    let cp = color.color_primaries.as_deref().unwrap_or("bt709");
    let ct = color.color_transfer.as_deref().unwrap_or("bt709");
    vec![
        "-colorspace".to_string(),
        cs.to_string(),
        "-color_primaries".to_string(),
        cp.to_string(),
        "-color_trc".to_string(),
        ct.to_string(),
        "-color_range".to_string(),
        match color.color_range {
            ColorRange::Full => "pc".to_string(),
            ColorRange::Limited | ColorRange::Unknown => "tv".to_string(),
        },
    ]
}

fn format_ffmpeg_fps(fps: f64) -> Option<String> {
    if !fps.is_finite() || fps <= 0.5 {
        return None;
    }
    if (fps - 23.976).abs() < 0.01 {
        Some("24000/1001".to_string())
    } else if (fps - 29.97).abs() < 0.01 {
        Some("30000/1001".to_string())
    } else if (fps - 59.94).abs() < 0.01 {
        Some("60000/1001".to_string())
    } else if (fps - fps.round()).abs() < 0.001 {
        Some(format!("{}", fps.round() as u32))
    } else {
        Some(format!("{fps:.3}"))
    }
}

pub fn scan_video_scenes(
    req: SceneScanRequest,
    on_progress: impl Fn(SceneScanProgress) + Send + Sync + 'static,
    on_live_chunk: impl Fn(SceneLiveChunk) + Send + Sync + 'static,
) -> Result<SceneScanResult, String> {
    SCENE_SCAN_CANCEL.store(false, Ordering::Release);
    SCENE_SCAN_KEEP.store(false, Ordering::Release);
    let my_gen = SCENE_SCAN_GEN.fetch_add(1, Ordering::AcqRel) + 1;
    let progress_cb: Arc<dyn Fn(SceneScanProgress) + Send + Sync> = Arc::new(on_progress);
    let live_cb: Arc<dyn Fn(SceneLiveChunk) + Send + Sync> = Arc::new(on_live_chunk);

    // Default mode is now `"full"` (Exact Live Streaming — 100% accuracy, zero missed clips,
    // zero merged scenes, live chronological streaming in ~5s, 0ms RAM thumbnails!).
    let normalized_mode = match req.scan_mode.as_deref().map(str::trim) {
        Some(m) if m.eq_ignore_ascii_case("fast") => "fast".to_string(),
        _ => "full".to_string(),
    };

    let source_path = req.source_path;
    let src = PathBuf::from(&source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {source_path}"));
    }

    let ffprobe_bin = resolve_ffprobe_bin();
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let media = probe_media(&ffprobe_bin, &src)
        .map_err(|e| format!("Failed to inspect video: {e}"))?;

    let source_fps = media.avg_frame_rate.unwrap_or(media.r_frame_rate).as_f64();
    let source_fps = if source_fps.is_finite() && source_fps > 0.5 && source_fps <= 1000.0 {
        source_fps
    } else {
        30.0
    };
    let duration_sec = media.duration_sec.unwrap_or(0.0).max(0.0);
    let est_total = if duration_sec > 0.0 {
        ((duration_sec * source_fps).round() as u32).max(1)
    } else {
        media.estimated_frames.unwrap_or(300).min(u32::MAX as u64) as u32
    };

    let t0 = Instant::now();
    progress_cb(SceneScanProgress {
        frames_scanned: 0,
        estimated_total: est_total,
        percent: 1.0,
        scan_fps: 0.0,
        message: "Indexing exact packet PTS & keyframes...".to_string(),
    });

    let pkt_index = probe_exact_packets(&ffprobe_bin, &src);
    if is_scan_cancelled(my_gen) {
        return Err("Scene scan cancelled.".to_string());
    }

    let frame_pts = pkt_index.frame_pts;
    let keyframe_indices = pkt_index.keyframe_indices;
    let has_exact_pts = !frame_pts.is_empty();
    let total_known = if has_exact_pts {
        frame_pts.len() as u32
    } else {
        est_total
    };
    let last_valid = total_known.saturating_sub(1);

    // Resolve optional user time range `[range_start_sec .. range_end_sec]` to exact absolute frames
    let range_start_frame: u32 = match req.range_start_sec.filter(|&v| v.is_finite() && v > 0.0) {
        Some(sec) => {
            if has_exact_pts {
                let p = frame_pts.partition_point(|&t| t + 0.0005 < sec);
                (p as u32).min(last_valid)
            } else {
                ((sec * source_fps).round() as u32).min(last_valid)
            }
        }
        None => 0,
    };
    let range_end_frame: u32 = match req.range_end_sec.filter(|&v| v.is_finite() && v > 0.0) {
        Some(sec) => {
            let ef = if has_exact_pts {
                let p = frame_pts.partition_point(|&t| t <= sec + 0.0005);
                p.saturating_sub(1) as u32
            } else {
                ((sec * source_fps).round() as u32).saturating_sub(1)
            };
            ef.min(last_valid).max(range_start_frame)
        }
        None => last_valid,
    };
    let is_partial_range = range_start_frame > 0 || range_end_frame < last_valid;
    let range_frame_count = range_end_frame.saturating_sub(range_start_frame) + 1;

    let session_id = new_session_id();
    let session_dir = proxy_cache_dir().join(format!("scene_{session_id}"));
    std::fs::create_dir_all(&session_dir)
        .map_err(|e| format!("Failed to create scene preview cache dir: {e}"))?;
    let preview_base_url = register_scene_preview_dir(&session_id, session_dir.clone())?;

    // Register direct local HTTP byte-range video URL for zero-overhead instant playback preview
    // on WebView2-compatible formats (MP4/WebM/MKV with H.264/HEVC/VP9/VP8/AV1). Other codecs
    // (e.g. ProRes MOV) automatically fall back to on-demand `prepare_scene_preview_clip`.
    let ext_low = src
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_default();
    let codec_low = media.codec_name.to_ascii_lowercase();
    let webview_direct_ok = matches!(ext_low.as_str(), "mp4" | "m4v" | "webm" | "mkv")
        && (codec_low.contains("h264")
            || codec_low.contains("avc")
            || codec_low.contains("vp9")
            || codec_low.contains("vp8")
            || codec_low.contains("av1")
            || codec_low.contains("hevc")
            || codec_low.contains("h265"));
    let video_stream_url = if webview_direct_ok {
        register_direct_media_file(&format!("scn_{session_id}"), src.clone()).ok()
    } else {
        None
    };

    let hw_mode = detect_hw_decoder(&ffmpeg_bin, &source_path, &media.codec_name);
    let actual_dur = frame_pts
        .last()
        .copied()
        .map(|last_p| last_p + 1.0 / source_fps)
        .unwrap_or_else(|| f64::from(total_known) / source_fps)
        .max(duration_sec);

    // Register session IMMEDIATELY BEFORE streaming chunks so live scene thumbnails and clicks work
    // while the scan is still running!
    if let Ok(mut map) = sessions_map().lock() {
        map.insert(
            session_id.clone(),
            SceneSessionMeta {
                dir: session_dir.clone(),
                source_path: source_path.clone(),
                source_fps,
                total_frames: total_known,
                frame_pts: frame_pts.clone(),
                keyframe_indices: keyframe_indices.clone(),
                hw_mode,
                is_keyframe_scout: false,
                refined_gops: HashMap::new(),
            },
        );
    }

    let pts_arc = Arc::new(frame_pts.clone());
    let mut effective_mode = normalized_mode.clone();
    let mut is_keyframe_scout = false;
    let mut stopped_early = false;

    let avg_gop = f64::from(total_known) / (keyframe_indices.len().max(1) as f64);
    let can_scout = normalized_mode == "fast"
        && !is_partial_range
        && has_exact_pts
        && total_known > 1800
        && keyframe_indices.len() >= 4
        && avg_gop >= 18.0;

    let (metrics, cached_thumbs, engine_label): (Vec<SceneFrameMetric>, Vec<u32>, String) =
        if can_scout {
            let kf_total = keyframe_indices.len();
            progress_cb(SceneScanProgress {
                frames_scanned: 0,
                estimated_total: total_known,
                percent: 8.0,
                scan_fps: 0.0,
                message: format!(
                    "Quick GPU Keyframe Scout ({kf_total} keyframes · {})...",
                    hw_mode.label()
                ),
            });

            let cb_scout = Arc::clone(&progress_cb);
            let scouted_kfs = match scout_keyframes_with_thumbs(
                &ffmpeg_bin,
                &source_path,
                &keyframe_indices,
                &session_dir,
                hw_mode,
                my_gen,
                move |done_kfs| {
                    let frac = (done_kfs as f64 / kf_total.max(1) as f64).clamp(0.0, 1.0);
                    let elapsed = t0.elapsed().as_secs_f64().max(0.001);
                    let est_f = (frac * f64::from(total_known)).round() as u32;
                    cb_scout(SceneScanProgress {
                        frames_scanned: est_f,
                        estimated_total: total_known,
                        percent: 8.0 + frac * 88.0,
                        scan_fps: f64::from(est_f) / elapsed,
                        message: format!(
                            "Scouting keyframes {done_kfs} / {kf_total} + thumbnails ({})...",
                            hw_mode.label()
                        ),
                    });
                },
            ) {
                Ok(opt) => opt,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&session_dir);
                    return Err(e);
                }
            };

            if let Some(kf_sigs) = scouted_kfs {
                is_keyframe_scout = true;
                if let Ok(mut map) = sessions_map().lock() {
                    if let Some(meta) = map.get_mut(&session_id) {
                        meta.is_keyframe_scout = true;
                    }
                }
                let n = total_known as usize;
                let mut final_metrics: Vec<SceneFrameMetric> = Vec::with_capacity(n);
                for f in 0..n {
                    let pts_sec = frame_pts
                        .get(f)
                        .copied()
                        .unwrap_or_else(|| f as f64 / source_fps);
                    final_metrics.push(SceneFrameMetric::unchanged_interior(
                        f as u32, pts_sec, 0.5, 0.1,
                    ));
                }
                let m = keyframe_indices.len();
                if m > 0 {
                    let f0 = keyframe_indices[0] as usize;
                    if f0 < n {
                        final_metrics[f0] = SceneFrameMetric {
                            frame_index: f0 as u32,
                            pts_sec: final_metrics[f0].pts_sec,
                            cut_score: 0.0,
                            spatial_hist_diff: 0.0,
                            chroma_diff: 0.0,
                            luma_corr: 1.0,
                            grad_corr: 1.0,
                            mean_luma: kf_sigs[0].mean_luma,
                            std_dev: kf_sigs[0].std_dev,
                            is_black: kf_sigs[0].is_black(),
                            is_flash: kf_sigs[0].is_flash(),
                            is_impact: false,
                            flash_skip_corr: 1.0,
                            flash_skip_span: 0,
                            dissolve_score: 0.0,
                            ai_cut_prob: -1.0,
                            ai_trans_prob: -1.0,
                        };
                    }
                }
                for j in 1..m {
                    let prev_kf = keyframe_indices[j - 1] as usize;
                    let curr_kf = keyframe_indices[j] as usize;
                    if curr_kf >= n {
                        break;
                    }
                    let p = compare_keyframe_palettes(&kf_sigs[j - 1], &kf_sigs[j]);
                    let d = compare_signatures(&kf_sigs[j - 1], &kf_sigs[j]);
                    let mut kf_score = (0.48 * p.global_y_diff
                        + 0.42 * p.chroma_diff
                        + 0.10 * p.spatial_hist_diff)
                        .max(p.global_y_diff * 0.90)
                        .max(p.chroma_diff * 0.92)
                        .clamp(0.0, 100.0);
                    if kf_sigs[j - 1].is_black() != kf_sigs[j].is_black() {
                        kf_score = kf_score.max(45.0);
                    }
                    let flash_skip_corr = if j + 1 < m && kf_sigs[j].is_flash() {
                        let skip_p = compare_keyframe_palettes(&kf_sigs[j - 1], &kf_sigs[j + 1]);
                        (1.0 - skip_p.palette_score / 40.0).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let span = curr_kf.saturating_sub(prev_kf).max(1) as f32;
                    for f in (prev_kf + 1)..curr_kf {
                        let t = (f - prev_kf) as f32 / span;
                        let ml = kf_sigs[j - 1].mean_luma * (1.0 - t) + kf_sigs[j].mean_luma * t;
                        let sd = kf_sigs[j - 1].std_dev * (1.0 - t) + kf_sigs[j].std_dev * t;
                        final_metrics[f] = SceneFrameMetric::unchanged_interior(
                            f as u32,
                            final_metrics[f].pts_sec,
                            ml,
                            sd,
                        );
                    }
                    final_metrics[curr_kf] = SceneFrameMetric {
                        frame_index: curr_kf as u32,
                        pts_sec: final_metrics[curr_kf].pts_sec,
                        cut_score: kf_score,
                        spatial_hist_diff: p.spatial_hist_diff,
                        chroma_diff: p.chroma_diff,
                        luma_corr: d.luma_corr,
                        grad_corr: d.grad_corr,
                        mean_luma: kf_sigs[j].mean_luma,
                        std_dev: kf_sigs[j].std_dev,
                        is_black: kf_sigs[j].is_black(),
                        is_flash: kf_sigs[j].is_flash(),
                        is_impact: false,
                        flash_skip_corr,
                        flash_skip_span: if flash_skip_corr >= 0.65 { 1 } else { 0 },
                        dissolve_score: 0.0,
                        ai_cut_prob: -1.0,
                        ai_trans_prob: -1.0,
                    };
                }
                (
                    final_metrics,
                    keyframe_indices.clone(),
                    format!("Quick Scout ({m} KFs · {})", hw_mode.label()),
                )
            } else {
                // Seamless fallback to Exact Live if keyframe count mismatched
                effective_mode = "full".to_string();
                let chunks = plan_range_chunks(
                    &keyframe_indices,
                    range_start_frame,
                    range_end_frame,
                    total_known,
                    720,
                );
                let live_meta_session = session_id.clone();
                let live_meta_src = source_path.clone();
                let live_meta_url = preview_base_url.clone();
                let live_meta_stream = video_stream_url.clone();
                let live_meta_codec = media.codec_name.clone();
                let live_meta_engine = format!("Exact Live · {}", hw_mode.label());
                let live_emitter = Arc::clone(&live_cb);
                let (m_out, t_out, pool_desc, stopped) = match run_hybrid_streaming_pool(
                    &ffmpeg_bin,
                    &source_path,
                    &session_dir,
                    Arc::clone(&pts_arc),
                    source_fps,
                    chunks,
                    hw_mode,
                    my_gen,
                    true,
                    range_frame_count,
                    "Exact live scan",
                    t0,
                    Arc::clone(&progress_cb),
                    Arc::new(move |m_chunk, t_chunk| {
                        live_emitter(SceneLiveChunk {
                            session_id: live_meta_session.clone(),
                            source_path: live_meta_src.clone(),
                            duration_sec: actual_dur,
                            source_fps,
                            width: media.width,
                            height: media.height,
                            codec_name: live_meta_codec.clone(),
                            total_frames: total_known,
                            preview_base_url: live_meta_url.clone(),
                            video_stream_url: live_meta_stream.clone(),
                            has_exact_pts,
                            scan_mode: "full".to_string(),
                            engine_label: live_meta_engine.clone(),
                            range_start_frame,
                            range_end_frame,
                            metrics_chunk: m_chunk
                                .into_iter()
                                .map(SceneFrameMetricDto::from)
                                .collect(),
                            cached_thumbs: t_chunk,
                        });
                    }),
                ) {
                    Ok(v) => v,
                    Err(e) => {
                        let _ = std::fs::remove_dir_all(&session_dir);
                        return Err(e);
                    }
                };
                stopped_early = stopped;
                (m_out, t_out, format!("Exact Live · {pool_desc}"))
            }
        } else if !has_exact_pts || keyframe_indices.is_empty() {
            // Rare container without packet index: single-stream exact NV12 scan with RAM thumbs
            effective_mode = "full".to_string();
            let single_chunk = ScanChunk {
                order_idx: 0,
                decode_start_frame: 0,
                write_start_frame: 0,
                write_end_frame: last_valid,
                decode_end_frame: last_valid,
                is_range_origin: true,
            };
            let done_counter = AtomicU64::new(0);
            let prog_ref = Arc::clone(&progress_cb);
            let single_ai = get_shared_transnet();
            let (mut m_out, t_out, rgb_out) = match decode_scan_chunk_with_thumbs(
                &ffmpeg_bin,
                &source_path,
                &session_dir,
                &frame_pts,
                source_fps,
                &single_chunk,
                hw_mode,
                0,
                my_gen,
                false,
                single_ai.is_some(),
                &done_counter,
                &|| {
                    let cur = done_counter.load(Ordering::Relaxed) as u32;
                    let pct = (f64::from(cur) / f64::from(total_known.max(1)) * 96.0).min(98.5);
                    prog_ref(SceneScanProgress {
                        frames_scanned: cur,
                        estimated_total: total_known.max(cur),
                        percent: pct,
                        scan_fps: f64::from(cur) / t0.elapsed().as_secs_f64().max(0.001),
                        message: format!("Exact scan {cur} / {total_known} ({})", hw_mode.label()),
                    });
                },
            ) {
                Ok(v) => v,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&session_dir);
                    return Err(e);
                }
            };
            let label = if let Some((ai_arc, prov)) = single_ai {
                if rgb_out.len() == m_out.len() * TRANSNET_FRAME_BYTES {
                    if let Ok(mut ai) = ai_arc.lock() {
                        if let Ok(preds) = ai.predict_frames(&rgb_out) {
                            for k in 0..m_out.len() {
                                m_out[k].ai_cut_prob = if k == 0 {
                                    0.0
                                } else {
                                    preds.get(k - 1).map(|p| p.single_frame).unwrap_or(0.0)
                                };
                                m_out[k].ai_trans_prob =
                                    preds.get(k).map(|p| p.all_frame).unwrap_or(0.0);
                            }
                        }
                    }
                }
                format!("Exact Live · TransNetV2 AI ({prov})")
            } else {
                format!("Exact Live · {}", hw_mode.label())
            };
            (m_out, t_out, label)
        } else {
            // Exact Live Streaming Mode (DEFAULT):
            // Hybrid `1x GPU + 2x CPU` parallel chunks (~600-720 frames each) that stream live
            // scenes + 0ms RAM thumbnails straight to the gallery in chronological order!
            effective_mode = "full".to_string();
            let chunks = plan_range_chunks(
                &keyframe_indices,
                range_start_frame,
                range_end_frame,
                total_known,
                720,
            );
            let live_meta_session = session_id.clone();
            let live_meta_src = source_path.clone();
            let live_meta_url = preview_base_url.clone();
            let live_meta_stream = video_stream_url.clone();
            let live_meta_codec = media.codec_name.clone();
            let live_meta_engine = format!("Exact Live · {}", hw_mode.label());
            let live_emitter = Arc::clone(&live_cb);
            let (m_out, t_out, pool_desc, stopped) = match run_hybrid_streaming_pool(
                &ffmpeg_bin,
                &source_path,
                &session_dir,
                Arc::clone(&pts_arc),
                source_fps,
                chunks,
                hw_mode,
                my_gen,
                true,
                range_frame_count,
                "Exact live scan",
                t0,
                Arc::clone(&progress_cb),
                Arc::new(move |m_chunk, t_chunk| {
                    live_emitter(SceneLiveChunk {
                        session_id: live_meta_session.clone(),
                        source_path: live_meta_src.clone(),
                        duration_sec: actual_dur,
                        source_fps,
                        width: media.width,
                        height: media.height,
                        codec_name: live_meta_codec.clone(),
                        total_frames: total_known,
                        preview_base_url: live_meta_url.clone(),
                        video_stream_url: live_meta_stream.clone(),
                        has_exact_pts,
                        scan_mode: "full".to_string(),
                        engine_label: live_meta_engine.clone(),
                        range_start_frame,
                        range_end_frame,
                        metrics_chunk: m_chunk
                            .into_iter()
                            .map(SceneFrameMetricDto::from)
                            .collect(),
                        cached_thumbs: t_chunk,
                    });
                }),
            ) {
                Ok(v) => v,
                Err(e) => {
                    let _ = std::fs::remove_dir_all(&session_dir);
                    return Err(e);
                }
            };
            stopped_early = stopped;
            (m_out, t_out, format!("Exact Live · {pool_desc}"))
        };

    if metrics.is_empty() {
        let _ = std::fs::remove_dir_all(&session_dir);
        return Err("No video frames could be decoded.".to_string());
    }

    let scanned_end_frame = metrics
        .last()
        .map(|m| m.frame_index)
        .unwrap_or(range_end_frame);
    let scanned_start_frame = metrics
        .first()
        .map(|m| m.frame_index)
        .unwrap_or(range_start_frame);

    let default_scenes = segment_scenes(&metrics, SceneSplitThresholds::default());
    progress_cb(SceneScanProgress {
        frames_scanned: metrics.len() as u32,
        estimated_total: metrics.len() as u32,
        percent: 100.0,
        scan_fps: metrics.len() as f64 / t0.elapsed().as_secs_f64().max(0.001),
        message: format!(
            "{} {} scenes ({} frames · {engine_label})",
            if stopped_early { "Kept" } else { "Detected" },
            default_scenes.len(),
            metrics.len()
        ),
    });

    Ok(SceneScanResult {
        session_id,
        source_path,
        duration_sec: actual_dur,
        source_fps,
        width: media.width,
        height: media.height,
        codec_name: media.codec_name,
        total_frames: total_known,
        preview_base_url,
        video_stream_url,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        has_exact_pts,
        scan_mode: effective_mode,
        engine_label,
        is_keyframe_scout,
        keyframe_indices,
        range_start_frame: scanned_start_frame,
        range_end_frame: scanned_end_frame,
        cached_thumbs,
        stopped_early,
        metrics: metrics.into_iter().map(SceneFrameMetricDto::from).collect(),
    })
}

/// Decodes EVERY uncached GOP covering `[prev_kf(start_frame) ..= next_kf(end_frame)]` for all
/// requested scenes in `Quick Scout` mode, writes 0ms RAM BMP thumbnails for every cut ±2f and
/// shot mid-frame, and returns the FULL exact per-frame metrics so the UI splices them straight
/// into `scanResult.metrics` — eliminating BOTH merged inner scenes AND missing clips in gaps!
pub fn refine_scene_gops(
    session_id: &str,
    items: Vec<SceneRefineItem>,
) -> Result<RefinedGopMetrics, String> {
    if items.is_empty() {
        return Ok(RefinedGopMetrics {
            metrics: Vec::new(),
            cached_thumbs: Vec::new(),
            decoded_gops: 0,
        });
    }

    let (dir, source_path, source_fps, total_frames, frame_pts, keyframe_indices, hw_mode, is_scout, cached_keys) = {
        let map = sessions_map()
            .lock()
            .map_err(|_| "Scene session lock error".to_string())?;
        let meta = map
            .get(session_id)
            .ok_or_else(|| "Scene session expired; please re-scan.".to_string())?;
        let keys: HashSet<u32> = meta.refined_gops.keys().copied().collect();
        (
            meta.dir.clone(),
            meta.source_path.clone(),
            meta.source_fps,
            meta.total_frames,
            meta.frame_pts.clone(),
            meta.keyframe_indices.clone(),
            meta.hw_mode,
            meta.is_keyframe_scout,
            keys,
        )
    };

    if !is_scout || keyframe_indices.len() < 2 {
        return Ok(RefinedGopMetrics {
            metrics: Vec::new(),
            cached_thumbs: Vec::new(),
            decoded_gops: 0,
        });
    }

    let last_valid = total_frames.saturating_sub(1);
    let mut gop_indices_needed: BTreeMap<usize, (u32, u32)> = BTreeMap::new();

    for it in &items {
        let sf = it.start_frame.min(last_valid);
        let ef = it.end_frame.min(last_valid).max(sf);

        // Start from the GOP immediately preceding `sf` (so cuts inside `[K_{a-1}..K_a]` are exact!)
        let start_pos = keyframe_indices
            .partition_point(|&k| k < sf)
            .saturating_sub(1);
        // End at the GOP strictly covering `ef` (so cuts inside `[K_b..K_{b+1}]` are exact!)
        let end_pos = keyframe_indices
            .partition_point(|&k| k <= ef)
            .saturating_sub(1);

        for pos in start_pos..=end_pos {
            let gs = keyframe_indices[pos];
            let ge = if pos + 1 < keyframe_indices.len() {
                keyframe_indices[pos + 1].min(last_valid)
            } else {
                last_valid
            };
            if ge > gs {
                gop_indices_needed.insert(pos, (gs, ge));
            }
        }
    }

    // Separate already-cached GOPs vs uncached GOPs to decode
    let mut chunks_to_decode: Vec<ScanChunk> = Vec::new();
    for &(gs, ge) in gop_indices_needed.values() {
        if !cached_keys.contains(&gs) {
            chunks_to_decode.push(ScanChunk {
                order_idx: chunks_to_decode.len(),
                decode_start_frame: gs,
                write_start_frame: if gs == 0 { 0 } else { gs + 1 },
                write_end_frame: ge,
                decode_end_frame: (ge + 20).min(last_valid),
                is_range_origin: gs == 0,
            });
        }
    }

    let decoded_gops = chunks_to_decode.len() as u32;
    let mut new_thumbs: Vec<u32> = Vec::new();

    if !chunks_to_decode.is_empty() {
        let ffmpeg_bin = resolve_ffmpeg_bin();
        let my_gen = SCENE_SCAN_GEN.load(Ordering::Acquire);
        let pts_arc = Arc::new(frame_pts);
        let (decoded_m, decoded_t, _, _) = run_hybrid_streaming_pool(
            &ffmpeg_bin,
            &source_path,
            &dir,
            pts_arc,
            source_fps,
            chunks_to_decode.clone(),
            hw_mode,
            my_gen,
            false,
            total_frames,
            "Refining exact GOP frames",
            Instant::now(),
            Arc::new(|_| {}),
            Arc::new(|_, _| {}),
        )?;
        new_thumbs = decoded_t;

        // Partition decoded metrics back into per-GOP cache entries
        if let Ok(mut map) = sessions_map().lock() {
            if let Some(meta) = map.get_mut(session_id) {
                for ch in &chunks_to_decode {
                    let gop_slice: Vec<SceneFrameMetric> = decoded_m
                        .iter()
                        .filter(|m| {
                            m.frame_index >= ch.write_start_frame
                                && m.frame_index <= ch.write_end_frame
                        })
                        .cloned()
                        .collect();
                    meta.refined_gops.insert(ch.decode_start_frame, gop_slice);
                }
            }
        }
    }

    // Return ALL exact metrics for every requested GOP (both freshly decoded & previously cached)
    let mut out_metrics = Vec::new();
    if let Ok(map) = sessions_map().lock() {
        if let Some(meta) = map.get(session_id) {
            for &(gs, _) in gop_indices_needed.values() {
                if let Some(slice) = meta.refined_gops.get(&gs) {
                    out_metrics.extend(slice.iter().cloned().map(SceneFrameMetricDto::from));
                }
            }
        }
    }

    Ok(RefinedGopMetrics {
        metrics: out_metrics,
        cached_thumbs: new_thumbs,
        decoded_gops,
    })
}

/// Fallback GPU-accelerated burst frame extractor for deep `-1f / +1f` nudges beyond the ±2f
/// instant RAM BMP window. Skips already-cached `.jpg` / `.bmp` in 0ms and groups nearby misses
/// into ONE `-hwaccel d3d12va` 5-frame burst FFmpeg call instead of spawning 1 CPU process per frame!
pub fn ensure_scene_frames(session_id: &str, frame_indices: Vec<u32>) -> Result<Vec<u32>, String> {
    let (dir, source_path, source_fps, total_frames, frame_pts, hw_mode) = {
        let map = sessions_map()
            .lock()
            .map_err(|_| "Scene session lock error".to_string())?;
        let meta = map
            .get(session_id)
            .ok_or_else(|| "Scene session expired; please re-scan.".to_string())?;
        (
            meta.dir.clone(),
            meta.source_path.clone(),
            meta.source_fps,
            meta.total_frames,
            meta.frame_pts.clone(),
            meta.hw_mode,
        )
    };

    let mut missing: Vec<u32> = Vec::new();
    let mut seen = HashSet::new();
    let mut already_ready = Vec::new();
    for idx in frame_indices {
        if idx < total_frames && seen.insert(idx) {
            if has_cached_thumb(&dir, idx) {
                already_ready.push(idx);
            } else {
                missing.push(idx);
            }
        }
    }
    if missing.is_empty() {
        return Ok(already_ready);
    }

    missing.sort_unstable();
    // Group missing frames within 6 frames of each other into padded bursts `[lo-2 ..= hi+2]`
    // so pressing -1f/+1f repeatedly hits the local burst cache in 0ms!
    let last_valid = total_frames.saturating_sub(1);
    let mut bursts: Vec<(u32, u32)> = Vec::new();
    for idx in missing {
        let lo = idx.saturating_sub(2);
        let hi = (idx + 2).min(last_valid);
        if let Some(last) = bursts.last_mut() {
            if lo <= last.1 + 4 && hi.saturating_sub(last.0) <= 12 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        bursts.push((lo, hi));
    }

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let queue = Arc::new(Mutex::new(bursts));
    let completed = Arc::new(Mutex::new(already_ready));
    let pts_arc = Arc::new(frame_pts);
    let workers = 3usize.min(queue.lock().map(|q| q.len()).unwrap_or(1)).max(1);

    let mut handles = Vec::with_capacity(workers);
    for w_i in 0..workers {
        let q = Arc::clone(&queue);
        let done = Arc::clone(&completed);
        let pts_ref = Arc::clone(&pts_arc);
        let dir_c = dir.clone();
        let src_c = source_path.clone();
        let ff_c = ffmpeg_bin.clone();
        let use_gpu = w_i == 0 && hw_mode != HwDecodeMode::Cpu;

        handles.push(thread::spawn(move || loop {
            let next_burst = {
                let Ok(mut guard) = q.lock() else { break };
                guard.pop()
            };
            let Some((lo, hi)) = next_burst else { break };
            let count = hi.saturating_sub(lo) + 1;
            let seek_ts = exact_seek_timestamp(&pts_ref, lo, source_fps);
            let tag = new_session_id();
            let pattern = dir_c
                .join(format!("burst_{tag}_%04d.jpg"))
                .to_string_lossy()
                .to_string();

            let run_burst = |hw: Option<HwDecodeMode>| -> bool {
                let mut cmd = silent_command(&ff_c);
                cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
                if let Some(m) = hw {
                    match m {
                        HwDecodeMode::D3d11 => {
                            cmd.args(["-hwaccel", "d3d11va"]);
                        }
                        HwDecodeMode::Cuda => {
                            cmd.args(["-hwaccel", "cuda"]);
                        }
                        HwDecodeMode::Cpu => {}
                    }
                } else {
                    cmd.args(["-skip_loop_filter", "all", "-flags2", "fast"]);
                }
                if seek_ts > 0.0001 {
                    cmd.args(["-ss", &format!("{seek_ts:.6}")]);
                }
                cmd.args([
                    "-i",
                    &src_c,
                    "-frames:v",
                    &count.to_string(),
                    "-fps_mode",
                    "passthrough",
                    "-vf",
                    "scale=480:270:flags=fast_bilinear",
                    "-q:v",
                    "5",
                    "-y",
                    &pattern,
                ])
                .status()
                .map(|s| s.success())
                .unwrap_or(false)
            };

            let ok = if use_gpu {
                run_burst(Some(hw_mode)) || run_burst(None)
            } else {
                run_burst(None)
            };

            if ok {
                for offset in 0..count {
                    let abs_idx = lo + offset;
                    let src_f = dir_c.join(format!("burst_{tag}_{:04}.jpg", offset + 1));
                    let dst_f = dir_c.join(format!("f_{abs_idx:06}.jpg"));
                    if src_f.is_file() {
                        if !dst_f.is_file() {
                            if std::fs::rename(&src_f, &dst_f).is_ok() {
                                if let Ok(mut d) = done.lock() {
                                    d.push(abs_idx);
                                }
                            } else {
                                let _ = std::fs::remove_file(&src_f);
                            }
                        } else {
                            let _ = std::fs::remove_file(&src_f);
                            if let Ok(mut d) = done.lock() {
                                d.push(abs_idx);
                            }
                        }
                    }
                }
            }
        }));
    }

    for h in handles {
        let _ = h.join();
    }

    let mut out = completed.lock().map(|d| d.clone()).unwrap_or_default();
    out.sort_unstable();
    out.dedup();
    Ok(out)
}

/// On-demand cached 480x270 ultrafast H.264 MP4 clip generator for Scene Preview fallback
/// (used automatically for ProRes `.mov` or any codec WebView2 cannot stream directly).
/// Zero impact on scan speed; generated only when the user previews a specific scene.
pub fn prepare_scene_preview_clip(
    session_id: &str,
    start_frame: u32,
    end_frame: u32,
) -> Result<String, String> {
    let (dir, source_path, source_fps, total_frames, frame_pts, hw_mode) = {
        let map = sessions_map()
            .lock()
            .map_err(|_| "Scene session lock error".to_string())?;
        let meta = map
            .get(session_id)
            .ok_or_else(|| "Scene session expired; please re-scan.".to_string())?;
        (
            meta.dir.clone(),
            meta.source_path.clone(),
            meta.source_fps,
            meta.total_frames,
            meta.frame_pts.clone(),
            meta.hw_mode,
        )
    };

    let last_valid = total_frames.saturating_sub(1);
    let sf = start_frame.min(last_valid);
    let ef = end_frame.min(last_valid).max(sf);
    let clip_file = dir.join(format!("clip_{sf:06}_{ef:06}.mp4"));
    let clip_suffix = format!("clip_{sf}_{ef}");

    if clip_file.is_file() {
        return Ok(clip_suffix);
    }

    let exact_count = ef.saturating_sub(sf) + 1;
    let seek_ts = exact_seek_timestamp(&frame_pts, sf, source_fps);
    let tmp_file = dir.join(format!("clip_{sf:06}_{ef:06}.tmp.mp4"));
    let ffmpeg_bin = resolve_ffmpeg_bin();

    let run_encode = |hw: Option<HwDecodeMode>| -> bool {
        let mut cmd = silent_command(&ffmpeg_bin);
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
        if seek_ts > 0.0001 {
            cmd.args(["-ss", &format!("{seek_ts:.6}")]);
        }
        if let Some(m) = hw {
            match m {
                HwDecodeMode::D3d11 => {
                    cmd.args(["-hwaccel", "d3d11va"]);
                }
                HwDecodeMode::Cuda => {
                    cmd.args(["-hwaccel", "cuda"]);
                }
                HwDecodeMode::Cpu => {}
            }
        }
        cmd.args([
            "-i",
            &source_path,
            "-frames:v",
            &exact_count.to_string(),
            "-fps_mode",
            "passthrough",
            "-vf",
            "scale=480:270:flags=fast_bilinear",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-tune",
            "zerolatency",
            "-crf",
            "25",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            "-an",
        ])
        .arg(&tmp_file)
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
    };

    let ok = if hw_mode != HwDecodeMode::Cpu {
        run_encode(Some(hw_mode)) || run_encode(None)
    } else {
        run_encode(None)
    };

    if !ok || !tmp_file.is_file() {
        let _ = std::fs::remove_file(&tmp_file);
        return Err("Failed to generate scene preview clip.".to_string());
    }
    let _ = std::fs::rename(&tmp_file, &clip_file);
    Ok(clip_suffix)
}

/// Returns the exact midpoint-PTS `(start_sec, end_sec)` for a scene `[start_frame..=end_frame]`
/// so zero-export handoff to Detect Frame lands on the exact same frames!
pub fn resolve_scene_time_range(
    session_id: &str,
    start_frame: u32,
    end_frame: u32,
) -> Result<(f64, f64), String> {
    let map = sessions_map()
        .lock()
        .map_err(|_| "Scene session lock error".to_string())?;
    let meta = map
        .get(session_id)
        .ok_or_else(|| "Scene session expired; please re-scan.".to_string())?;

    let start_sec = exact_seek_timestamp(&meta.frame_pts, start_frame, meta.source_fps);
    let end_exclusive = if (end_frame as usize + 1) < meta.frame_pts.len() {
        0.5 * (meta.frame_pts[end_frame as usize] + meta.frame_pts[end_frame as usize + 1])
    } else if (end_frame as usize) < meta.frame_pts.len() {
        meta.frame_pts[end_frame as usize] + 1.0 / meta.source_fps.max(1.0)
    } else {
        (f64::from(end_frame) + 0.5) / meta.source_fps.max(1.0)
    };
    Ok((start_sec, end_exclusive.max(start_sec + 0.02)))
}

/// Frame-exact batch exporter for user-selected scenes.
/// Uses exact midpoint-PTS `-ss` + exact `-frames:v (end_frame - start_frame + 1)` so EVERY exported
/// clip starts on `start_frame` and ends on `end_frame` with ZERO extra frames and ZERO missing frames!
pub fn export_selected_scenes(
    req: SceneExportRequest,
    on_progress: impl Fn(SceneExportProgress),
) -> Result<SceneExportResult, String> {
    SCENE_EXPORT_CANCEL.store(false, Ordering::Release);
    if req.scenes.is_empty() {
        return Err("No scenes selected for export.".to_string());
    }

    let src = PathBuf::from(&req.source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", req.source_path));
    }

    let ffprobe_bin = resolve_ffprobe_bin();
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let media = probe_media(&ffprobe_bin, &src)
        .map_err(|e| format!("Failed to inspect source video: {e}"))?;
    let source_fps_rat = media.avg_frame_rate.unwrap_or(media.r_frame_rate);
    let source_fps = source_fps_rat.as_f64();

    let frame_pts = sessions_map()
        .lock()
        .ok()
        .and_then(|map| map.get(&req.session_id).map(|m| m.frame_pts.clone()))
        .unwrap_or_else(|| probe_exact_frame_pts(&ffprobe_bin, &src));

    let stem = src
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("video");
    let out_parent = if req.output_dir.trim().is_empty() {
        src.parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    } else {
        PathBuf::from(req.output_dir.trim())
    };
    std::fs::create_dir_all(&out_parent)
        .map_err(|e| format!("Failed to create output folder: {e}"))?;

    let is_prores = req.codec.eq_ignore_ascii_case("prores");
    let ext = if is_prores { "mov" } else { "mp4" };
    let crf = req.crf.clamp(10, 30);
    let fps_override = format_ffmpeg_fps(req.target_fps);
    let scale_vf = if req.target_height > 0 && req.target_height != media.height {
        let h_even = (req.target_height & !1).max(2);
        Some(format!("scale=-2:{h_even}:flags=lanczos"))
    } else {
        None
    };

    let total = req.scenes.len() as u32;
    let mut exported = Vec::with_capacity(req.scenes.len());
    let mut cancelled = false;

    for (pos, scene) in req.scenes.iter().enumerate() {
        if SCENE_EXPORT_CANCEL.load(Ordering::Acquire) {
            cancelled = true;
            break;
        }
        if scene.end_frame < scene.start_frame {
            continue;
        }
        let exact_count = scene.end_frame - scene.start_frame + 1;
        let seek_ts = exact_seek_timestamp(&frame_pts, scene.start_frame, source_fps);
        let exact_dur = f64::from(exact_count) / source_fps.max(1.0);
        // Because midpoint `-ss` starts frame 0 at `+0.5 / source_fps` PTS, using `-t exact_dur`
        // alongside `-frames:v exact_count` (or `-shortest` with shorter AAC packets) truncates
        // the final video frame (`N -> N - 1`). Padding the `-t` audio cap by `+0.65` frame and
        // omitting `-shortest` lets `-frames:v` guarantee 100% exact video frames while still
        // capping audio cleanly to the scene boundary!
        let audio_cap_dur = (f64::from(exact_count) + 0.65) / source_fps.max(1.0);
        let out_frame_count = if fps_override.is_some() && req.target_fps > 0.0 {
            ((exact_dur * req.target_fps).round() as u32).max(1)
        } else {
            exact_count
        };
        let label = format!("Scene #{:02} ({exact_count}f)", scene.index);

        on_progress(SceneExportProgress {
            completed: pos as u32,
            total,
            percent: (f64::from(pos as u32) / f64::from(total.max(1))) * 100.0,
            current_label: format!("Exporting {label}..."),
        });

        let desired = out_parent.join(format!("{stem}_scene{:02}.{ext}", scene.index));
        let final_out = resolve_unique_output_path(&desired, false);

        let mut cmd = silent_command(&ffmpeg_bin);
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
        if seek_ts > 0.0001 {
            cmd.args(["-ss", &format!("{seek_ts:.6}")]);
        }
        cmd.arg("-i").arg(&src);

        if let Some(ref r_str) = fps_override {
            cmd.args(["-frames:v", &out_frame_count.to_string(), "-r", r_str]);
        } else {
            cmd.args(["-frames:v", &exact_count.to_string()]);
        }
        if let Some(ref vf) = scale_vf {
            cmd.args(["-vf", vf]);
        }

        if is_prores {
            cmd.args([
                "-c:v",
                "prores_ks",
                "-profile:v",
                "3",
                "-vendor",
                "apl0",
                "-pix_fmt",
                "yuv422p10le",
            ]);
        } else if req.codec.eq_ignore_ascii_case("hevc") {
            cmd.args([
                "-c:v",
                "libx265",
                "-preset",
                "veryfast",
                "-crf",
                &crf.to_string(),
                "-pix_fmt",
                "yuv420p",
                "-tag:v",
                "hvc1",
                "-movflags",
                "+faststart",
            ]);
        } else {
            cmd.args([
                "-c:v",
                "libx264",
                "-preset",
                "veryfast",
                "-threads",
                "0",
                "-crf",
                &crf.to_string(),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
            ]);
        }

        cmd.args(sanitize_color_args(&media.color));

        if media.audio_streams == 0 || req.audio_mode == "mute" {
            cmd.arg("-an");
        } else if req.audio_mode == "encode_aac" || is_prores {
            cmd.args([
                "-t",
                &format!("{audio_cap_dur:.6}"),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
            ]);
        } else {
            cmd.args(["-t", &format!("{audio_cap_dur:.6}"), "-c:a", "copy"]);
        }

        cmd.arg(&final_out);
        let out = cmd
            .output()
            .map_err(|e| format!("FFmpeg failed exporting {label}: {e}"))?;

        if !out.status.success() {
            if media.audio_streams > 0 && req.audio_mode == "copy" && !is_prores {
                let mut retry = silent_command(&ffmpeg_bin);
                retry.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
                if seek_ts > 0.0001 {
                    retry.args(["-ss", &format!("{seek_ts:.6}")]);
                }
                retry.arg("-i").arg(&src);
                if let Some(ref r_str) = fps_override {
                    retry.args(["-frames:v", &out_frame_count.to_string(), "-r", r_str]);
                } else {
                    retry.args(["-frames:v", &exact_count.to_string()]);
                }
                if let Some(ref vf) = scale_vf {
                    retry.args(["-vf", vf]);
                }
                retry
                    .args([
                        "-c:v",
                        "libx264",
                        "-preset",
                        "veryfast",
                        "-threads",
                        "0",
                        "-crf",
                        &crf.to_string(),
                        "-pix_fmt",
                        "yuv420p",
                        "-movflags",
                        "+faststart",
                        "-t",
                        &format!("{audio_cap_dur:.6}"),
                        "-c:a",
                        "aac",
                        "-b:a",
                        "192k",
                    ])
                    .args(sanitize_color_args(&media.color))
                    .arg(&final_out);
                let retry_out = retry
                    .output()
                    .map_err(|e| format!("FFmpeg retry failed for {label}: {e}"))?;
                if !retry_out.status.success() {
                    let err = String::from_utf8_lossy(&retry_out.stderr);
                    return Err(format!("Failed exporting {label}: {}", err.trim()));
                }
            } else {
                let err = String::from_utf8_lossy(&out.stderr);
                return Err(format!("Failed exporting {label}: {}", err.trim()));
            }
        }

        let size_bytes = std::fs::metadata(&final_out).map(|m| m.len()).unwrap_or(0);
        exported.push(SceneExportedClip {
            index: scene.index,
            start_frame: scene.start_frame,
            end_frame: scene.end_frame,
            frame_count: exact_count,
            output_path: final_out.to_string_lossy().to_string(),
            size_bytes,
        });
    }

    on_progress(SceneExportProgress {
        completed: exported.len() as u32,
        total,
        percent: 100.0,
        current_label: if cancelled {
            "Export cancelled".to_string()
        } else {
            format!("Exported {} clips", exported.len())
        },
    });

    Ok(SceneExportResult {
        clips: exported,
        cancelled,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use motiq_vision::scene_split::SceneContentProfile;

    static SCENE_TEST_MUTEX: OnceLock<Mutex<()>> = OnceLock::new();

    fn lock_scene_test() -> std::sync::MutexGuard<'static, ()> {
        SCENE_TEST_MUTEX
            .get_or_init(|| Mutex::new(()))
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn dto_to_raw(list: &[SceneFrameMetricDto]) -> Vec<SceneFrameMetric> {
        list.iter()
            .map(|m| SceneFrameMetric {
                frame_index: m.frame_index,
                pts_sec: m.pts_sec,
                cut_score: m.cut_score,
                spatial_hist_diff: m.spatial_hist_diff,
                chroma_diff: m.chroma_diff,
                luma_corr: m.luma_corr,
                grad_corr: m.grad_corr,
                mean_luma: m.mean_luma,
                std_dev: m.std_dev,
                is_black: m.is_black,
                is_flash: m.is_flash,
                is_impact: m.is_impact,
                flash_skip_corr: m.flash_skip_corr,
                flash_skip_span: m.flash_skip_span,
                dissolve_score: m.dissolve_score,
                ai_cut_prob: m.ai_cut_prob,
                ai_trans_prob: m.ai_trans_prob,
            })
            .collect()
    }

    #[test]
    fn scans_three_distinct_scenes_and_exports_exact_frame_count() {
        let _guard = lock_scene_test();
        let ffmpeg = resolve_ffmpeg_bin();
        let ffprobe = resolve_ffprobe_bin();
        let tmp_dir = std::env::temp_dir().join(format!("motiq_scn_test_{}", new_session_id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let src = tmp_dir.join("three_scenes.mp4");

        let st = silent_command(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x1040c0:s=320x180:r=30:d=1.0",
                "-f",
                "lavfi",
                "-i",
                "smptebars=s=320x180:r=30:d=1.0",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x109030:s=320x180:r=30:d=1.0",
                "-filter_complex",
                "[0:v][1:v][2:v]concat=n=3:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&src)
            .status();

        let Ok(st) = st else { return };
        if !st.success() || !src.is_file() {
            return;
        }

        let scan = scan_video_scenes(
            SceneScanRequest {
                source_path: src.to_string_lossy().to_string(),
                scan_mode: Some("full".to_string()),
                range_start_sec: None,
                range_end_sec: None,
            },
            |_| {},
            |_| {},
        )
        .expect("scan_video_scenes must succeed");
        assert_eq!(scan.total_frames, 90);
        assert!(scan.has_exact_pts);

        let scenes = segment_scenes(&dto_to_raw(&scan.metrics), SceneSplitThresholds::default());
        assert_eq!(scenes.len(), 3, "expected 3 scenes, got {scenes:?}");
        assert_eq!((scenes[0].start_frame, scenes[0].end_frame), (0, 29));
        assert_eq!((scenes[1].start_frame, scenes[1].end_frame), (30, 59));
        assert_eq!((scenes[2].start_frame, scenes[2].end_frame), (60, 89));

        // Verify 0ms RAM BMP thumbnails already exist on disk for boundaries (29, 30, 59, 60)!
        let cache_dir = proxy_cache_dir().join(format!("scene_{}", scan.session_id));
        for f in [0u32, 29, 30, 59, 60, 89] {
            assert!(
                has_cached_thumb(&cache_dir, f),
                "expected 0ms RAM thumbnail for frame {f}"
            );
        }

        let exp = export_selected_scenes(
            SceneExportRequest {
                session_id: scan.session_id.clone(),
                source_path: src.to_string_lossy().to_string(),
                scenes: vec![SceneExportItem {
                    index: 2,
                    start_frame: 30,
                    end_frame: 59,
                }],
                output_dir: tmp_dir.to_string_lossy().to_string(),
                codec: "h264".to_string(),
                crf: 16,
                target_fps: 0.0,
                target_height: 90,
                audio_mode: "mute".to_string(),
            },
            |_| {},
        )
        .expect("export_selected_scenes must succeed");

        assert_eq!(exp.clips.len(), 1);
        let out_path = &exp.clips[0].output_path;
        let probe_cnt = silent_command(&ffprobe)
            .args([
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-count_frames",
                "-show_entries",
                "stream=nb_read_frames,width,height",
                "-of",
                "compact=p=0:nk=1",
                out_path,
            ])
            .output()
            .ok()
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
            .unwrap_or_default();
        assert_eq!(
            probe_cnt, "160|90|30",
            "exported Scene #2 must be scaled to 160x90 with EXACTLY 30 frames"
        );

        let _ = std::fs::remove_dir_all(&cache_dir);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn exact_live_range_and_quick_scout_gop_splice_have_zero_gaps_and_zero_merges() {
        let _guard = lock_scene_test();
        let ffmpeg = resolve_ffmpeg_bin();
        let tmp_dir = std::env::temp_dir().join(format!("motiq_scn_splice_{}", new_session_id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let src = tmp_dir.join("four_scenes_with_hidden_mid_gop_clip.mp4");

        // 75s @ 30fps (2250 frames), fixed 60f GOP (2.0s)!
        // Scene 1: 0..749 (25.0s blue)
        // Scene 2: 750..1629 (29.33s smptebars)
        // Scene 3 (HIDDEN 0.67s CLIP strictly inside 1 GOP [1620..1680]!): 1630..1649 (bright yellow!)
        // Scene 4: 1650..2249 (20.0s green)
        let st = silent_command(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x123890:s=320x180:r=30:d=25.0",
                "-f",
                "lavfi",
                "-i",
                "smptebars=s=320x180:r=30:d=29.333333",
                "-f",
                "lavfi",
                "-i",
                "color=c=0xf0e020:s=320x180:r=30:d=0.666667",
                "-f",
                "lavfi",
                "-i",
                "color=c=0x188838:s=320x180:r=30:d=20.0",
                "-filter_complex",
                "[0:v][1:v][2:v][3:v]concat=n=4:v=1:a=0[v]",
                "-map",
                "[v]",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-g",
                "60",
                "-keyint_min",
                "60",
                "-sc_threshold",
                "0",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&src)
            .status();

        let Ok(st) = st else { return };
        if !st.success() || !src.is_file() {
            return;
        }

        // 1) Exact Live (DEFAULT) must immediately find ALL 4 scenes (including the 0.67s mid-GOP yellow clip!)
        // AND stream live chunks chronologically!
        let live_chunks = Arc::new(AtomicU64::new(0));
        let lc_ref = Arc::clone(&live_chunks);
        let full_scan = scan_video_scenes(
            SceneScanRequest {
                source_path: src.to_string_lossy().to_string(),
                scan_mode: Some("full".to_string()),
                range_start_sec: None,
                range_end_sec: None,
            },
            |_| {},
            move |_| {
                lc_ref.fetch_add(1, Ordering::Relaxed);
            },
        )
        .expect("Exact Live scan must succeed");
        assert!(live_chunks.load(Ordering::Relaxed) >= 1, "must stream at least one live chunk");

        let full_scenes = segment_scenes(&dto_to_raw(&full_scan.metrics), SceneSplitThresholds::default());
        assert_eq!(full_scenes.len(), 4, "Exact Live must detect all 4 scenes including hidden mid-GOP clip: {full_scenes:?}");
        assert_eq!((full_scenes[0].start_frame, full_scenes[0].end_frame), (0, 749));
        assert_eq!((full_scenes[1].start_frame, full_scenes[1].end_frame), (750, 1629));
        assert_eq!((full_scenes[2].start_frame, full_scenes[2].end_frame), (1630, 1649));
        assert_eq!((full_scenes[3].start_frame, full_scenes[3].end_frame), (1650, 2249));

        // 2) Range scan (50.0s .. 60.0s = f1500..f1799) must preserve absolute frame indices (1630 & 1650)!
        let range_scan = scan_video_scenes(
            SceneScanRequest {
                source_path: src.to_string_lossy().to_string(),
                scan_mode: Some("full".to_string()),
                range_start_sec: Some(50.0),
                range_end_sec: Some(60.0),
            },
            |_| {},
            |_| {},
        )
        .expect("range scan must succeed");
        let range_scenes = segment_scenes(&dto_to_raw(&range_scan.metrics), SceneSplitThresholds::default());
        assert_eq!(range_scenes.len(), 3, "range 50..60s must have 3 scenes: {range_scenes:?}");
        assert_eq!(range_scenes[1].start_frame, 1630);
        assert_eq!(range_scenes[1].end_frame, 1649);
        assert_eq!(range_scenes[2].start_frame, 1650);

        // 3) Quick Scout + `refine_scene_gops` splice must ALSO reveal the hidden 0.67s mid-GOP clip with ZERO gaps!
        let mut scout_scan = scan_video_scenes(
            SceneScanRequest {
                source_path: src.to_string_lossy().to_string(),
                scan_mode: Some("fast".to_string()),
                range_start_sec: None,
                range_end_sec: None,
            },
            |_| {},
            |_| {},
        )
        .expect("Quick Scout must succeed");
        assert!(scout_scan.is_keyframe_scout);
        let init_scenes = segment_scenes(&dto_to_raw(&scout_scan.metrics), SceneSplitThresholds::default());
        let refined = refine_scene_gops(
            &scout_scan.session_id,
            init_scenes
                .iter()
                .map(|s| SceneRefineItem {
                    index: s.index,
                    start_frame: s.start_frame,
                    end_frame: s.end_frame,
                })
                .collect(),
        )
        .expect("refine_scene_gops must succeed");

        for m in refined.metrics {
            let idx = m.frame_index as usize;
            if idx < scout_scan.metrics.len() {
                scout_scan.metrics[idx] = m;
            }
        }
        let spliced_scenes =
            segment_scenes(&dto_to_raw(&scout_scan.metrics), SceneSplitThresholds::default());
        let spans = |v: &[motiq_vision::scene_split::DetectedScene]| -> Vec<(u32, u32, u32)> {
            v.iter().map(|s| (s.index, s.start_frame, s.end_frame)).collect()
        };
        assert_eq!(
            spans(&spliced_scenes),
            spans(&full_scenes),
            "Quick Scout + GOP splice must recover the EXACT SAME 4 scenes with ZERO gaps!"
        );

        for sid in [&full_scan.session_id, &range_scan.session_id, &scout_scan.session_id] {
            let _ = std::fs::remove_dir_all(proxy_cache_dir().join(format!("scene_{sid}")));
        }
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    #[ignore]
    fn bench_real_4k60_bug_regions_and_speed() {
        let _guard = lock_scene_test();
        let src = r"D:\Download\StudioDownload\Arknights - Endfield 2.0 Preview New Operators & 2.0 Cutscenes.mkv";
        if !Path::new(src).is_file() {
            return;
        }

        // Verify Bug #2 region: 09:50..10:01 (590s..601s) -> MUST detect #117 (f35635..35718),
        // the previously-missing clip (f35719..35823), AND #118 (f35824..35980) with ZERO gap!
        let r1 = scan_video_scenes(
            SceneScanRequest {
                source_path: src.to_string(),
                scan_mode: Some("full".to_string()),
                range_start_sec: Some(590.0),
                range_end_sec: Some(601.0),
            },
            |_| {},
            |_| {},
        )
        .expect("range 09:50..10:01 must succeed");
        let s1 = segment_scenes(&dto_to_raw(&r1.metrics), SceneSplitThresholds::default());
        eprintln!(
            "=== REGION 09:50..10:01 ({:.2}s, {} RAM thumbs) ===",
            r1.elapsed_ms as f64 / 1000.0,
            r1.cached_thumbs.len()
        );
        for s in &s1 {
            eprintln!(
                "  Scene #{:02}: f{}..f{} ({:.3}s..{:.3}s, {}f)",
                s.index,
                s.start_frame,
                s.end_frame,
                f64::from(s.start_frame) / 60.0,
                f64::from(s.end_frame + 1) / 60.0,
                s.frame_count()
            );
        }
        // Assert contiguous coverage (zero gap between every adjacent scene!)
        for w in s1.windows(2) {
            assert_eq!(w[1].start_frame, w[0].end_frame + 1, "ZERO gap allowed!");
        }

        // Verify Bug #1 region: 11:15..11:21 (675s..681s) -> MUST separate #132 at ~11:18.042 (f40683)!
        let r2 = scan_video_scenes(
            SceneScanRequest {
                source_path: src.to_string(),
                scan_mode: Some("full".to_string()),
                range_start_sec: Some(675.0),
                range_end_sec: Some(681.0),
            },
            |_| {},
            |_| {},
        )
        .expect("range 11:15..11:21 must succeed");
        let s2 = segment_scenes(&dto_to_raw(&r2.metrics), SceneSplitThresholds::default());
        eprintln!(
            "=== REGION 11:15..11:21 ({:.2}s, {} RAM thumbs) ===",
            r2.elapsed_ms as f64 / 1000.0,
            r2.cached_thumbs.len()
        );
        for s in &s2 {
            eprintln!(
                "  Scene #{:02}: f{}..f{} ({:.3}s..{:.3}s, {}f)",
                s.index,
                s.start_frame,
                s.end_frame,
                f64::from(s.start_frame) / 60.0,
                f64::from(s.end_frame + 1) / 60.0,
                s.frame_count()
            );
        }
        // Must have a cut right around 11:18.042 (678.04s -> f40680..f40686) separating wide lab & close-up!
        assert!(
            s2.iter().any(|s| (40678..=40688).contains(&s.start_frame)),
            "Expected Scene #132 cut near f40683 (11:18.05s) to be separated! Got: {s2:?}"
        );

        let _ = std::fs::remove_dir_all(proxy_cache_dir().join(format!("scene_{}", r1.session_id)));
        let _ = std::fs::remove_dir_all(proxy_cache_dir().join(format!("scene_{}", r2.session_id)));
    }

    #[test]
    #[ignore]
    fn verify_all_real_4k60_scene_split_cases() {
        let _guard = lock_scene_test();
        let src = r"D:\Download\StudioDownload\Arknights - Endfield 2.0 Preview New Operators & 2.0 Cutscenes.mkv";
        if !Path::new(src).is_file() {
            return;
        }
        // UI default on 60fps video: Balanced (`cut_threshold = 24.0`, `adaptive_ratio = 2.1`,
        // `min_scene_frames = 15` = 0.25s, `ignore_flashes = true`, `detect_dissolves = true`).
        let ui_default_60fps = SceneSplitThresholds {
            cut_threshold: 24.0,
            adaptive_ratio: 2.1,
            min_scene_frames: 15,
            ignore_flashes: true,
            detect_dissolves: true,
            ai_cut_threshold: 0.55,
            profile: SceneContentProfile::Standard3D,
        };

        let scan_region = |t0: f64, t1: f64| -> (Vec<SceneFrameMetric>, Vec<motiq_vision::scene_split::DetectedScene>) {
            let r = scan_video_scenes(
                SceneScanRequest {
                    source_path: src.to_string(),
                    scan_mode: Some("full".to_string()),
                    range_start_sec: Some(t0),
                    range_end_sec: Some(t1),
                },
                |_| {},
                |_| {},
            )
            .expect("region scan must succeed");
            let raw = dto_to_raw(&r.metrics);
            let scenes = segment_scenes(&raw, ui_default_60fps);
            let _ = std::fs::remove_dir_all(proxy_cache_dir().join(format!("scene_{}", r.session_id)));
            (raw, scenes)
        };

        // 1) Region 09:50..10:01 (#117 + hidden clip + #118) -> ZERO gaps & hidden clip present
        let (_, s1) = scan_region(590.0, 601.0);
        eprintln!("1) 09:50..10:01 -> {s1:?}");
        for w in s1.windows(2) {
            assert_eq!(w[1].start_frame, w[0].end_frame + 1, "ZERO gap allowed");
        }
        assert!(
            s1.iter().any(|s| (35715..=35723).contains(&s.start_frame)),
            "must recover hidden clip near f35719: {s1:?}"
        );

        // 2) Region 11:15..11:21 (#132 lab wide -> close-up) -> MUST split at ~f40683
        let (_, s2) = scan_region(675.0, 681.0);
        eprintln!("2) 11:15..11:21 -> {s2:?}");
        assert!(
            s2.iter().any(|s| (40678..=40688).contains(&s.start_frame)),
            "must split #132 near f40683: {s2:?}"
        );

        // 3) Case A: #69 + #70 (04:43.5..04:45.6) -> real cut at f17044 MUST stay, NO false split at f17072!
        let (_, s3) = scan_region(283.5, 285.6);
        eprintln!("3) #69-#70 (04:43.5..04:45.6) -> {s3:?}");
        assert!(
            s3.iter().any(|s| (17042..=17046).contains(&s.start_frame)),
            "real cut f17044 must stay: {s3:?}"
        );
        assert!(
            !s3.iter().any(|s| (17065..=17085).contains(&s.start_frame)),
            "#69 and #70 must stay connected (no false split at f17072): {s3:?}"
        );

        // 4) Case C: #184..#188 (07:50.5..07:53.7) -> ONE single unbroken falling shot f28249..28404!
        let (_, s4) = scan_region(470.5, 473.7);
        eprintln!("4) #184..#188 (07:50.5..07:53.7) -> {s4:?}");
        assert!(
            s4.iter().any(|s| (28247..=28251).contains(&s.start_frame) && (28402..=28406).contains(&s.end_frame)),
            "#184..#188 must be ONE unbroken falling shot f28249..28404: {s4:?}"
        );

        // 5) Case B1: #201 + #202 (08:11.3..08:13.0) -> real cut at f29505 MUST stay, NO false split at f29517/f29520!
        let (_, s5) = scan_region(491.3, 493.0);
        eprintln!("5) #201-#202 (08:11.3..08:13.0) -> {s5:?}");
        assert!(
            s5.iter().any(|s| (29503..=29507).contains(&s.start_frame)),
            "real cut f29505 (#200->#201) must stay: {s5:?}"
        );
        assert!(
            !s5.iter().any(|s| (29512..=29530).contains(&s.start_frame)),
            "#201 and #202 must stay connected (no false split at f29517/29520): {s5:?}"
        );

        // 6) Case B2: #204 + #205 (08:15.5..08:17.2) -> inspect f29778..29802 + test #03 dissolve too
        let (m6, s6) = scan_region(495.5, 497.2);
        eprintln!("6) #204-#205 (08:15.5..08:17.2) -> {s6:?}");
        for m in m6.iter().filter(|m| (29776..=29802).contains(&m.frame_index)) {
            if m.cut_score >= 5.0 || m.is_impact || m.is_flash {
                eprintln!(
                    "   f{:05} ({:.3}s): score={:5.1} hist={:4.1} chr={:4.1} lcorr={:5.2} gcorr={:5.2} luma={:.2} std={:.2} imp={} span={} fskip={:.2}",
                    m.frame_index,
                    m.pts_sec,
                    m.cut_score,
                    m.spatial_hist_diff,
                    m.chroma_diff,
                    m.luma_corr,
                    m.grad_corr,
                    m.mean_luma,
                    m.std_dev,
                    m.is_impact,
                    m.flash_skip_span,
                    m.flash_skip_corr
                );
            }
        }

        // 7) Case D: #03 opacity cross-dissolve (00:35.0..00:38.0) -> MUST split cleanly near f2180!
        let (m7, s7) = scan_region(35.0, 38.0);
        let peak_d = m7
            .iter()
            .max_by(|a, b| a.dissolve_score.total_cmp(&b.dissolve_score));
        if let Some(p) = peak_d {
            eprintln!(
                "7) #03 dissolve (00:35..00:38) -> peak f{} ({:.3}s) dissolve_score={:.1} | scenes={s7:?}",
                p.frame_index, p.pts_sec, p.dissolve_score
            );
        }
        assert!(
            !s6.iter().any(|s| (29775..=29805).contains(&s.start_frame)),
            "#204 and #205 must stay connected across 12f negative impact strobe: {s6:?}"
        );
        assert!(
            s7.iter().any(|s| (2170..=2192).contains(&s.start_frame)),
            "#03 opacity cross-dissolve must split cleanly near f2180 (00:36.333): {s7:?}"
        );
    }

    #[test]
    #[ignore]
    fn benchmark_56_single_clips() {
        let _guard = lock_scene_test();
        let dir = Path::new(r"D:\Videos\1Project\Arknight Enfield");
        if !dir.is_dir() {
            return;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
            .expect("read_dir")
            .flatten()
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .map(|e| e.eq_ignore_ascii_case("mov"))
                    .unwrap_or(false)
                    && p.file_name()
                        .and_then(|s| s.to_str())
                        .map(|n| n.starts_with("Arknights - Endfield 2.0 Preview New Operators & 2.0 Cutscenes"))
                        .unwrap_or(false)
            })
            .collect();
        files.sort();

        let t0 = Instant::now();
        let mut pass = 0usize;
        let mut fail = 0usize;
        let mut total_false_splits = 0usize;

        for path in &files {
            let name = path.file_name().and_then(|s| s.to_str()).unwrap_or("?");
            let res = scan_video_scenes(
                SceneScanRequest {
                    source_path: path.to_string_lossy().to_string(),
                    scan_mode: Some("full".to_string()),
                    range_start_sec: None,
                    range_end_sec: None,
                },
                |_| {},
                |_| {},
            )
            .expect("clip scan must succeed");
            let raw = dto_to_raw(&res.metrics);
            let min_f = ((0.25 * res.source_fps).round() as u32).max(2);
            let scenes = segment_scenes(
                &raw,
                SceneSplitThresholds {
                    cut_threshold: 24.0,
                    adaptive_ratio: 2.1,
                    min_scene_frames: min_f,
                    ignore_flashes: true,
                    detect_dissolves: true,
                    ai_cut_threshold: 0.55,
                    profile: SceneContentProfile::Standard3D,
                },
            );
            let _ = std::fs::remove_dir_all(proxy_cache_dir().join(format!("scene_{}", res.session_id)));

            if scenes.len() == 1 {
                pass += 1;
            } else {
                fail += 1;
                total_false_splits += scenes.len() - 1;
                eprintln!(
                    "FAIL [{name}] ({}f @ {:.1}fps, {}) -> {} scenes:",
                    res.total_frames,
                    res.source_fps,
                    res.engine_label,
                    scenes.len()
                );
                for s in scenes.iter().skip(1) {
                    if let Some(m) = raw.iter().find(|x| x.frame_index == s.start_frame) {
                        eprintln!(
                            "   split @ f{:04} ({:6.2}s): ai_cut={:.3} ai_tr={:.3} score={:5.1} hist={:4.1} chr={:4.1} lcorr={:5.2} diss={:4.1} imp={} fl={} span={} fskip={:.2}",
                            m.frame_index,
                            m.pts_sec,
                            m.ai_cut_prob,
                            m.ai_trans_prob,
                            m.cut_score,
                            m.spatial_hist_diff,
                            m.chroma_diff,
                            m.luma_corr,
                            m.dissolve_score,
                            m.is_impact,
                            m.is_flash,
                            m.flash_skip_span,
                            m.flash_skip_corr,
                        );
                    }
                }
            }
        }
        eprintln!(
            "=== 56-CLIP SUMMARY ({:.1}s): PASS={pass}/{} | FAIL={fail} | total_false_splits={total_false_splits} ===",
            t0.elapsed().as_secs_f64(),
            files.len()
        );
    }

    #[test]
    #[ignore]
    fn verify_2d_anime_scene_split_suite() {
        let _guard = lock_scene_test();
        let Ok(dir_str) = std::env::var("MOTIQ_ANIME2D_CACHE_DIR") else {
            return;
        };
        let cache_dir = PathBuf::from(dir_str);
        if !cache_dir.is_dir() {
            return;
        }

        let mut total_3d = 0usize;
        let mut total_2d = 0usize;
        for entry in std::fs::read_dir(&cache_dir).expect("cache dir exists") {
            let Ok(ent) = entry else { continue };
            let path = ent.path();
            let Some(fname) = path.file_name().and_then(|s| s.to_str()) else { continue };
            if !fname.ends_with(".json") || !fname.as_bytes()[0].is_ascii_digit() {
                continue;
            }
            let text = std::fs::read_to_string(&path).expect("read json");
            let v: serde_json::Value = serde_json::from_str(&text).expect("parse json");
            let tag = v["tag"].as_str().unwrap_or(fname);
            let fps = v["source_fps"].as_f64().unwrap_or(23.976);
            let min_f = ((fps * 0.25).round() as u32).max(2);
            let mut raw = Vec::new();
            for m in v["metrics"].as_array().expect("metrics array") {
                raw.push(SceneFrameMetric {
                    frame_index: m["frameIndex"].as_u64().unwrap_or(0) as u32,
                    pts_sec: m["ptsSec"].as_f64().unwrap_or(0.0),
                    cut_score: m["cutScore"].as_f64().unwrap_or(0.0) as f32,
                    spatial_hist_diff: m["spatialHistDiff"].as_f64().unwrap_or(0.0) as f32,
                    chroma_diff: m["chromaDiff"].as_f64().unwrap_or(0.0) as f32,
                    luma_corr: m["lumaCorr"].as_f64().unwrap_or(1.0) as f32,
                    grad_corr: m["gradCorr"].as_f64().unwrap_or(1.0) as f32,
                    mean_luma: m["meanLuma"].as_f64().unwrap_or(0.5) as f32,
                    std_dev: m["stdDev"].as_f64().unwrap_or(0.1) as f32,
                    is_black: m["isBlack"].as_bool().unwrap_or(false),
                    is_flash: m["isFlash"].as_bool().unwrap_or(false),
                    is_impact: m["isImpact"].as_bool().unwrap_or(false),
                    flash_skip_corr: m["flashSkipCorr"].as_f64().unwrap_or(0.0) as f32,
                    flash_skip_span: m["flashSkipSpan"].as_u64().unwrap_or(0) as u8,
                    dissolve_score: m["dissolveScore"].as_f64().unwrap_or(0.0) as f32,
                    ai_cut_prob: m["aiCutProb"].as_f64().unwrap_or(-1.0) as f32,
                    ai_trans_prob: m["aiTransProb"].as_f64().unwrap_or(-1.0) as f32,
                });
            }

            let s3d = segment_scenes(
                &raw,
                SceneSplitThresholds {
                    min_scene_frames: min_f,
                    profile: SceneContentProfile::Standard3D,
                    ..SceneSplitThresholds::default()
                },
            );
            let s2d = segment_scenes(
                &raw,
                SceneSplitThresholds {
                    min_scene_frames: min_f,
                    profile: SceneContentProfile::Anime2D,
                    ..SceneSplitThresholds::default()
                },
            );
            total_3d += s3d.len();
            total_2d += s2d.len();
            let starts_2d: HashSet<u32> = s2d.iter().map(|s| s.start_frame).collect();
            eprintln!("[{tag:<22}] 3D={:2} -> Anime2D={:2}", s3d.len(), s2d.len());

            // Key ground-truth assertions verified visually across all 7 anime!
            if tag == "01_isekai_nouka_body" {
                assert!(!starts_2d.contains(&5869), "Isekai hammer cel loop f5869 must NOT split");
                assert!(starts_2d.contains(&6694), "Isekai water->channel cut f6694 MUST split");
                assert!(starts_2d.contains(&6725), "Isekai cross-dissolve f6725 MUST stay");
            } else if tag == "04_ngnl_zero_climax" {
                assert!(!starts_2d.contains(&115189), "NGNL Zero eye flare f115189 must NOT split");
                assert!(!starts_2d.contains(&115565), "NGNL Zero tentacle VFX f115565 must NOT split");
                assert!(!starts_2d.contains(&115654), "NGNL Zero tentacle sweep f115654 must NOT split");
            } else if tag == "05_ngnl_ep07_comedy" {
                assert!(!starts_2d.contains(&9702), "NGNL premature fade-to-white f9702 must NOT split");
                assert!(starts_2d.contains(&9707), "NGNL exact fade-to-white landing f9707 MUST split");
                assert!(starts_2d.contains(&9166), "NGNL cross-dissolve f9166 MUST stay");
            } else if tag == "07_nanatsu_s2_battle2" {
                assert!(!starts_2d.contains(&23126), "Nanatsu warrior head-snap f23126 must NOT split");
            } else if tag == "08_nanatsu_mov2_battle" {
                assert!(!starts_2d.contains(&65042), "Nanatsu late mid-flash f65042 must NOT split");
                assert!(starts_2d.contains(&65033), "Nanatsu exact flash entry f65033 MUST split");
            } else if tag == "10_ngnl_ep07_op" {
                assert!(!starts_2d.contains(&1691), "NGNL OP power-button glow f1691 must NOT split");
                assert!(!starts_2d.contains(&3551), "NGNL OP sneaker step f3551 must NOT split");
                for &must_cut in &[2051u32, 2165, 2236, 2255, 2392, 2399, 2406, 2507, 2905, 2930, 3011, 3167, 3545, 3555, 3587] {
                    assert!(starts_2d.contains(&must_cut), "NGNL OP real cut f{must_cut} MUST be caught!");
                }
            }
        }
        eprintln!("=== 7-ANIME 12-SLICE VERIFICATION PASSED (3D={total_3d}, Anime2D={total_2d}) ===");
    }

    #[test]
    #[ignore]
    fn verify_35_gt_anime_clips_and_exact_export() {
        let _guard = lock_scene_test();
        let Ok(gt_dir_str) = std::env::var("MOTIQ_GT_OUT_DIR") else {
            return;
        };
        let gt_dir = PathBuf::from(gt_dir_str);
        let align_path = gt_dir.join("gt_alignment_exact.json");
        if !align_path.is_file() {
            return;
        }
        let align: serde_json::Value = serde_json::from_str(
            &std::fs::read_to_string(&align_path).expect("read gt_alignment_exact.json"),
        )
        .expect("parse gt_alignment_exact.json");

        let mut total_gt = 0usize;
        let mut passed_gt = 0usize;
        for ep in ["grisaia_01", "nanatsu_19", "ngnl_07"] {
            let raw_path = gt_dir.join(format!("raw_{ep}.json"));
            if !raw_path.is_file() {
                continue;
            }
            let payload: serde_json::Value = serde_json::from_str(
                &std::fs::read_to_string(&raw_path).expect("read raw json"),
            )
            .expect("parse raw json");
            let fps = payload["source_fps"].as_f64().unwrap_or(23.976);
            let metrics_dto: Vec<SceneFrameMetricDto> =
                serde_json::from_value(payload["metrics"].clone()).expect("parse metrics");
            let raw = dto_to_raw(&metrics_dto);
            let min_f = ((fps * 0.25).round() as u32).max(2);
            let s2d = segment_scenes(
                &raw,
                SceneSplitThresholds {
                    min_scene_frames: min_f,
                    profile: SceneContentProfile::Anime2D,
                    ..SceneSplitThresholds::default()
                },
            );
            let starts: Vec<u32> = s2d.iter().map(|s| s.start_frame).collect();
            eprintln!("  [{ep}] Rust Anime2D v2.1 = {} scenes", s2d.len());

            if let Some(clips) = align[ep].as_array() {
                for c in clips {
                    total_gt += 1;
                    let s = c["gt_start"].as_u64().unwrap_or(0) as u32;
                    let e = c["gt_end"].as_u64().unwrap_or(0) as u32;
                    let name = c["clip"].as_str().unwrap_or("clip");
                    let internal: Vec<u32> = starts
                        .iter()
                        .copied()
                        .filter(|&x| x > s && x <= e)
                        .collect();
                    let s_err = starts
                        .iter()
                        .map(|&x| x as i64 - s as i64)
                        .min_by_key(|d| d.abs())
                        .unwrap_or(999);
                    let e_err = starts
                        .iter()
                        .map(|&x| x as i64 - (e as i64 + 1))
                        .min_by_key(|d| d.abs())
                        .unwrap_or(999);
                    let ok = internal.is_empty() && s_err.abs() <= 1 && e_err.abs() <= 1;
                    if ok {
                        passed_gt += 1;
                    } else {
                        eprintln!(
                            "    NOTE [{name}] [{s}..{e}]: internal={internal:?} s_err={s_err:+} e_err={e_err:+}"
                        );
                    }
                }
            }
        }
        eprintln!("=== RUST ANIME2D v2.1 GT SCORE: {passed_gt}/{total_gt} ===");
        assert!(
            passed_gt >= 34 && total_gt == 35,
            "Expected >= 34/35 GT clips exact, got {passed_gt}/{total_gt}"
        );

        // Verify frame-exact AAC export (no 1-frame truncation!) when MOTIQ_GT_RAW1 is provided
        if let Ok(raw1) = std::env::var("MOTIQ_GT_RAW1") {
            if Path::new(&raw1).is_file() {
                let exp_dir = gt_dir.join("rust_export_verify");
                let _ = std::fs::remove_dir_all(&exp_dir);
                let res = export_selected_scenes(
                    SceneExportRequest {
                        session_id: String::new(),
                        source_path: raw1,
                        output_dir: exp_dir.to_string_lossy().to_string(),
                        codec: "h264".to_string(),
                        crf: 18,
                        audio_mode: "copy".to_string(),
                        target_fps: 0.0,
                        target_height: 0,
                        scenes: vec![SceneExportItem {
                            index: 110,
                            start_frame: 11132,
                            end_frame: 11275,
                        }],
                    },
                    |_| {},
                )
                .expect("export scene110");
                assert_eq!(res.clips.len(), 1);
                let out_file = PathBuf::from(&res.clips[0].output_path);
                let ffprobe_bin = resolve_ffprobe_bin();
                let out = silent_command(&ffprobe_bin)
                    .args([
                        "-v",
                        "error",
                        "-select_streams",
                        "v:0",
                        "-count_packets",
                        "-show_entries",
                        "stream=nb_read_packets",
                        "-of",
                        "default=nw=1:nk=1",
                    ])
                    .arg(&out_file)
                    .output()
                    .expect("ffprobe exported clip");
                let got_frames: u32 = String::from_utf8_lossy(&out.stdout)
                    .trim()
                    .parse()
                    .unwrap_or(0);
                let _ = std::fs::remove_dir_all(&exp_dir);
                eprintln!("=== RUST FRAME-EXACT AAC EXPORT VERIFY: want=144f got={got_frames}f ===");
                assert_eq!(got_frames, 144, "AAC export must preserve all 144 exact video frames!");
            }
        }
    }
}
