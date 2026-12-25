use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use motiq_core::JobConfig;
use motiq_media::{MediaInfo, silent_command};
use serde::{Deserialize, Serialize};

/// Auto-expiry lifetime for abandoned chunk checkpoints: 2 days (48 hours).
pub const CHECKPOINT_MAX_AGE_HOURS: u64 = 48;
pub const CHECKPOINT_MAX_AGE_SECS: u64 = CHECKPOINT_MAX_AGE_HOURS * 3600;
pub const CHECKPOINT_SCHEMA_VERSION: u32 = 1;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletedChunkEntry {
    pub chunk_index: u64,
    pub start_input_frame: u64,
    pub end_input_frame: u64,
    pub start_out_k: u64,
    pub out_frames: u64,
    pub file_name: String,
    pub size_bytes: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChunkManifest {
    pub schema_version: u32,
    pub job_key: String,
    pub input_path: String,
    pub output_path: String,
    pub chunk_ext: String,
    pub frames_per_chunk: u64,
    pub total_input_frames_est: Option<u64>,
    pub target_fps_num: u64,
    pub target_fps_den: u64,
    pub encoder_used: String,
    pub completed_chunks: Vec<CompletedChunkEntry>,
    pub created_epoch_secs: u64,
    pub updated_epoch_secs: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointEvent {
    pub job_key: String,
    pub completed_chunks: u64,
    pub total_chunks_est: Option<u64>,
    pub cached_bytes: u64,
    pub cleared: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResumeCacheInfo {
    pub cache_dir: String,
    pub total_bytes: u64,
    pub job_count: u64,
    pub max_age_hours: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClearCacheResult {
    pub freed_bytes: u64,
    pub removed_jobs: u64,
}

pub fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Resolves Motiq's chunk checkpoint root directory (`%LOCALAPPDATA%\Motiq\cache\chunks`).
pub fn default_checkpoint_cache_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        PathBuf::from(local).join("Motiq").join("cache").join("chunks")
    } else {
        std::env::temp_dir().join("motiq_chunks")
    }
}

struct Fnv1a64(u64);

impl Fnv1a64 {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
        self.0 ^= 0xff;
        self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
    }

    fn write_str(&mut self, s: &str) {
        self.write_bytes(s.as_bytes());
    }

    fn write_u64(&mut self, v: u64) {
        self.write_bytes(&v.to_le_bytes());
    }

    fn write_f32(&mut self, v: f32) {
        self.write_bytes(&v.to_bits().to_le_bytes());
    }

    fn write_bool(&mut self, v: bool) {
        self.write_bytes(&[u8::from(v)]);
    }

    fn finish_hex(&self) -> String {
        format!("{:016x}", self.0)
    }
}

/// Computes a deterministic 16-hex key covering the input file identity and every
/// setting that changes rendered pixels, frame count, timing, or bitstream format.
pub fn compute_checkpoint_key(
    config: &JobConfig,
    media: &MediaInfo,
    encoder_used: &str,
    effective_flow_scale: f32,
    chunk_ext: &str,
) -> String {
    let mut h = Fnv1a64::new();
    h.write_u64(u64::from(CHECKPOINT_SCHEMA_VERSION));

    let norm_path = std::fs::canonicalize(&config.input_path)
        .unwrap_or_else(|_| config.input_path.clone())
        .to_string_lossy()
        .to_ascii_lowercase();
    h.write_str(&norm_path);

    if let Ok(meta) = std::fs::metadata(&config.input_path) {
        h.write_u64(meta.len());
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or(0);
        h.write_u64(mtime);
    }

    h.write_u64(u64::from(media.width));
    h.write_u64(u64::from(media.height));
    h.write_u64(media.r_frame_rate.num());
    h.write_u64(media.r_frame_rate.den());
    h.write_u64(config.target_fps.num());
    h.write_u64(config.target_fps.den());
    h.write_bool(config.safe_fps);
    h.write_f32(config.slow_motion_factor);
    h.write_str(&config.vfi_model_id);
    h.write_str(config.sr_model_id.as_deref().unwrap_or(""));
    h.write_f32(effective_flow_scale);
    h.write_bool(config.fp16);
    h.write_bool(config.tta_ensemble);
    h.write_bool(config.preserve_hdr);
    h.write_str(encoder_used);
    h.write_str(chunk_ext);
    h.write_u64(u64::from(config.crf));
    h.write_f32(config.target_bitrate_mbps);
    h.write_str(&format!("{:?}", config.rate_control));
    h.write_str(&format!("{:?}", config.encode_preset));
    h.write_bool(config.force_10bit);
    h.write_bool(config.keep_alpha);
    h.write_str(&format!("{:?}", config.color_override));
    h.write_str(&format!("{:?}", config.dedup));
    h.write_str(&format!("{:?}", config.scene_detect));
    h.write_str(&format!("{:?}", config.roi_mask));
    h.write_str(&format!("{:?}", config.geometry));
    h.write_u64(config.chunk.frames_per_chunk);
    h.finish_hex()
}

pub fn chunk_file_name(chunk_index: u64, ext: &str) -> String {
    format!("chunk_{chunk_index:04}.{ext}")
}

pub fn chunk_part_name(chunk_index: u64, ext: &str) -> String {
    format!("chunk_{chunk_index:04}.part.{ext}")
}

pub fn manifest_path(job_dir: &Path) -> PathBuf {
    job_dir.join("manifest.json")
}

pub fn save_manifest_atomic(job_dir: &Path, manifest: &ChunkManifest) -> Result<(), std::io::Error> {
    std::fs::create_dir_all(job_dir)?;
    let target = manifest_path(job_dir);
    let tmp = job_dir.join("manifest.json.tmp");
    let json = serde_json::to_string_pretty(manifest).map_err(std::io::Error::other)?;
    std::fs::write(&tmp, json)?;
    if let Err(_) = std::fs::rename(&tmp, &target) {
        std::fs::copy(&tmp, &target)?;
        let _ = std::fs::remove_file(&tmp);
    }
    Ok(())
}

/// Loads a checkpoint manifest if valid and verifies every recorded chunk file is contiguous,
/// present on disk, and non-empty. Drops any invalid trailing chunks.
pub fn load_verified_manifest(
    job_dir: &Path,
    expected_key: &str,
    expected_chunk_ext: &str,
    expected_frames_per_chunk: u64,
    max_age_secs: u64,
) -> Option<ChunkManifest> {
    let raw = std::fs::read_to_string(manifest_path(job_dir)).ok()?;
    let mut manifest: ChunkManifest =
        serde_json::from_str(raw.trim_start_matches('\u{feff}')).ok()?;
    if manifest.schema_version != CHECKPOINT_SCHEMA_VERSION
        || manifest.job_key != expected_key
        || manifest.chunk_ext != expected_chunk_ext
        || manifest.frames_per_chunk != expected_frames_per_chunk
    {
        return None;
    }

    let now = now_epoch_secs();
    if now.saturating_sub(manifest.updated_epoch_secs) >= max_age_secs {
        let _ = std::fs::remove_dir_all(job_dir);
        return None;
    }

    let mut verified = Vec::new();
    let mut expected_chunk_idx = 0u64;
    let mut expected_start_input = 0u64;
    let mut expected_start_out = 0u64;

    for entry in manifest.completed_chunks.into_iter() {
        if entry.chunk_index != expected_chunk_idx
            || entry.start_input_frame != expected_start_input
            || entry.start_out_k != expected_start_out
            || entry.end_input_frame <= entry.start_input_frame
            || entry.out_frames == 0
        {
            break;
        }
        let chunk_path = job_dir.join(&entry.file_name);
        let actual_size = std::fs::metadata(&chunk_path).ok().map(|m| m.len()).unwrap_or(0);
        if actual_size == 0 || actual_size != entry.size_bytes {
            break;
        }
        expected_chunk_idx += 1;
        expected_start_input = entry.end_input_frame;
        expected_start_out = entry.start_out_k + entry.out_frames;
        verified.push(entry);
    }

    if verified.is_empty() {
        return None;
    }
    manifest.completed_chunks = verified;
    Some(manifest)
}

pub fn remove_job_checkpoint(cache_dir: &Path, job_key: &str) -> u64 {
    let clean_key: String = job_key
        .chars()
        .filter(|c| c.is_ascii_hexdigit())
        .collect();
    if clean_key.is_empty() || clean_key != job_key {
        return 0;
    }
    let dir = cache_dir.join(&clean_key);
    if !dir.is_dir() {
        return 0;
    }
    let size = dir_size_bytes(&dir);
    let _ = std::fs::remove_dir_all(&dir);
    size
}

pub fn dir_size_bytes(path: &Path) -> u64 {
    let Ok(entries) = std::fs::read_dir(path) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in entries.flatten() {
        let p = entry.path();
        if p.is_dir() {
            total = total.saturating_add(dir_size_bytes(&p));
        } else if let Ok(meta) = entry.metadata() {
            total = total.saturating_add(meta.len());
        }
    }
    total
}

fn dir_last_updated_secs(dir: &Path) -> u64 {
    let mp = manifest_path(dir);
    if let Ok(raw) = std::fs::read_to_string(&mp) {
        if let Ok(m) = serde_json::from_str::<ChunkManifest>(raw.trim_start_matches('\u{feff}')) {
            return m.updated_epoch_secs;
        }
    }
    std::fs::metadata(dir)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// Deletes any checkpoint subfolder older than `max_age_secs` (default 48h / 2 days).
pub fn prune_expired_checkpoints(cache_dir: &Path, max_age_secs: u64) -> ClearCacheResult {
    prune_expired_checkpoints_at(cache_dir, max_age_secs, now_epoch_secs())
}

pub fn prune_expired_checkpoints_at(
    cache_dir: &Path,
    max_age_secs: u64,
    now_secs: u64,
) -> ClearCacheResult {
    let mut freed_bytes = 0u64;
    let mut removed_jobs = 0u64;
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return ClearCacheResult {
            freed_bytes: 0,
            removed_jobs: 0,
        };
    };

    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let updated = dir_last_updated_secs(&path);
        if now_secs.saturating_sub(updated) >= max_age_secs {
            let sz = dir_size_bytes(&path);
            if std::fs::remove_dir_all(&path).is_ok() {
                freed_bytes = freed_bytes.saturating_add(sz);
                removed_jobs += 1;
            }
        }
    }

    ClearCacheResult {
        freed_bytes,
        removed_jobs,
    }
}

pub fn inspect_resume_cache(cache_dir: &Path) -> ResumeCacheInfo {
    let mut total_bytes = 0u64;
    let mut job_count = 0u64;
    if let Ok(entries) = std::fs::read_dir(cache_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                total_bytes = total_bytes.saturating_add(dir_size_bytes(&path));
                job_count += 1;
            }
        }
    }
    ResumeCacheInfo {
        cache_dir: cache_dir.to_string_lossy().to_string(),
        total_bytes,
        job_count,
        max_age_hours: CHECKPOINT_MAX_AGE_HOURS,
    }
}

pub fn clear_all_checkpoints(cache_dir: &Path) -> ClearCacheResult {
    let mut freed_bytes = 0u64;
    let mut removed_jobs = 0u64;
    let Ok(entries) = std::fs::read_dir(cache_dir) else {
        return ClearCacheResult {
            freed_bytes: 0,
            removed_jobs: 0,
        };
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            let sz = dir_size_bytes(&path);
            if std::fs::remove_dir_all(&path).is_ok() {
                freed_bytes = freed_bytes.saturating_add(sz);
                removed_jobs += 1;
            }
        }
    }
    ClearCacheResult {
        freed_bytes,
        removed_jobs,
    }
}

/// Concatenates completed chunk video files via FFmpeg stream-copy demuxer.
pub fn concat_chunk_files(
    ffmpeg_bin: &str,
    job_dir: &Path,
    chunk_files: &[CompletedChunkEntry],
    out_video: &Path,
) -> Result<(), std::io::Error> {
    if chunk_files.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "cannot concatenate zero chunk files",
        ));
    }
    if let Some(parent) = out_video.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }

    let list_path = job_dir.join("concat.txt");
    let mut list_body = String::new();
    for entry in chunk_files {
        let full = job_dir.join(&entry.file_name);
        let escaped = full
            .to_string_lossy()
            .replace('\\', "/")
            .replace('\'', "'\\''");
        list_body.push_str(&format!("file '{escaped}'\n"));
    }
    std::fs::write(&list_path, list_body)?;

    let output = silent_command(ffmpeg_bin)
        .args([
            "-y",
            "-v",
            "error",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
        ])
        .arg(&list_path)
        .args(["-c", "copy"])
        .arg(out_video)
        .output()?;

    let _ = std::fs::remove_file(&list_path);

    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(std::io::Error::other(format!(
            "ffmpeg chunk concat failed: {}",
            stderr.trim()
        )));
    }
    let len = std::fs::metadata(out_video).map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return Err(std::io::Error::other(
            "ffmpeg chunk concat produced an empty video file",
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn max_age_is_strictly_two_days() {
        assert_eq!(CHECKPOINT_MAX_AGE_HOURS, 48);
        assert_eq!(CHECKPOINT_MAX_AGE_SECS, 172_800);
    }

    #[test]
    fn prune_removes_folders_older_than_48h_and_keeps_recent() {
        let root = std::env::temp_dir().join(format!("motiq_ckpt_prune_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();

        let now = 1_800_000_000u64;
        let old_dir = root.join("0000000000000001");
        let fresh_dir = root.join("0000000000000002");
        std::fs::create_dir_all(&old_dir).unwrap();
        std::fs::create_dir_all(&fresh_dir).unwrap();

        let make_manifest = |key: &str, updated: u64| ChunkManifest {
            schema_version: CHECKPOINT_SCHEMA_VERSION,
            job_key: key.to_string(),
            input_path: "a.mp4".to_string(),
            output_path: "b.mp4".to_string(),
            chunk_ext: "mp4".to_string(),
            frames_per_chunk: 300,
            total_input_frames_est: Some(900),
            target_fps_num: 60,
            target_fps_den: 1,
            encoder_used: "libx264".to_string(),
            completed_chunks: vec![],
            created_epoch_secs: updated,
            updated_epoch_secs: updated,
        };

        // 49 hours old -> pruned
        save_manifest_atomic(
            &old_dir,
            &make_manifest("0000000000000001", now - 49 * 3600),
        )
        .unwrap();
        // 47 hours old -> kept
        save_manifest_atomic(
            &fresh_dir,
            &make_manifest("0000000000000002", now - 47 * 3600),
        )
        .unwrap();

        let res = prune_expired_checkpoints_at(&root, CHECKPOINT_MAX_AGE_SECS, now);
        assert_eq!(res.removed_jobs, 1);
        assert!(res.freed_bytes > 0);
        assert!(!old_dir.exists());
        assert!(fresh_dir.exists());

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn load_verified_manifest_rejects_mismatched_key_or_missing_chunk() {
        let root = std::env::temp_dir().join(format!("motiq_ckpt_verify_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let job_dir = root.join("abcdef0123456789");
        std::fs::create_dir_all(&job_dir).unwrap();

        let c0 = job_dir.join("chunk_0000.mp4");
        std::fs::write(&c0, b"video-bytes-0").unwrap();
        let now = now_epoch_secs();
        let manifest = ChunkManifest {
            schema_version: CHECKPOINT_SCHEMA_VERSION,
            job_key: "abcdef0123456789".to_string(),
            input_path: "a.mp4".to_string(),
            output_path: "b.mp4".to_string(),
            chunk_ext: "mp4".to_string(),
            frames_per_chunk: 300,
            total_input_frames_est: Some(600),
            target_fps_num: 60,
            target_fps_den: 1,
            encoder_used: "libx264".to_string(),
            completed_chunks: vec![
                CompletedChunkEntry {
                    chunk_index: 0,
                    start_input_frame: 0,
                    end_input_frame: 300,
                    start_out_k: 0,
                    out_frames: 600,
                    file_name: "chunk_0000.mp4".to_string(),
                    size_bytes: 13,
                },
                CompletedChunkEntry {
                    chunk_index: 1,
                    start_input_frame: 300,
                    end_input_frame: 600,
                    start_out_k: 600,
                    out_frames: 600,
                    file_name: "chunk_0001.mp4".to_string(),
                    size_bytes: 99,
                },
            ],
            created_epoch_secs: now,
            updated_epoch_secs: now,
        };
        save_manifest_atomic(&job_dir, &manifest).unwrap();

        assert!(
            load_verified_manifest(&job_dir, "wrongkey", "mp4", 300, CHECKPOINT_MAX_AGE_SECS)
                .is_none()
        );
        let ok = load_verified_manifest(
            &job_dir,
            "abcdef0123456789",
            "mp4",
            300,
            CHECKPOINT_MAX_AGE_SECS,
        )
        .unwrap();
        assert_eq!(ok.completed_chunks.len(), 1);
        assert_eq!(ok.completed_chunks[0].chunk_index, 0);

        let _ = std::fs::remove_dir_all(&root);
    }
}
