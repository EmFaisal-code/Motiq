use std::collections::{HashMap, HashSet};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use motiq_core::{ColorMetadata, ColorRange, FrameDescriptor, FramePool, PixelFormat};
use motiq_infer::{ModelRegistry, RifeVulkanEngine};
use motiq_media::{probe_media, resolve_ffmpeg_bin, resolve_ffprobe_bin, silent_command};
use motiq_pipeline::resolve_unique_output_path;
use motiq_vision::deadframe::{
    DeadframeAnalyzer, DeadframeThresholds, FrameAnalysis, FrameMotionClass, refine_bidirectional,
};
use serde::{Deserialize, Serialize};

use crate::cutter::{proxy_cache_dir, register_detect_preview_dir};

const ANALYSIS_W: usize = 480;
const ANALYSIS_H: usize = 270;
const DEFAULT_MAX_PREVIEW_FRAMES: u32 = 2400;

static DETECT_CANCEL: AtomicBool = AtomicBool::new(false);
static DETECT_EXPORT_CANCEL: AtomicBool = AtomicBool::new(false);
static DETECT_GEN: AtomicU64 = AtomicU64::new(0);
static DETECT_SESSION_SEQ: AtomicU64 = AtomicU64::new(1);

pub fn cancel_export() {
    DETECT_EXPORT_CANCEL.store(true, Ordering::Release);
}

struct DetectSessionMeta {
    dir: PathBuf,
    source_path: String,
    start_sec: f64,
    source_fps: f64,
}

static DETECT_SESSIONS: OnceLock<Mutex<HashMap<String, DetectSessionMeta>>> = OnceLock::new();

fn sessions_map() -> &'static Mutex<HashMap<String, DetectSessionMeta>> {
    DETECT_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()))
}

pub fn cancel_scan() {
    DETECT_CANCEL.store(true, Ordering::Release);
    DETECT_GEN.fetch_add(1, Ordering::AcqRel);
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug)]
#[serde(rename_all = "camelCase")]
pub struct DetectRoi {
    pub x: f32,
    pub y: f32,
    pub width: f32,
    pub height: f32,
}

impl DetectRoi {
    fn sanitized(self) -> Option<Self> {
        if !self.x.is_finite()
            || !self.y.is_finite()
            || !self.width.is_finite()
            || !self.height.is_finite()
        {
            return None;
        }
        let x = self.x.clamp(0.0, 0.96);
        let y = self.y.clamp(0.0, 0.96);
        let width = self.width.clamp(0.0, 1.0 - x);
        let height = self.height.clamp(0.0, 1.0 - y);
        if width < 0.04 || height < 0.04 {
            return None;
        }
        Some(Self { x, y, width, height })
    }
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectRoiRequest {
    pub source_path: String,
    pub start_sec: Option<f64>,
    pub total_frames: u32,
    pub source_fps: f64,
    pub width: u32,
    pub height: u32,
    pub roi: Option<DetectRoi>,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectRoiResult {
    pub frames: Vec<DetectFrameEntry>,
    pub roi: Option<DetectRoi>,
    pub elapsed_ms: u64,
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectScanRequest {
    pub source_path: String,
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    #[serde(default)]
    pub exact_frames: Option<u32>,
    pub max_preview_frames: Option<u32>,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectHotBlockDto {
    pub col: u8,
    pub row: u8,
    pub residual: f32,
    pub luma_delta: f32,
}

#[derive(Serialize, Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectFrameEntry {
    pub frame_index: u32,
    pub timestamp_sec: f64,
    pub classification: String, // "active" | "deadframe" | "light_only" | "camera_only" | "scene_cut"
    pub luma_mad_pct: f32,
    pub max_block_luma_delta_pct: f32,
    pub global_zncc: f32,
    pub grad_corr: f32,
    pub cut_score: f32,
    pub camera_dx: f32,
    pub camera_dy: f32,
    pub camera_shift_px: f32,
    pub camera_zoom_pct: f32,
    pub camera_inlier_ratio: f32,
    pub residual_motion: f32,
    pub peak_block_residual: f32,
    pub anchor_residual: f32,
    pub min_block_zncc: f32,
    pub is_flat_frame: bool,
    pub active_blocks_soft: u8,
    pub active_blocks_strong: u8,
    pub largest_cluster_blocks: u8,
    pub strong_cluster_blocks: u8,
    pub cluster_span_w: u8,
    pub cluster_span_h: u8,
    pub motion_pixel_pct: f32,
    pub subtitle_band_ratio: f32,
    pub hot_blocks: Vec<DetectHotBlockDto>,
}

impl From<FrameAnalysis> for DetectFrameEntry {
    fn from(a: FrameAnalysis) -> Self {
        Self {
            frame_index: a.frame_index,
            timestamp_sec: a.timestamp_sec,
            classification: a.classification.as_str().to_string(),
            luma_mad_pct: a.luma_mad_pct,
            max_block_luma_delta_pct: a.max_block_luma_delta_pct,
            global_zncc: a.global_zncc,
            grad_corr: a.grad_corr,
            cut_score: a.cut_score,
            camera_dx: a.camera_dx,
            camera_dy: a.camera_dy,
            camera_shift_px: a.camera_shift_px,
            camera_zoom_pct: a.camera_zoom_pct,
            camera_inlier_ratio: a.camera_inlier_ratio,
            residual_motion: a.residual_motion,
            peak_block_residual: a.peak_block_residual,
            anchor_residual: a.anchor_residual,
            min_block_zncc: a.min_block_zncc,
            is_flat_frame: a.is_flat_frame,
            active_blocks_soft: a.active_blocks_soft,
            active_blocks_strong: a.active_blocks_strong,
            largest_cluster_blocks: a.largest_cluster_blocks,
            strong_cluster_blocks: a.strong_cluster_blocks,
            cluster_span_w: a.cluster_span_w,
            cluster_span_h: a.cluster_span_h,
            motion_pixel_pct: a.motion_pixel_pct,
            subtitle_band_ratio: a.subtitle_band_ratio,
            hot_blocks: a
                .hot_blocks
                .into_iter()
                .map(|b| DetectHotBlockDto {
                    col: b.col,
                    row: b.row,
                    residual: b.residual,
                    luma_delta: b.luma_delta,
                })
                .collect(),
        }
    }
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectScanProgress {
    pub frames_scanned: u32,
    pub estimated_total: u32,
    pub percent: f64,
    pub scan_fps: f64,
    pub dead_count: u32,
    pub light_count: u32,
    pub camera_count: u32,
    pub cut_count: u32,
    pub message: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectScanResult {
    pub session_id: String,
    pub source_path: String,
    pub start_sec: f64,
    pub end_sec: f64,
    pub duration_sec: f64,
    pub source_fps: f64,
    pub width: u32,
    pub height: u32,
    pub codec_name: String,
    pub total_frames: u32,
    pub preview_base_url: String,
    pub preview_count: u32,
    pub elapsed_ms: u64,
    pub roi: Option<DetectRoi>,
    pub frames: Vec<DetectFrameEntry>,
}

fn default_detect_codec() -> String {
    "h264".to_string()
}

fn format_ffmpeg_fps(target_fps: f64) -> Option<String> {
    if !target_fps.is_finite() || target_fps <= 0.5 {
        return None;
    }
    if (target_fps - 23.976).abs() < 0.02 {
        Some("24000/1001".to_string())
    } else if (target_fps - 29.97).abs() < 0.02 {
        Some("30000/1001".to_string())
    } else if (target_fps - 59.94).abs() < 0.02 {
        Some("60000/1001".to_string())
    } else if (target_fps - target_fps.round()).abs() < 0.001 {
        Some(format!("{}", target_fps.round() as u32))
    } else {
        Some(format!("{target_fps:.3}"))
    }
}

fn append_video_codec_args(cmd: &mut std::process::Command, codec: &str, crf: u8) {
    if codec.eq_ignore_ascii_case("prores") {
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
    } else if codec.eq_ignore_ascii_case("hevc") {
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
}

#[derive(Deserialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectExportRequest {
    pub source_path: String,
    pub start_sec: Option<f64>,
    pub end_sec: Option<f64>,
    pub total_frames: u32,
    pub dead_frame_indices: Vec<u32>,
    pub repair_mode: String, // "interpolate" | "drop"
    pub output_dir: String,
    #[serde(default = "default_detect_codec")]
    pub codec: String, // "h264" | "hevc" | "prores"
    pub audio_mode: String, // "copy" | "encode_aac" | "mute"
    pub crf: u8,
    #[serde(default)]
    pub target_height: u32, // 0 = original
    #[serde(default)]
    pub target_fps: f64, // 0 = original
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectExportProgress {
    pub stage: String,
    pub percent: f64,
    pub message: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct DetectExportResult {
    pub output_path: String,
    pub size_bytes: u64,
    pub total_frames: u32,
    pub repaired_frames: u32,
    pub repair_mode: String,
    pub engine_used: String,
}

fn new_session_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let seq = DETECT_SESSION_SEQ.fetch_add(1, Ordering::AcqRel);
    format!("{:x}_{seq}", nanos & 0xffff_ffff_ffff)
}

/// Drains a child process's `stderr` on a background thread so Windows' 4 KB anonymous pipe
/// buffer can never fill and deadlock FFmpeg when containers emit repeated muxer warnings.
fn spawn_stderr_drain(
    stderr: Option<std::process::ChildStderr>,
) -> std::thread::JoinHandle<String> {
    std::thread::spawn(move || {
        let Some(mut pipe) = stderr else {
            return String::new();
        };
        let mut captured = Vec::with_capacity(4096);
        let mut chunk = [0u8; 4096];
        loop {
            match pipe.read(&mut chunk) {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    if captured.len() < 16 * 1024 {
                        let keep = n.min(16 * 1024 - captured.len());
                        captured.extend_from_slice(&chunk[..keep]);
                    }
                }
            }
        }
        String::from_utf8_lossy(&captured).trim().to_string()
    })
}

fn sanitize_color_args(color: &ColorMetadata) -> Vec<String> {
    let mut args = Vec::new();
    let cs = color.color_space.as_deref().unwrap_or("bt709");
    let cp = color.color_primaries.as_deref().unwrap_or("bt709");
    let ct = color.color_transfer.as_deref().unwrap_or("bt709");
    args.extend([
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
    ]);
    args
}

/// Runs a single-pass FFmpeg decode of the video (or Clip Cutter virtual cut range) that:
/// 1) Pipes 320x180 RGB24 straight into `DeadframeAnalyzer` (100% frame-accurate telemetry), AND
/// 2) Simultaneously writes 720p JPEG previews (`f_%06d.jpg`) from the exact same decode pass
///    so preview frame `k` is guaranteed 100% identical to analyzed frame `k`.
pub fn scan_detect_frames(
    req: DetectScanRequest,
    on_progress: impl Fn(DetectScanProgress),
) -> Result<DetectScanResult, String> {
    DETECT_CANCEL.store(false, Ordering::Release);
    let my_gen = DETECT_GEN.fetch_add(1, Ordering::AcqRel) + 1;

    DETECT_EXPORT_CANCEL.store(false, Ordering::Release);
    let src = PathBuf::from(&req.source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", req.source_path));
    }

    let ffprobe_bin = resolve_ffprobe_bin();
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let media = probe_media(&ffprobe_bin, &src)
        .map_err(|e| format!("Failed to inspect video: {e}"))?;

    let source_fps = media
        .avg_frame_rate
        .unwrap_or(media.r_frame_rate)
        .as_f64();
    let source_fps = if source_fps.is_finite() && source_fps > 0.5 && source_fps <= 1000.0 {
        source_fps
    } else {
        30.0
    };

    let full_dur = media.duration_sec.unwrap_or(0.0).max(0.0);
    let start_sec = req.start_sec.unwrap_or(0.0).max(0.0);
    let end_sec = match req.end_sec {
        Some(e) if e > start_sec + 0.02 => {
            if full_dur > 0.0 {
                e.min(full_dur)
            } else {
                e
            }
        }
        _ => full_dur,
    };
    let span_dur = (end_sec - start_sec).max(0.0);
    let exact_frames = req.exact_frames.filter(|&n| n > 0);
    let est_total = if let Some(n) = exact_frames {
        n
    } else if span_dur > 0.0 {
        ((span_dur * source_fps).round() as u32).max(1)
    } else {
        media.estimated_frames.unwrap_or(300).min(u32::MAX as u64) as u32
    };

    let max_preview = req
        .max_preview_frames
        .unwrap_or(DEFAULT_MAX_PREVIEW_FRAMES)
        .clamp(60, 4000);

    let session_id = new_session_id();
    let session_dir = proxy_cache_dir().join(format!("detect_{session_id}"));
    std::fs::create_dir_all(&session_dir)
        .map_err(|e| format!("Failed to create detect preview cache dir: {e}"))?;
    let preview_base_url = register_detect_preview_dir(&session_id, session_dir.clone())?;

    if let Ok(mut map) = sessions_map().lock() {
        map.insert(
            session_id.clone(),
            DetectSessionMeta {
                dir: session_dir.clone(),
                source_path: req.source_path.clone(),
                start_sec,
                source_fps,
            },
        );
    }

    on_progress(DetectScanProgress {
        frames_scanned: 0,
        estimated_total: est_total,
        percent: 0.0,
        scan_fps: 0.0,
        dead_count: 0,
        light_count: 0,
        camera_count: 0,
        cut_count: 0,
        message: "Starting frame-accurate analysis...".to_string(),
    });

    // Single-pass FFmpeg decode with split filter:
    //   [out_a] -> 480x270 rgb24 piped to stdout for Rust vision analysis
    //   [out_p] -> <=720p JPEG sequence f_%06d.jpg (capped at preview_cap frames for fast disk usage)
    // CRITICAL:
    //   1) `setpts=N/FRAME_RATE/TB` before `split=2` assigns strictly monotonic frame PTS so
    //      1ms-timebase Matroska (.mkv) 23.976fps files never emit "non monotonically increasing
    //      dts" errors on every 3rd frame (which previously filled Windows' 4 KB stderr pipe and
    //      deadlocked/truncated FFmpeg mid-clip!).
    //   2) Per-output options (`-fps_mode passthrough`, `-t`, `-frames:v`) MUST be passed to BOTH
    //      outputs so Output 2 never leaks past `-t` or duplicates frame 0 on non-zero edit lists.
    //   3) `format=yuvj420p` converts 10-bit H.264 cleanly for the MJPEG encoder.
    let mut cmd = silent_command(&ffmpeg_bin);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if start_sec > 0.0001 {
        cmd.args(["-ss", &format!("{start_sec:.6}")]);
    }
    cmd.arg("-i").arg(&src);

    let use_duration_cap = exact_frames.is_none() && span_dur > 0.02 && req.end_sec.is_some();
    let span_dur_str = format!("{span_dur:.6}");
    let preview_pattern = session_dir.join("f_%06d.jpg");
    let preview_cap = exact_frames.map_or(max_preview, |n| n.min(max_preview));
    let filter = format!(
        "[0:v:0]setpts=N/FRAME_RATE/TB,split=2[va][vp];[va]scale={ANALYSIS_W}:{ANALYSIS_H}:flags=bilinear,format=rgb24[out_a];[vp]scale=-2:'min(720,ih)':flags=fast_bilinear,format=yuvj420p[out_p]"
    );
    cmd.args(["-filter_complex", &filter, "-map", "[out_a]", "-fps_mode", "passthrough"]);
    if let Some(n) = exact_frames {
        cmd.args(["-frames:v", &n.to_string()]);
    } else if use_duration_cap {
        cmd.args(["-t", &span_dur_str]);
    }
    cmd.args([
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
        // Output 2: exact-frame JPEG previews (capped at preview_cap & same duration cap).
        "-map",
        "[out_p]",
        "-fps_mode",
        "passthrough",
        "-frames:v",
        &preview_cap.to_string(),
    ]);
    if use_duration_cap {
        cmd.args(["-t", &span_dur_str]);
    }
    cmd.args(["-q:v", "5", "-start_number", "0"])
        .arg(&preview_pattern)
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn FFmpeg for Detect Frame scan: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed to capture FFmpeg analysis stream".to_string())?;
    let stderr_handle = spawn_stderr_drain(child.stderr.take());
    let mut reader = BufReader::with_capacity(ANALYSIS_W * ANALYSIS_H * 3 * 4, stdout);

    let frame_bytes = ANALYSIS_W * ANALYSIS_H * 3;
    let mut buf = vec![0u8; frame_bytes];
    let thresholds = DeadframeThresholds::default();
    let mut analyzer = DeadframeAnalyzer::new(thresholds);
    let mut raw_analyses: Vec<FrameAnalysis> = Vec::with_capacity(est_total as usize);

    let t0 = Instant::now();
    let mut frame_idx: u32 = 0;
    let mut dead_count: u32 = 0;
    let mut light_count: u32 = 0;
    let mut camera_count: u32 = 0;
    let mut cut_count: u32 = 0;

    loop {
        if DETECT_CANCEL.load(Ordering::Acquire) || DETECT_GEN.load(Ordering::Acquire) != my_gen {
            let _ = child.kill();
            let _ = child.wait();
            let _ = std::fs::remove_dir_all(&session_dir);
            return Err("Scan cancelled.".to_string());
        }

        // Read one exact 480x270 RGB24 frame
        let mut read_total = 0usize;
        while read_total < frame_bytes {
            match reader.read(&mut buf[read_total..]) {
                Ok(0) => break,
                Ok(n) => read_total += n,
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("Error reading analysis frame {frame_idx}: {e}"));
                }
            }
        }
        if read_total < frame_bytes {
            break;
        }

        let ts = start_sec + f64::from(frame_idx) / source_fps;
        let analysis = analyzer.analyze_rgb8(frame_idx, ts, &buf, ANALYSIS_W, ANALYSIS_H);
        match analysis.classification {
            FrameMotionClass::Deadframe => dead_count += 1,
            FrameMotionClass::LightOnly => light_count += 1,
            FrameMotionClass::CameraOnly => camera_count += 1,
            FrameMotionClass::SceneCut => cut_count += 1,
            FrameMotionClass::Active => {}
        }
        raw_analyses.push(analysis);
        frame_idx += 1;

        if frame_idx % 12 == 0 || frame_idx == 1 {
            let elapsed = t0.elapsed().as_secs_f64().max(0.001);
            let pct = ((f64::from(frame_idx) / f64::from(est_total.max(1))) * 100.0).min(99.5);
            on_progress(DetectScanProgress {
                frames_scanned: frame_idx,
                estimated_total: est_total.max(frame_idx),
                percent: pct,
                scan_fps: f64::from(frame_idx) / elapsed,
                dead_count,
                light_count,
                camera_count,
                cut_count,
                message: format!("Analyzing frame {frame_idx} / ~{}", est_total.max(frame_idx)),
            });
        }
    }

    let wait_status = child.wait();
    let stderr_msg = stderr_handle.join().unwrap_or_default();
    let exit_ok = wait_status.as_ref().map(|s| s.success()).unwrap_or(false);

    if raw_analyses.is_empty() {
        let _ = std::fs::remove_dir_all(&session_dir);
        return Err(if stderr_msg.is_empty() {
            "No video frames could be decoded from this source.".to_string()
        } else {
            format!("FFmpeg decode failed: {stderr_msg}")
        });
    }

    if !exit_ok {
        if let Some(expected_n) = exact_frames {
            if (raw_analyses.len() as u32) < expected_n {
                let _ = std::fs::remove_dir_all(&session_dir);
                return Err(if stderr_msg.is_empty() {
                    format!(
                        "FFmpeg exited early after decoding {}/{expected_n} frames.",
                        raw_analyses.len()
                    )
                } else {
                    format!(
                        "FFmpeg exited early ({}/{expected_n} frames): {stderr_msg}",
                        raw_analyses.len()
                    )
                });
            }
        }
    }

    // Bidirectional temporal refinement (`prev <-> curr <-> next`) eliminates gentle-motion
    // false positives while preserving true zero-dip deadframes.
    refine_bidirectional(&mut raw_analyses, thresholds);

    dead_count = 0;
    light_count = 0;
    camera_count = 0;
    cut_count = 0;
    let results: Vec<DetectFrameEntry> = raw_analyses
        .into_iter()
        .map(|a| {
            match a.classification {
                FrameMotionClass::Deadframe => dead_count += 1,
                FrameMotionClass::LightOnly => light_count += 1,
                FrameMotionClass::CameraOnly => camera_count += 1,
                FrameMotionClass::SceneCut => cut_count += 1,
                FrameMotionClass::Active => {}
            }
            DetectFrameEntry::from(a)
        })
        .collect();

    let actual_total = results.len() as u32;
    let expected_previews = actual_total.min(max_preview);
    // Verify the highest expected preview JPEG actually exists on disk; if not, report only the
    // verified contiguous prefix so the UI automatically lazy-extracts any missing preview frame.
    let preview_count = if expected_previews > 0
        && session_dir
            .join(format!("f_{:06}.jpg", expected_previews - 1))
            .is_file()
    {
        expected_previews
    } else {
        let mut contiguous = 0u32;
        while contiguous < expected_previews
            && session_dir.join(format!("f_{contiguous:06}.jpg")).is_file()
        {
            contiguous += 1;
        }
        contiguous
    };
    let actual_dur = f64::from(actual_total) / source_fps;

    on_progress(DetectScanProgress {
        frames_scanned: actual_total,
        estimated_total: actual_total,
        percent: 100.0,
        scan_fps: f64::from(actual_total) / t0.elapsed().as_secs_f64().max(0.001),
        dead_count,
        light_count,
        camera_count,
        cut_count,
        message: format!("Scanned {actual_total} frames"),
    });

    Ok(DetectScanResult {
        session_id,
        source_path: req.source_path,
        start_sec,
        end_sec: start_sec + actual_dur,
        duration_sec: actual_dur,
        source_fps,
        width: media.width,
        height: media.height,
        codec_name: media.codec_name,
        total_frames: actual_total,
        preview_base_url,
        preview_count,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        roi: None,
        frames: results,
    })
}

/// Fast (~0.2s) opt-in Subject Focus (ROI) re-analysis for an already-scanned clip.
/// Reuses existing preview JPEGs on disk (zero preview re-extraction, zero `split=2`) and runs
/// single-output FFmpeg crop -> scale -> `DeadframeAnalyzer::with_roi_mode(true)` when `roi` is
/// set, or restores the exact original full-frame analysis when `roi` is `None`.
pub fn reanalyze_detect_roi(req: DetectRoiRequest) -> Result<DetectRoiResult, String> {
    let src = PathBuf::from(&req.source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", req.source_path));
    }
    if req.total_frames == 0 {
        return Err("Clip has zero frames to analyze.".to_string());
    }

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let start_sec = req.start_sec.unwrap_or(0.0).max(0.0);
    let source_fps = if req.source_fps.is_finite() && req.source_fps > 0.5 && req.source_fps <= 1000.0
    {
        req.source_fps
    } else {
        24.0
    };
    let clean_roi = req.roi.and_then(DetectRoi::sanitized);
    let src_w = req.width.max(32);
    let src_h = req.height.max(32);

    let vf = if let Some(r) = clean_roi {
        let mut cx = ((f64::from(r.x) * f64::from(src_w)).round() as u32).min(src_w - 2);
        let mut cy = ((f64::from(r.y) * f64::from(src_h)).round() as u32).min(src_h - 2);
        cx &= !1;
        cy &= !1;
        let max_cw = src_w.saturating_sub(cx).max(2);
        let max_ch = src_h.saturating_sub(cy).max(2);
        let cw = (((f64::from(r.width) * f64::from(src_w)).round() as u32) & !1)
            .clamp(32.min(max_cw), max_cw);
        let ch = (((f64::from(r.height) * f64::from(src_h)).round() as u32) & !1)
            .clamp(32.min(max_ch), max_ch);
        format!(
            "setpts=N/FRAME_RATE/TB,crop={cw}:{ch}:{cx}:{cy},scale={ANALYSIS_W}:{ANALYSIS_H}:flags=bilinear,format=rgb24"
        )
    } else {
        format!("setpts=N/FRAME_RATE/TB,scale={ANALYSIS_W}:{ANALYSIS_H}:flags=bilinear,format=rgb24")
    };

    let mut cmd = silent_command(&ffmpeg_bin);
    cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if start_sec > 0.0001 {
        cmd.args(["-ss", &format!("{start_sec:.6}")]);
    }
    cmd.arg("-i")
        .arg(&src)
        .args([
            "-vf",
            &vf,
            "-fps_mode",
            "passthrough",
            "-frames:v",
            &req.total_frames.to_string(),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd
        .spawn()
        .map_err(|e| format!("Failed to spawn FFmpeg for Subject Focus ROI: {e}"))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| "Failed to capture FFmpeg ROI analysis stream".to_string())?;
    let stderr_handle = spawn_stderr_drain(child.stderr.take());
    let mut reader = BufReader::with_capacity(ANALYSIS_W * ANALYSIS_H * 3 * 4, stdout);

    let frame_bytes = ANALYSIS_W * ANALYSIS_H * 3;
    let mut buf = vec![0u8; frame_bytes];
    let thresholds = DeadframeThresholds::default();
    let mut analyzer = DeadframeAnalyzer::new(thresholds).with_roi_mode(clean_roi.is_some());
    let mut raw_analyses: Vec<FrameAnalysis> = Vec::with_capacity(req.total_frames as usize);

    let t0 = Instant::now();
    let mut frame_idx: u32 = 0;
    while frame_idx < req.total_frames {
        let mut read_total = 0usize;
        while read_total < frame_bytes {
            match reader.read(&mut buf[read_total..]) {
                Ok(0) => break,
                Ok(n) => read_total += n,
                Err(e) => {
                    let _ = child.kill();
                    let _ = child.wait();
                    return Err(format!("Error reading ROI frame {frame_idx}: {e}"));
                }
            }
        }
        if read_total < frame_bytes {
            break;
        }
        let ts = start_sec + f64::from(frame_idx) / source_fps;
        raw_analyses.push(analyzer.analyze_rgb8(frame_idx, ts, &buf, ANALYSIS_W, ANALYSIS_H));
        frame_idx += 1;
    }

    let wait_status = child.wait();
    let stderr_msg = stderr_handle.join().unwrap_or_default();
    if raw_analyses.is_empty() {
        return Err(if stderr_msg.is_empty() {
            "No frames decoded during Subject Focus ROI analysis.".to_string()
        } else {
            format!("FFmpeg ROI decode failed: {stderr_msg}")
        });
    }
    if !wait_status.map(|s| s.success()).unwrap_or(false)
        && (raw_analyses.len() as u32) < req.total_frames
    {
        return Err(if stderr_msg.is_empty() {
            format!(
                "FFmpeg ROI decode stopped early ({}/{} frames).",
                raw_analyses.len(),
                req.total_frames
            )
        } else {
            format!("FFmpeg ROI decode failed: {stderr_msg}")
        });
    }

    refine_bidirectional(&mut raw_analyses, thresholds);
    let frames = raw_analyses.into_iter().map(DetectFrameEntry::from).collect();

    Ok(DetectRoiResult {
        frames,
        roi: clean_roi,
        elapsed_ms: t0.elapsed().as_millis() as u64,
    })
}

/// Ensures preview JPEG exists for frames beyond eager `preview_count` on long videos.
pub fn ensure_preview_frame(session_id: &str, frame_index: u32) -> Result<(), String> {
    let (dir, source_path, start_sec, source_fps) = {
        let map = sessions_map()
            .lock()
            .map_err(|_| "Detect session state lock error".to_string())?;
        let meta = map
            .get(session_id)
            .ok_or_else(|| "Detect session expired; please re-scan.".to_string())?;
        (
            meta.dir.clone(),
            meta.source_path.clone(),
            meta.start_sec,
            meta.source_fps,
        )
    };

    let target = dir.join(format!("f_{frame_index:06}.jpg"));
    if target.is_file() {
        return Ok(());
    }

    let ffmpeg_bin = resolve_ffmpeg_bin();
    let ts = start_sec + f64::from(frame_index) / source_fps.max(1.0);
    let tmp = dir.join(format!("f_{frame_index:06}.tmp.jpg"));

    let status = silent_command(&ffmpeg_bin)
        .args([
            "-hide_banner",
            "-loglevel",
            "error",
            "-nostdin",
            "-ss",
            &format!("{ts:.6}"),
            "-i",
            &source_path,
            "-frames:v",
            "1",
            "-vf",
            "scale=-2:'min(720,ih)':flags=fast_bilinear",
            "-q:v",
            "5",
            "-y",
        ])
        .arg(&tmp)
        .status()
        .map_err(|e| format!("Failed to extract preview frame {frame_index}: {e}"))?;

    if !status.success() || !tmp.is_file() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Could not extract frame {frame_index}"));
    }
    let _ = std::fs::rename(&tmp, &target);
    Ok(())
}

/// Exports the repaired video from the original source (or Clip Cutter virtual cut range):
/// - `repair_mode == "drop"`: removes every user-marked deadframe cleanly via FFmpeg filter_script
/// - `repair_mode == "interpolate"`: replaces every contiguous deadframe run `[a..=b]` smoothly
///   between clean surrounding anchor frames using Motiq's Vulkan RIFE FP16 (or linear blend fallback),
///   keeping 100% exact original duration & audio sync!
pub fn export_cleaned_video(
    workspace_root: &Path,
    req: DetectExportRequest,
    on_progress: impl Fn(DetectExportProgress),
) -> Result<DetectExportResult, String> {
    DETECT_EXPORT_CANCEL.store(false, Ordering::Release);
    let src = PathBuf::from(&req.source_path);
    if !src.is_file() {
        return Err(format!("Source video not found: {}", req.source_path));
    }
    if req.total_frames < 2 {
        return Err("Video has too few frames to export.".to_string());
    }

    let ffprobe_bin = resolve_ffprobe_bin();
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let media = probe_media(&ffprobe_bin, &src)
        .map_err(|e| format!("Failed to inspect source video: {e}"))?;
    let source_fps_rat = media.avg_frame_rate.unwrap_or(media.r_frame_rate);
    let source_fps = source_fps_rat.as_f64();
    let fps_str = format!("{}/{}", source_fps_rat.num(), source_fps_rat.den());

    let start_sec = req.start_sec.unwrap_or(0.0).max(0.0);
    let span_dur = req
        .end_sec
        .map(|e| (e - start_sec).max(0.0))
        .filter(|&d| d > 0.02);

    let dead_set: HashSet<u32> = req
        .dead_frame_indices
        .iter()
        .copied()
        .filter(|&idx| idx > 0 && idx < req.total_frames)
        .collect();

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
        .map_err(|e| format!("Failed to create output directory: {e}"))?;

    let suffix = if req.repair_mode == "drop" {
        "dedup"
    } else {
        "repaired"
    };
    let is_prores = req.codec.eq_ignore_ascii_case("prores");
    let ext = if is_prores { "mov" } else { "mp4" };
    let desired = out_parent.join(format!("{stem}_{suffix}.{ext}"));
    let final_out = resolve_unique_output_path(&desired, false);
    let crf = req.crf.clamp(10, 30);
    let fps_override = format_ffmpeg_fps(req.target_fps);

    let resize_active = req.target_height > 0 && req.target_height != media.height;
    let (out_w, out_h) = if resize_active {
        let h_even = (req.target_height & !1).max(2);
        let w_even = (((f64::from(media.width) * f64::from(h_even)
            / f64::from(media.height.max(1)))
            / 2.0)
            .round() as u32
            * 2)
            .max(2);
        (w_even, h_even)
    } else {
        (media.width, media.height)
    };

    if req.repair_mode == "drop" {
        on_progress(DetectExportProgress {
            stage: "drop".to_string(),
            percent: 15.0,
            message: format!("Removing {} dead frames...", dead_set.len()),
        });

        // Build compact contiguous keep-range expression: between(n,a,b)+between(n,c,d)+...
        let mut expr_parts: Vec<String> = Vec::new();
        let mut idx = 0u32;
        while idx < req.total_frames {
            if dead_set.contains(&idx) {
                idx += 1;
                continue;
            }
            let run_start = idx;
            while idx + 1 < req.total_frames && !dead_set.contains(&(idx + 1)) {
                idx += 1;
            }
            let run_end = idx;
            if run_start == run_end {
                expr_parts.push(format!("eq(n\\,{run_start})"));
            } else {
                expr_parts.push(format!("between(n\\,{run_start}\\,{run_end})"));
            }
            idx += 1;
        }
        if expr_parts.is_empty() {
            return Err("Cannot drop every frame in the clip.".to_string());
        }

        let keep_count = req.total_frames.saturating_sub(dead_set.len() as u32);
        let scale_suffix = if resize_active {
            format!(",scale={out_w}:{out_h}:flags=lanczos")
        } else {
            String::new()
        };
        let filter_body = format!(
            "select='{}',setpts=N/({fps_str})/TB{scale_suffix}",
            expr_parts.join("+")
        );
        let filter_path = proxy_cache_dir().join(format!("detect_drop_{}.txt", new_session_id()));
        if let Some(p) = filter_path.parent() {
            let _ = std::fs::create_dir_all(p);
        }
        std::fs::write(&filter_path, &filter_body)
            .map_err(|e| format!("Failed to write filter script: {e}"))?;

        let mut cmd = silent_command(&ffmpeg_bin);
        cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
        if start_sec > 0.0001 {
            cmd.args(["-ss", &format!("{start_sec:.6}")]);
        }
        if req.end_sec.is_some() {
            let in_guard = (f64::from(req.total_frames) / source_fps.max(1.0) + 0.35)
                .max(span_dur.unwrap_or(0.0) + 0.35);
            cmd.args(["-t", &format!("{in_guard:.6}")]);
        }
        cmd.arg("-i").arg(&src);
        cmd.arg("-filter_script:v").arg(&filter_path);
        cmd.arg("-an"); // Dropping frames changes total duration; mute audio to prevent desync
        append_video_codec_args(&mut cmd, &req.codec, crf);
        if let Some(ref r_out) = fps_override {
            let keep_dur = f64::from(keep_count) / source_fps.max(1.0);
            cmd.args(["-r", r_out, "-t", &format!("{keep_dur:.6}")]);
        } else {
            cmd.args(["-frames:v", &keep_count.to_string(), "-r", &fps_str]);
        }
        cmd.args(sanitize_color_args(&media.color));
        cmd.arg(&final_out);

        let out = cmd
            .output()
            .map_err(|e| format!("FFmpeg drop export failed: {e}"))?;
        let _ = std::fs::remove_file(&filter_path);
        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr);
            return Err(format!("FFmpeg drop export failed: {}", err.trim()));
        }

        let size_bytes = std::fs::metadata(&final_out).map(|m| m.len()).unwrap_or(0);
        on_progress(DetectExportProgress {
            stage: "done".to_string(),
            percent: 100.0,
            message: "Export complete".to_string(),
        });
        return Ok(DetectExportResult {
            output_path: final_out.to_string_lossy().to_string(),
            size_bytes,
            total_frames: keep_count,
            repaired_frames: dead_set.len() as u32,
            repair_mode: "drop".to_string(),
            engine_used: "FFmpeg select (dedup)".to_string(),
        });
    }

    // === Smooth Replacement Mode ("interpolate") ===
    // Replaces every contiguous run of marked deadframes [a..=b] between clean anchors (a-1) and (b+1)
    // using Motiq's Vulkan RIFE FP16 (or linear blend fallback), preserving exact duration & audio sync!
    // When output resolution is smaller than source (e.g. 4K/2K -> 1080p), downscale on the decoder
    // so Vulkan RIFE runs at target resolution (2x-4x faster with crisp Lanczos scaling).
    let w = out_w as usize;
    let h = out_h as usize;
    let frame_bytes = w * h * 3;
    if frame_bytes == 0 {
        return Err("Invalid source video dimensions.".to_string());
    }

    let desc = FrameDescriptor {
        width: out_w,
        height: out_h,
        format: PixelFormat::Rgb8,
    };

    // Try loading Motiq's bundled Vulkan RIFE FP16 model for ultra-clean deadframe replacement.
    // Use 0.35 flow scale on 4K (>=2160p) and 0.5 on 1080p for 2.5x-4x faster repair with smooth warping.
    let mut rife_engine: Option<RifeVulkanEngine> = None;
    let mut engine_label = "Linear Blend Fallback".to_string();
    let registry_path = workspace_root.join("models").join("models.toml");
    let flow_scale = if out_h >= 2160 {
        0.35
    } else if out_h >= 1080 {
        0.5
    } else {
        1.0
    };
    if let Ok(reg) = ModelRegistry::load_from_file(&registry_path) {
        let model_dir = workspace_root.join("models").join("cache");
        for m in &reg.vfi_models {
            if let Some(sub) = m.ncnn_dir.as_deref() {
                let ncnn_dir = model_dir.join(sub);
                if ncnn_dir.join("flownet.param").is_file() && ncnn_dir.join("flownet.bin").is_file()
                {
                    if let Ok(eng) = RifeVulkanEngine::load(
                        &ncnn_dir,
                        desc,
                        m.padding_multiple as usize,
                        flow_scale,
                        true,
                        false,
                        0,
                    ) {
                        engine_label = format!("{} ({})", eng.provider_name(), m.name);
                        rife_engine = Some(eng);
                        break;
                    }
                }
            }
        }
    }

    on_progress(DetectExportProgress {
        stage: "decode".to_string(),
        percent: 5.0,
        message: format!("Replacing {} dead frames with {engine_label}...", dead_set.len()),
    });

    // Spawn FFmpeg decoder (source rgb24, exact frame count, optional Lanczos target scaling)
    let mut dec_cmd = silent_command(&ffmpeg_bin);
    dec_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if start_sec > 0.0001 {
        dec_cmd.args(["-ss", &format!("{start_sec:.6}")]);
    }
    dec_cmd.arg("-i").arg(&src);
    dec_cmd.args(["-frames:v", &req.total_frames.to_string()]);
    if resize_active {
        dec_cmd.args([
            "-vf",
            &format!("setpts=N/FRAME_RATE/TB,scale={out_w}:{out_h}:flags=lanczos"),
        ]);
    } else {
        dec_cmd.args(["-vf", "setpts=N/FRAME_RATE/TB"]);
    }
    dec_cmd
        .args(["-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"])
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut dec_child = dec_cmd
        .spawn()
        .map_err(|e| format!("Failed to start FFmpeg decoder: {e}"))?;
    let dec_stderr_handle = spawn_stderr_drain(dec_child.stderr.take());
    let mut dec_reader = BufReader::with_capacity(
        frame_bytes.min(16 * 1024 * 1024),
        dec_child.stdout.take().unwrap(),
    );

    // Spawn FFmpeg encoder (video-only temp file matching container ext, then remux audio cleanly)
    let tmp_video = final_out.with_extension(format!("motiq_detect_tmp.{ext}"));
    let _ = std::fs::remove_file(&tmp_video);
    let mut enc_cmd = silent_command(&ffmpeg_bin);
    enc_cmd.args([
        "-hide_banner",
        "-loglevel",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{w}x{h}"),
        "-r",
        &fps_str,
        "-i",
        "pipe:0",
    ]);
    if let Some(ref r_out) = fps_override {
        enc_cmd.args(["-r", r_out]);
    }
    append_video_codec_args(&mut enc_cmd, &req.codec, crf);
    enc_cmd
        .args(sanitize_color_args(&media.color))
        .arg(&tmp_video)
        .stdin(Stdio::piped())
        .stderr(Stdio::piped());

    let mut enc_child = enc_cmd
        .spawn()
        .map_err(|e| format!("Failed to start FFmpeg encoder: {e}"))?;
    let enc_stderr_handle = spawn_stderr_drain(enc_child.stderr.take());
    let mut enc_stdin = enc_child.stdin.take().unwrap();

    let pool = FramePool::new(desc, frame_bytes * 4)
        .map_err(|e| format!("Failed to allocate frame pool: {e}"))?;
    let mut pf_a = pool.acquire(0, 0);
    let mut pf_b = pool.acquire(0, 0);
    let mut pf_out = pool.acquire(0, 0);

    let mut has_prev_clean = false;
    let mut pending_dead_run: Vec<u32> = Vec::new();
    let mut frame_idx: u32 = 0;
    let mut written_frames: u32 = 0;
    let mut actually_repaired: u32 = 0;

    let export_t0 = Instant::now();
    loop {
        if frame_idx >= req.total_frames {
            break;
        }
        if DETECT_EXPORT_CANCEL.load(Ordering::Acquire) {
            drop(enc_stdin);
            let _ = dec_child.kill();
            let _ = dec_child.wait();
            let _ = enc_child.kill();
            let _ = enc_child.wait();
            let _ = std::fs::remove_file(&tmp_video);
            return Err("Export cancelled.".to_string());
        }

        let curr_slice = pf_b.as_mut_slice();
        let mut got = 0usize;
        while got < frame_bytes {
            match dec_reader.read(&mut curr_slice[got..]) {
                Ok(0) => break,
                Ok(n) => got += n,
                Err(e) => {
                    let _ = dec_child.kill();
                    let _ = enc_child.kill();
                    let _ = std::fs::remove_file(&tmp_video);
                    return Err(format!("Decode read error at frame {frame_idx}: {e}"));
                }
            }
        }
        if got < frame_bytes {
            break;
        }
        pf_b.frame_index = u64::from(frame_idx);

        let is_dead = dead_set.contains(&frame_idx) && has_prev_clean;
        if is_dead {
            pending_dead_run.push(frame_idx);
        } else {
            // Flush any accumulated dead run [a..=b] by interpolating between pf_a and pf_b!
            // Estimate midpoint optical flow ONCE per contiguous dead run for maximum speed!
            if !pending_dead_run.is_empty() {
                let run_len = pending_dead_run.len();
                let midpoint_flow = if run_len >= 2 {
                    rife_engine.as_ref().and_then(|eng| {
                        if eng.uses_scaled_flow() {
                            eng.estimate_midpoint_flow(&pf_a, None, &pf_b, None).ok()
                        } else {
                            None
                        }
                    })
                } else {
                    None
                };

                for k in 0..run_len {
                    let t = (k as f32 + 1.0) / (run_len as f32 + 1.0);
                    let used_rife = if let Some(ref eng) = rife_engine {
                        if let Some(ref flow) = midpoint_flow {
                            eng.warp_from_midpoint_flow(&pf_a, &pf_b, flow, t, &mut pf_out);
                            true
                        } else {
                            eng.interpolate_with_scaled(&pf_a, None, &pf_b, None, t, &mut pf_out)
                                .is_ok()
                        }
                    } else {
                        false
                    };
                    if !used_rife {
                        let inv = 1.0 - t;
                        let sa = pf_a.as_slice();
                        let sb = pf_b.as_slice();
                        let out = pf_out.as_mut_slice();
                        for i in 0..frame_bytes {
                            out[i] = (f32::from(sa[i]) * inv + f32::from(sb[i]) * t + 0.5)
                                .clamp(0.0, 255.0) as u8;
                        }
                    }
                    enc_stdin
                        .write_all(pf_out.as_slice())
                        .map_err(|e| format!("Encoder write failed: {e}"))?;
                    written_frames += 1;
                    actually_repaired += 1;
                }
                pending_dead_run.clear();
            }

            // Write the untouched clean frame
            enc_stdin
                .write_all(pf_b.as_slice())
                .map_err(|e| format!("Encoder write failed: {e}"))?;
            written_frames += 1;

            pf_a.as_mut_slice().copy_from_slice(pf_b.as_slice());
            pf_a.frame_index = pf_b.frame_index;
            has_prev_clean = true;
        }

        frame_idx += 1;
        if frame_idx % 5 == 0 {
            let elapsed = export_t0.elapsed().as_secs_f64().max(0.001);
            let fps_now = f64::from(frame_idx) / elapsed;
            let rem = req.total_frames.saturating_sub(frame_idx);
            let eta_s = if fps_now > 0.1 { f64::from(rem) / fps_now } else { 0.0 };
            let pct = ((f64::from(frame_idx) / f64::from(req.total_frames.max(1))) * 88.0 + 5.0)
                .min(93.0);
            on_progress(DetectExportProgress {
                stage: "encode".to_string(),
                percent: pct,
                message: format!(
                    "Frame {frame_idx}/{} ({actually_repaired} repaired · {fps_now:.1} fps · ETA {eta_s:.0}s)",
                    req.total_frames
                ),
            });
        }
    }

    // If trailing dead frames existed at the very end with no next anchor, hold pf_a.
    if !pending_dead_run.is_empty() && has_prev_clean {
        for _ in 0..pending_dead_run.len() {
            enc_stdin
                .write_all(pf_a.as_slice())
                .map_err(|e| format!("Encoder write failed: {e}"))?;
            written_frames += 1;
        }
    }

    drop(enc_stdin);
    let _ = dec_child.wait();
    let _ = dec_stderr_handle.join();
    let enc_status = enc_child
        .wait()
        .map_err(|e| format!("Encoder wait failed: {e}"))?;
    let enc_stderr = enc_stderr_handle.join().unwrap_or_default();
    if !enc_status.success() {
        let _ = std::fs::remove_file(&tmp_video);
        return Err(format!("FFmpeg repair encode failed: {enc_stderr}"));
    }

    // Remux original audio (exact same time range) if requested & present
    let want_audio = media.audio_streams > 0 && req.audio_mode != "mute";
    if want_audio {
        on_progress(DetectExportProgress {
            stage: "remux".to_string(),
            percent: 95.0,
            message: "Muxing original audio track...".to_string(),
        });
        let audio_dur = span_dur.or_else(|| {
            if req.end_sec.is_some() {
                Some(f64::from(req.total_frames) / source_fps.max(1.0))
            } else {
                None
            }
        });
        let mut mux_cmd = silent_command(&ffmpeg_bin);
        mux_cmd.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
        mux_cmd.arg("-i").arg(&tmp_video);
        if start_sec > 0.0001 {
            mux_cmd.args(["-ss", &format!("{start_sec:.6}")]);
        }
        if let Some(d) = audio_dur {
            mux_cmd.args(["-t", &format!("{d:.6}")]);
        }
        mux_cmd.arg("-i").arg(&src);
        mux_cmd.args(["-map", "0:v:0", "-map", "1:a:0?", "-c:v", "copy"]);
        if req.audio_mode == "encode_aac" || is_prores {
            mux_cmd.args(["-c:a", "aac", "-b:a", "192k"]);
        } else {
            mux_cmd.args(["-c:a", "copy"]);
        }
        mux_cmd.arg("-shortest");
        if !is_prores {
            mux_cmd.args(["-movflags", "+faststart"]);
        }
        mux_cmd.arg(&final_out);

        let mux_ok = mux_cmd.status().map(|s| s.success()).unwrap_or(false);
        if mux_ok && final_out.is_file() {
            let _ = std::fs::remove_file(&tmp_video);
        } else {
            // Fallback to AAC if stream-copy audio incompatible with container (e.g. PCM/Opus)
            let mut mux_aac = silent_command(&ffmpeg_bin);
            mux_aac.args(["-hide_banner", "-loglevel", "error", "-nostdin", "-y"]);
            mux_aac.arg("-i").arg(&tmp_video);
            if start_sec > 0.0001 {
                mux_aac.args(["-ss", &format!("{start_sec:.6}")]);
            }
            if let Some(d) = audio_dur {
                mux_aac.args(["-t", &format!("{d:.6}")]);
            }
            mux_aac
                .arg("-i")
                .arg(&src)
                .args([
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0?",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "aac",
                    "-b:a",
                    "192k",
                    "-shortest",
                ]);
            if !is_prores {
                mux_aac.args(["-movflags", "+faststart"]);
            }
            mux_aac.arg(&final_out);
            if mux_aac.status().map(|s| s.success()).unwrap_or(false) && final_out.is_file() {
                let _ = std::fs::remove_file(&tmp_video);
            } else {
                std::fs::rename(&tmp_video, &final_out)
                    .map_err(|e| format!("Failed to finalize output video: {e}"))?;
            }
        }
    } else {
        std::fs::rename(&tmp_video, &final_out)
            .map_err(|e| format!("Failed to finalize output video: {e}"))?;
    }

    let size_bytes = std::fs::metadata(&final_out).map(|m| m.len()).unwrap_or(0);
    let _ = source_fps;
    on_progress(DetectExportProgress {
        stage: "done".to_string(),
        percent: 100.0,
        message: "Repaired video exported".to_string(),
    });

    Ok(DetectExportResult {
        output_path: final_out.to_string_lossy().to_string(),
        size_bytes,
        total_frames: written_frames,
        repaired_frames: actually_repaired,
        repair_mode: "interpolate".to_string(),
        engine_used: engine_label,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    static DETECT_TEST_MUTEX: Mutex<()> = Mutex::new(());

    #[test]
    fn scan_detect_frames_decodes_real_clip_and_writes_previews() {
        let _guard = DETECT_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let ffmpeg = resolve_ffmpeg_bin();
        let tmp_mp4 = std::env::temp_dir().join(format!("motiq_det_smoke_{}.mp4", new_session_id()));
        let status = silent_command(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=1.0:size=320x180:rate=30",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&tmp_mp4)
            .status();

        let Ok(st) = status else {
            return; // Skip if ffmpeg unavailable in CI
        };
        if !st.success() || !tmp_mp4.is_file() {
            return;
        }

        let res = scan_detect_frames(
            DetectScanRequest {
                source_path: tmp_mp4.to_string_lossy().to_string(),
                start_sec: Some(0.1),
                end_sec: Some(0.8),
                exact_frames: Some(20),
                max_preview_frames: Some(120),
            },
            |_| {},
        )
        .expect("scan_detect_frames must succeed without self-cancelling");

        assert_eq!(res.total_frames, 20, "exact_frames must yield exact count");
        assert_eq!(res.frames.len() as u32, 20);
        assert_eq!(res.preview_count, 20);

        // Verify preview JPEG 0 actually exists on disk
        let session_dir = proxy_cache_dir().join(format!("detect_{}", res.session_id));
        assert!(session_dir.join("f_000000.jpg").is_file());

        // Verify scaled export (320x180 -> 160x90) in BOTH interpolate and drop modes!
        let out_dir = std::env::temp_dir().join(format!("motiq_det_exp_{}", new_session_id()));
        let _ = std::fs::create_dir_all(&out_dir);
        let ffprobe = resolve_ffprobe_bin();

        let interp_res = export_cleaned_video(
            Path::new("."),
            DetectExportRequest {
                source_path: tmp_mp4.to_string_lossy().to_string(),
                start_sec: Some(0.1),
                end_sec: Some(0.8),
                total_frames: 20,
                dead_frame_indices: vec![5, 10],
                repair_mode: "interpolate".to_string(),
                output_dir: out_dir.to_string_lossy().to_string(),
                codec: "h264".to_string(),
                audio_mode: "mute".to_string(),
                crf: 18,
                target_height: 90,
                target_fps: 0.0,
            },
            |_| {},
        )
        .expect("scaled interpolate export must succeed");
        assert_eq!(interp_res.total_frames, 20);
        assert_eq!(interp_res.repaired_frames, 2);
        let m_interp = probe_media(&ffprobe, Path::new(&interp_res.output_path))
            .expect("probe repaired output");
        assert_eq!((m_interp.width, m_interp.height), (160, 90));

        let drop_res = export_cleaned_video(
            Path::new("."),
            DetectExportRequest {
                source_path: tmp_mp4.to_string_lossy().to_string(),
                start_sec: Some(0.1),
                end_sec: Some(0.8),
                total_frames: 20,
                dead_frame_indices: vec![5, 10],
                repair_mode: "drop".to_string(),
                output_dir: out_dir.to_string_lossy().to_string(),
                codec: "h264".to_string(),
                audio_mode: "mute".to_string(),
                crf: 18,
                target_height: 90,
                target_fps: 0.0,
            },
            |_| {},
        )
        .expect("scaled drop export must succeed");
        assert_eq!(drop_res.total_frames, 18);
        let m_drop = probe_media(&ffprobe, Path::new(&drop_res.output_path))
            .expect("probe dropped output");
        assert_eq!((m_drop.width, m_drop.height), (160, 90));

        let _ = std::fs::remove_dir_all(&out_dir);
        let _ = std::fs::remove_dir_all(&session_dir);
        let _ = std::fs::remove_file(&tmp_mp4);
    }

    #[test]
    fn scan_detect_frames_handles_1ms_timebase_mkv_without_dts_deadlock_or_truncation() {
        let _guard = DETECT_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let ffmpeg = resolve_ffmpeg_bin();
        let tmp_mkv = std::env::temp_dir().join(format!("motiq_det_mkv_{}.mkv", new_session_id()));
        // 24000/1001 fps inside 1ms-timebase Matroska (.mkv) triggers FFmpeg rawvideo/image2
        // "non monotonically increasing dts" collisions unless timestamps are normalized via setpts.
        let status = silent_command(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=duration=7.0:size=320x180:rate=24000/1001",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&tmp_mkv)
            .status();

        let Ok(st) = status else {
            return;
        };
        if !st.success() || !tmp_mkv.is_file() {
            return;
        }

        // Sweep across multiple sub-frame millisecond phases (just like Scene Split midpoint-PTS).
        for phase in 0..5u32 {
            let start = 1.0 + f64::from(phase) * 0.008;
            let res = scan_detect_frames(
                DetectScanRequest {
                    source_path: tmp_mkv.to_string_lossy().to_string(),
                    start_sec: Some(start),
                    end_sec: Some(start + 4.8),
                    exact_frames: Some(114),
                    max_preview_frames: Some(2400),
                },
                |_| {},
            )
            .expect("MKV 23.976fps scan with exact_frames must not deadlock or truncate");

            assert_eq!(res.total_frames, 114, "phase {phase} must decode all 114 frames");
            assert_eq!(res.preview_count, 114, "phase {phase} must write all 114 preview JPEGs");
            let session_dir = proxy_cache_dir().join(format!("detect_{}", res.session_id));
            assert!(
                session_dir.join("f_000113.jpg").is_file(),
                "last preview JPEG must exist on disk"
            );
            let _ = std::fs::remove_dir_all(&session_dir);
        }

        // Also verify duration-capped scan (exact_frames = None, like Clip Cutter handoff)
        // never leaks runaway JPEGs past end_sec onto disk!
        let dur_res = scan_detect_frames(
            DetectScanRequest {
                source_path: tmp_mkv.to_string_lossy().to_string(),
                start_sec: Some(1.0),
                end_sec: Some(2.0),
                exact_frames: None,
                max_preview_frames: Some(2400),
            },
            |_| {},
        )
        .expect("MKV duration-capped scan must succeed");
        let dur_dir = proxy_cache_dir().join(format!("detect_{}", dur_res.session_id));
        let jpg_on_disk = std::fs::read_dir(&dur_dir)
            .map(|rd| rd.flatten().count())
            .unwrap_or(0);
        assert!(
            jpg_on_disk <= (dur_res.total_frames as usize + 2),
            "duration-capped scan must not leak runaway preview JPEGs: total={}, jpgs={jpg_on_disk}",
            dur_res.total_frames
        );
        let _ = std::fs::remove_dir_all(&dur_dir);
        let _ = std::fs::remove_file(&tmp_mkv);
    }

    #[test]
    fn reanalyze_detect_roi_isolates_static_subject_from_moving_background() {
        let _guard = DETECT_TEST_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let ffmpeg = resolve_ffmpeg_bin();
        let tmp_mp4 = std::env::temp_dir().join(format!("motiq_det_roi_{}.mp4", new_session_id()));
        // Moving testsrc2 background with a crisp static gray box drawn in the center:
        // full-frame sees continuous background motion, while ROI focused strictly on the center
        // static box sees frozen deadframes!
        let status = silent_command(&ffmpeg)
            .args([
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=duration=0.6:size=320x180:rate=24",
                "-vf",
                "drawbox=x=100:y=40:w=120:h=100:color=0x506070:t=fill,drawbox=x=120:y=60:w=80:h=60:color=0xd0d8e0:t=fill",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&tmp_mp4)
            .status();

        let Ok(st) = status else {
            return;
        };
        if !st.success() || !tmp_mp4.is_file() {
            return;
        }

        let full = reanalyze_detect_roi(DetectRoiRequest {
            source_path: tmp_mp4.to_string_lossy().to_string(),
            start_sec: None,
            total_frames: 12,
            source_fps: 24.0,
            width: 320,
            height: 180,
            roi: None,
        })
        .expect("full-frame analyze must succeed");

        let focused = reanalyze_detect_roi(DetectRoiRequest {
            source_path: tmp_mp4.to_string_lossy().to_string(),
            start_sec: None,
            total_frames: 12,
            source_fps: 24.0,
            width: 320,
            height: 180,
            roi: Some(DetectRoi {
                x: 108.0 / 320.0,
                y: 48.0 / 180.0,
                width: 104.0 / 320.0,
                height: 84.0 / 180.0,
            }),
        })
        .expect("ROI analyze must succeed");

        assert_eq!(full.frames.len(), 12);
        assert_eq!(focused.frames.len(), 12);
        let full_active = full.frames.iter().skip(1).filter(|f| f.classification == "active").count();
        let roi_dead = focused.frames.iter().skip(1).filter(|f| f.classification == "deadframe").count();
        assert!(full_active >= 9, "full frame should see moving background ({full_active})");
        assert!(roi_dead >= 9, "ROI on static center box should see deadframes ({roi_dead})");

        let _ = std::fs::remove_file(&tmp_mp4);
    }

    #[test]
    #[ignore]
    fn verify_roi_on_real_scene97() {
        use motiq_vision::deadframe::{Anime2DThresholds, classify_sequence_anime_2d_with_roi};
        let s97 = Path::new(r"D:\Videos\Grisaia no Rakuen\[Kusonime] Grisaia no Rakuen - 04_scene97.mp4");
        if !s97.is_file() {
            return;
        }
        let to_analysis = |e: &DetectFrameEntry| -> FrameAnalysis {
            let cls = match e.classification.as_str() {
                "deadframe" => FrameMotionClass::Deadframe,
                "light_only" => FrameMotionClass::LightOnly,
                "camera_only" => FrameMotionClass::CameraOnly,
                "scene_cut" => FrameMotionClass::SceneCut,
                _ => FrameMotionClass::Active,
            };
            FrameAnalysis {
                frame_index: e.frame_index,
                timestamp_sec: e.timestamp_sec,
                classification: cls,
                luma_mad_pct: e.luma_mad_pct,
                max_block_luma_delta_pct: e.max_block_luma_delta_pct,
                global_zncc: e.global_zncc,
                grad_corr: e.grad_corr,
                cut_score: e.cut_score,
                camera_dx: e.camera_dx,
                camera_dy: e.camera_dy,
                camera_shift_px: e.camera_shift_px,
                camera_zoom_pct: e.camera_zoom_pct,
                camera_inlier_ratio: e.camera_inlier_ratio,
                residual_motion: e.residual_motion,
                peak_block_residual: e.peak_block_residual,
                anchor_residual: e.anchor_residual,
                min_block_zncc: e.min_block_zncc,
                is_flat_frame: e.is_flat_frame,
                active_blocks_soft: e.active_blocks_soft,
                active_blocks_strong: e.active_blocks_strong,
                largest_cluster_blocks: e.largest_cluster_blocks,
                strong_cluster_blocks: e.strong_cluster_blocks,
                cluster_span_w: e.cluster_span_w,
                cluster_span_h: e.cluster_span_h,
                motion_pixel_pct: e.motion_pixel_pct,
                subtitle_band_ratio: e.subtitle_band_ratio,
                hot_blocks: Vec::new(),
            }
        };

        for (label, roi) in [
            ("TIGHT_GIRL", DetectRoi { x: 0.35, y: 0.16, width: 0.30, height: 0.66 }),
            ("LOOSE_GIRL", DetectRoi { x: 0.28, y: 0.12, width: 0.44, height: 0.74 }),
        ] {
            let res = reanalyze_detect_roi(DetectRoiRequest {
                source_path: s97.to_string_lossy().to_string(),
                start_sec: None,
                total_frames: 99,
                source_fps: 23.976,
                width: 1280,
                height: 720,
                roi: Some(roi),
            })
            .expect("scene97 ROI analyze");
            let analyses: Vec<FrameAnalysis> = res.frames.iter().map(to_analysis).collect();
            let classes = classify_sequence_anime_2d_with_roi(
                &analyses,
                Anime2DThresholds::balanced(),
                true,
                true,
                true,
            );
            let active_indices: Vec<usize> = classes
                .iter()
                .enumerate()
                .filter(|(_, c)| **c == FrameMotionClass::Active)
                .map(|(i, _)| i)
                .collect();
            let dead_count = classes.len() - active_indices.len();
            eprintln!(
                "=== {label} ({}ms): active={} dead={} ===\nactive={:?}",
                res.elapsed_ms,
                active_indices.len(),
                dead_count,
                active_indices
            );
            for idx in [1, 2, 3, 19, 20, 21, 22, 74, 75, 76, 78, 81, 84, 87, 88] {
                let a = &analyses[idx];
                eprintln!(
                    "  f{:02}: {:?} | b1={:3} px={:5.2}% mad={:4.2}% gc={:.3} zn={:.3} res={:5.2}",
                    idx, classes[idx], a.active_blocks_soft, a.motion_pixel_pct, a.luma_mad_pct, a.grad_corr, a.global_zncc, a.residual_motion
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn verify_35_anime_detect_suite() {
        use motiq_vision::deadframe::{Anime2DThresholds, classify_sequence_anime_2d};

        let Ok(dump_path) = std::env::var("MOTIQ_DET_DUMP_JSON") else {
            return;
        };
        if !Path::new(&dump_path).is_file() {
            return;
        }
        let items: Vec<serde_json::Value> = serde_json::from_str(
            &std::fs::read_to_string(&dump_path).expect("read cached anime detect json"),
        )
        .expect("parse cached anime detect json");

        let to_analysis = |e: &DetectFrameEntry| -> FrameAnalysis {
            let cls = match e.classification.as_str() {
                "deadframe" => FrameMotionClass::Deadframe,
                "light_only" => FrameMotionClass::LightOnly,
                "camera_only" => FrameMotionClass::CameraOnly,
                "scene_cut" => FrameMotionClass::SceneCut,
                _ => FrameMotionClass::Active,
            };
            FrameAnalysis {
                frame_index: e.frame_index,
                timestamp_sec: e.timestamp_sec,
                classification: cls,
                luma_mad_pct: e.luma_mad_pct,
                max_block_luma_delta_pct: e.max_block_luma_delta_pct,
                global_zncc: e.global_zncc,
                grad_corr: e.grad_corr,
                cut_score: e.cut_score,
                camera_dx: e.camera_dx,
                camera_dy: e.camera_dy,
                camera_shift_px: e.camera_shift_px,
                camera_zoom_pct: e.camera_zoom_pct,
                camera_inlier_ratio: e.camera_inlier_ratio,
                residual_motion: e.residual_motion,
                peak_block_residual: e.peak_block_residual,
                anchor_residual: e.anchor_residual,
                min_block_zncc: e.min_block_zncc,
                is_flat_frame: e.is_flat_frame,
                active_blocks_soft: e.active_blocks_soft,
                active_blocks_strong: e.active_blocks_strong,
                largest_cluster_blocks: e.largest_cluster_blocks,
                strong_cluster_blocks: e.strong_cluster_blocks,
                cluster_span_w: e.cluster_span_w,
                cluster_span_h: e.cluster_span_h,
                motion_pixel_pct: e.motion_pixel_pct,
                subtitle_band_ratio: e.subtitle_band_ratio,
                hot_blocks: Vec::new(),
            }
        };

        for item in &items {
            let name = item["clip"].as_str().unwrap_or("clip");
            let dtos: Vec<DetectFrameEntry> =
                serde_json::from_value(item["frames"].clone()).expect("parse frames");
            let analyses: Vec<FrameAnalysis> = dtos.iter().map(to_analysis).collect();
            let c2d = classify_sequence_anime_2d(&analyses, Anime2DThresholds::balanced(), true, true);

            let act = c2d
                .iter()
                .filter(|&&c| matches!(c, FrameMotionClass::Active | FrameMotionClass::SceneCut))
                .count();
            let dead = c2d.iter().filter(|&&c| c == FrameMotionClass::Deadframe).count();
            let cam = c2d.iter().filter(|&&c| c == FrameMotionClass::CameraOnly).count();
            let lit = c2d.iter().filter(|&&c| c == FrameMotionClass::LightOnly).count();
            eprintln!("  [{name:58}] n={:3} -> act={:2} dead={:3} cam={:2} lit={:2}", analyses.len(), act, dead, cam, lit);

            if name.contains("01_scene110") {
                assert_eq!(act, 6, "Grisaia scene110 must keep only 6 real poses and filter 42 lip-flaps");
                assert_eq!(lit, 0, "Lip-flaps must never pollute LightOnly");
            } else if name.contains("01_scene21") {
                assert_eq!(act, 22, "Grisaia scene21 must filter all lip-flaps");
                assert_eq!(lit, 0, "Grisaia scene21 lip-flaps must be Deadframe, not LightOnly");
            } else if name.contains("01_scene25") {
                assert_eq!(act, 10, "Grisaia scene25 must keep all 10 real head/arm frames (incl f022)");
            } else if name.contains("01_scene34") {
                assert_eq!(act, 9, "Grisaia scene34 close-up face must keep all 9 active frames");
            } else if name.contains("01_scene35") {
                assert_eq!(act, 1, "Grisaia scene35 24fps letterboxed tilt over static body must yield 1 active");
                assert!(cam >= 50, "Grisaia scene35 must identify >=50 CameraOnly tilt frames, got {cam}");
            } else if name.contains("01_scene63") {
                assert_eq!(act, 10, "Grisaia scene63 must eliminate all 35 codec-grain held frames");
            } else if name.contains("19_scene273") {
                assert_eq!(act, 17, "Nanatsu scene273 must preserve walking + idle cape/hair sway");
                assert_eq!(cam, 0, "Static moon shot must have 0 false CameraOnly jitter");
            } else if name.contains("19_scene295") {
                assert_eq!(act, 12, "Nanatsu scene295 must keep 12 sword-lift poses and drop blinks/grain");
            } else if name.contains("19_scene330") {
                assert_eq!(act, 16, "Nanatsu scene330 must keep exact 16 on-3s body poses and drop bg clouds");
            } else if name.contains("07_scene40") {
                assert_eq!(act, 14, "NGNL scene40 must keep all 14 even tail-motion frames");
                assert_eq!(cam, 13, "NGNL scene40 must flag all 13 odd pan-only frames as CameraOnly");
            } else if name.contains("07_scene82") {
                assert_eq!(act, 19, "NGNL scene82 must keep 19 head/body turns and drop all lip-flaps");
                assert_eq!(lit, 0, "NGNL scene82 lip-flaps must not pollute LightOnly");
            } else if name.contains("07_scene27") {
                assert_eq!(act, 42, "NGNL scene27 pure on-1s sakuga action must keep all 42/42 frames");
            } else if name.contains("07_scene143") {
                assert_eq!(
                    act, 28,
                    "NGNL scene143 on-3s/2s Jibril over 24fps halo must keep exact 28 poses and catch all 50 halo-only frames"
                );
            } else if name.contains("19_scene113") {
                assert_eq!(
                    act, 16,
                    "Nanatsu scene113 on-3s/2s Meliodas over drifting clouds must keep 16 poses and filter cloud valleys"
                );
            } else if name.contains("19_scene05") {
                assert_eq!(act, 21, "Nanatsu scene05 must filter zooming-ground camera valleys");
                assert!(cam >= 23, "Nanatsu scene05 must identify >=23 CameraOnly frames, got {cam}");
            }
        }

        // Also run a live scan on NGNL 07_scene143.mp4 (start_time=0.041s, 78 frames) to prove
        // preview JPEG f_000036.jpg is 100% frame-aligned with analyzed frame #36 (zero +1 CFR shift!).
        let live_clip = Path::new(r"D:\Download\StudioDownload\Sampel\[Kusonime] No Game No Life BD - 07_scene143.mp4");
        if live_clip.is_file() {
            let scan = scan_detect_frames(
                DetectScanRequest {
                    source_path: live_clip.to_string_lossy().to_string(),
                    start_sec: None,
                    end_sec: None,
                    exact_frames: None,
                    max_preview_frames: Some(100),
                },
                |_| {},
            )
            .expect("live scan of NGNL scene143 must succeed");
            assert_eq!(scan.total_frames, 78);
            // Verify preview JPEG count is exact (78 files: f_000000.jpg .. f_000077.jpg, NO extra f_000078.jpg!)
            let session_dir = proxy_cache_dir().join(format!("detect_{}", scan.session_id));
            let jpg_count = std::fs::read_dir(&session_dir)
                .expect("read detect session dir")
                .filter_map(|e| e.ok())
                .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("jpg"))
                .count();
            assert_eq!(
                jpg_count, 78,
                "Preview JPEG output must emit exact 78 passthrough frames (zero +1 CFR duplicate!)"
            );
            assert!(
                scan.frames[35].residual_motion < 10.0 && scan.frames[36].residual_motion > 80.0,
                "Frame #36 must be the exact Jibril pose jump (f35={:.2}, f36={:.2})",
                scan.frames[35].residual_motion,
                scan.frames[36].residual_motion
            );
            let _ = std::fs::remove_dir_all(&session_dir);
        }
        eprintln!("=== 35-CLIP ANIME 2D DETECT FRAME VERIFICATION PASSED ===");
    }
}
