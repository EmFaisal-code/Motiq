pub mod checkpoint;

pub use checkpoint::{
    CHECKPOINT_MAX_AGE_HOURS, CHECKPOINT_MAX_AGE_SECS, CheckpointEvent, ChunkManifest,
    ClearCacheResult, CompletedChunkEntry, ResumeCacheInfo, clear_all_checkpoints,
    default_checkpoint_cache_dir, inspect_resume_cache, prune_expired_checkpoints,
    remove_job_checkpoint,
};

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use checkpoint::{
    CHECKPOINT_SCHEMA_VERSION, chunk_file_name, chunk_part_name, compute_checkpoint_key,
    concat_chunk_files, dir_size_bytes, load_verified_manifest, now_epoch_secs,
    save_manifest_atomic,
};

use crossbeam_channel::bounded;
use motiq_core::{
    DedupMode, FrameDescriptor, FramePool, JobConfig, PixelFormat, PooledFrame, RationalFps,
    SceneCutAction, TelemetrySnapshot,
};
use motiq_gpu::{GpuWarper, primary_gpu_vendor, probe_gpu_adapters};
use motiq_infer::{
    ExecutionProviderKind, MidpointFlow, RifeOnnxEngine, RifeVulkanEngine, SrOnnxEngine, VfiEngine,
    probe_vulkan_ncnn,
};
use motiq_media::{
    EncodeOptions, FfmpegPipeDecoder, FfmpegPipeEncoder, MediaInfo, VideoDecoder, VideoEncoder,
    probe_ffmpeg, probe_media, remux_with_source_tracks, resolve_effective_color,
};
use motiq_vision::{
    SceneDetector, apply_roi_mask, blend_frames, compute_frame_diff, is_duplicate_frame,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FrameCommand {
    EmitOriginal {
        input_index: u64,
        pts_us: i64,
    },
    Interpolate {
        f0_index: u64,
        f1_index: u64,
        timestep: f32,
        pts_us: i64,
    },
    ChunkBoundary {
        chunk_index: u64,
    },
}

#[derive(Debug, thiserror::Error)]
pub enum PipelineError {
    #[error("core error: {0}")]
    Core(#[from] motiq_core::CoreError),
    #[error("media error: {0}")]
    Media(#[from] motiq_media::MediaError),
    #[error("inference error: {0}")]
    Infer(#[from] motiq_infer::InferError),
    #[error("input video has zero readable frames")]
    EmptyVideo,
    #[error("render cancelled by user")]
    Cancelled,
    #[error("worker thread panicked: {0}")]
    ThreadPanic(String),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}

#[derive(Debug, Clone)]
pub struct PipelineRunOptions {
    pub ffmpeg_bin: String,
    pub ffprobe_bin: String,
    pub model_path: PathBuf,
    pub ncnn_model_dir: Option<PathBuf>,
    pub padding_multiple: usize,
    pub provider: ExecutionProviderKind,
    pub hw_decode: Option<String>,
    pub sr_model_path: Option<PathBuf>,
    pub sr_scale: u32,
    pub sr_tile_size: u32,
    pub sr_tile_overlap: u32,
    pub cancel_flag: Option<Arc<AtomicBool>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PipelineLogLevel {
    Info,
    Warn,
    Error,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineLogEntry {
    pub elapsed_ms: u64,
    pub level: PipelineLogLevel,
    pub stage: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PipelineSummary {
    pub input_path: String,
    pub output_path: String,
    pub width: u32,
    pub height: u32,
    pub source_fps: RationalFps,
    pub output_fps: RationalFps,
    pub provider_used: String,
    pub encoder_used: String,
    pub input_frames: u64,
    pub output_frames: u64,
    pub passthrough_frames: u64,
    pub interpolated_frames: u64,
    pub scene_cuts_detected: u64,
    pub duplicates_skipped: u64,
    pub elapsed_sec: f64,
    pub avg_output_fps: f64,
    pub avg_infer_ms: f64,
}

fn resolve_encoder(
    config_encoder: &str,
    ffmpeg_bin: &str,
    ffprobe_bin: &str,
    is_hdr: bool,
    _high_bit_depth: bool,
) -> (Option<String>, String) {
    static CACHED_VENDOR: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let vendor = CACHED_VENDOR.get_or_init(|| {
        let adapters = probe_gpu_adapters();
        primary_gpu_vendor(&adapters)
    });
    let caps = probe_ffmpeg(ffmpeg_bin, ffprobe_bin, vendor.as_deref()).ok();

    let hw_decode = caps.as_ref().and_then(|c| c.recommended.hw_decode.clone());

    if config_encoder != "auto" && !config_encoder.is_empty() {
        return (hw_decode, config_encoder.to_string());
    }

    // Use libx265 (10-bit hvc1) automatically only for true HDR sources (PQ/HLG/BT.2020).
    // For all SDR content (including 10-bit SDR ProRes/BT.709 editing clips), default to
    // libx264 High (yuv420p) for universal NLE/player compatibility and far lower CPU load.
    let encoder = if let Some(c) = caps {
        if is_hdr {
            if c.sw_encoders.iter().any(|e| e == "libx265") {
                "libx265".to_string()
            } else {
                c.recommended.archival_10bit_encode
            }
        } else if c.sw_encoders.iter().any(|e| e == "libx264") {
            "libx264".to_string()
        } else {
            c.recommended.fast_h264_encode
        }
    } else if is_hdr {
        "libx265".to_string()
    } else {
        "libx264".to_string()
    };

    (hw_decode, encoder)
}

/// Resolves a guaranteed non-overwriting output path.
/// If `requested` already exists on disk (or is a non-empty folder for image sequences),
/// appends `_2`, `_3`, ... before the extension (or at the end for directories).
pub fn resolve_unique_output_path(requested: &Path, is_image_sequence: bool) -> PathBuf {
    if !output_path_exists(requested, is_image_sequence) {
        return requested.to_path_buf();
    }

    let parent = requested.parent().unwrap_or_else(|| Path::new(""));
    let (stem, ext) = if is_image_sequence {
        let name = requested
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("motiq_frames");
        (name.to_string(), None)
    } else {
        let s = requested
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("motiq_out");
        let e = requested
            .extension()
            .and_then(|e| e.to_str())
            .filter(|e| !e.is_empty())
            .map(|e| e.to_string());
        (s.to_string(), e)
    };

    for idx in 2..=100_000u32 {
        let candidate_name = match &ext {
            Some(e) => format!("{stem}_{idx}.{e}"),
            None => format!("{stem}_{idx}"),
        };
        let candidate = if parent.as_os_str().is_empty() {
            PathBuf::from(candidate_name)
        } else {
            parent.join(candidate_name)
        };
        if !output_path_exists(&candidate, is_image_sequence) {
            return candidate;
        }
    }

    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let fallback_name = match &ext {
        Some(e) => format!("{stem}_{ts}.{e}"),
        None => format!("{stem}_{ts}"),
    };
    if parent.as_os_str().is_empty() {
        PathBuf::from(fallback_name)
    } else {
        parent.join(fallback_name)
    }
}

fn output_path_exists(path: &Path, is_image_sequence: bool) -> bool {
    if !path.exists() {
        return false;
    }
    if is_image_sequence && path.is_dir() {
        return std::fs::read_dir(path)
            .map(|mut entries| entries.next().is_some())
            .unwrap_or(true);
    }
    true
}

fn temp_video_path(final_output: &Path) -> PathBuf {
    let ext = final_output
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("mkv");
    let stem = final_output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("motiq_out");
    let parent = final_output.parent().unwrap_or_else(|| Path::new(""));
    let base_name = format!("{stem}.motiq_tmp_video.{ext}");
    let base_path = if parent.as_os_str().is_empty() {
        PathBuf::from(base_name)
    } else {
        parent.join(base_name)
    };
    resolve_unique_output_path(&base_path, false)
}

/// Estimates total output frames when stopping cleanly on the final source frame
/// (no repeated tail deadframes).
fn estimate_output_frames(input_frames: u64, step: f64) -> u64 {
    if input_frames <= 1 || !step.is_finite() || step <= 0.0 {
        return input_frames;
    }
    if step < 1.0 {
        (((input_frames - 1) as f64) / step - 1e-6).ceil().max(0.0) as u64 + 1
    } else {
        ((input_frames as f64) / step).round().max(1.0) as u64
    }
}

/// Decides whether to emit the single final source anchor frame at EOF.
/// Prevents duplicating the last frame `target_fps / source_fps` times (which creates a
/// long trailing freeze in NLE/slow-mo workflows) and avoids double-emitting it when the
/// last pair already passthrough-emitted `curr`.
fn should_emit_final_anchor(
    out_k: u64,
    anchor_idx: u64,
    step: f64,
    last_emitted_src_idx: Option<u64>,
) -> bool {
    if out_k == 0 {
        return true;
    }
    if last_emitted_src_idx == Some(anchor_idx) {
        return false;
    }
    if step < 1.0 {
        true
    } else {
        (out_k as f64) * step <= (anchor_idx as f64) + 1e-6
    }
}

/// Resolves automatic optical flow scale when `config_flow_scale <= 0.0` (Auto),
/// balancing smooth optical flow precision with GPU throughput.
pub fn resolve_flow_scale(config_flow_scale: f32, width: u32, height: u32) -> f32 {
    if config_flow_scale > 0.0 {
        return config_flow_scale.clamp(0.25, 1.0);
    }
    // Keep at least 0.5x optical flow for 1080p/2K/4K so thin lines, hair, and particles
    // stay smooth instead of turning wavy under 4x flow upscaling.
    if width >= 1600 || height >= 900 {
        0.5
    } else {
        1.0
    }
}

fn detect_ncnn_dir(opts: &PipelineRunOptions) -> Option<PathBuf> {
    if let Some(dir) = &opts.ncnn_model_dir {
        if dir.join("flownet.param").is_file() && dir.join("flownet.bin").is_file() {
            return Some(dir.clone());
        }
    }
    if opts.model_path.is_dir()
        && opts.model_path.join("flownet.param").is_file()
        && opts.model_path.join("flownet.bin").is_file()
    {
        return Some(opts.model_path.clone());
    }
    if opts
        .model_path
        .file_name()
        .and_then(|s| s.to_str())
        .map(|f| f.eq_ignore_ascii_case("flownet.bin") || f.eq_ignore_ascii_case("flownet.param"))
        .unwrap_or(false)
    {
        if let Some(parent) = opts.model_path.parent() {
            if parent.join("flownet.param").is_file() && parent.join("flownet.bin").is_file() {
                return Some(parent.to_path_buf());
            }
        }
    }
    None
}

enum PairFrameTask {
    Ready {
        seq: u64,
        frame: Arc<PooledFrame>,
    },
    Interpolate {
        seq: u64,
        alpha: f32,
        pts_us: i64,
    },
    FinishChunk {
        chunk_idx: u64,
        start_input: u64,
        end_input: u64,
        start_out_k: u64,
        out_frames: u64,
    },
}

enum EncoderItem {
    Frame {
        seq: u64,
        frame: Arc<PooledFrame>,
    },
    FinishChunk {
        chunk_idx: u64,
        start_input: u64,
        end_input: u64,
        start_out_k: u64,
        out_frames: u64,
    },
}

struct ChunkRuntimeState {
    job_dir: PathBuf,
    chunk_ext: String,
    manifest: ChunkManifest,
    total_chunks_est: Option<u64>,
    current_part_path: Option<PathBuf>,
}

fn resolved_checkpoint_cache_dir() -> PathBuf {
    if let Some(custom) = std::env::var_os("MOTIQ_CHUNK_CACHE_DIR") {
        if !custom.is_empty() {
            return PathBuf::from(custom);
        }
    }
    default_checkpoint_cache_dir()
}

struct PairBatch {
    anchor: Arc<PooledFrame>,
    anchor_scaled: Option<Arc<Vec<u8>>>,
    curr: Arc<PooledFrame>,
    curr_scaled: Option<Arc<Vec<u8>>>,
    items: Vec<PairFrameTask>,
}

struct PreparedPairBatch {
    anchor: Arc<PooledFrame>,
    curr: Arc<PooledFrame>,
    flow: Option<Arc<MidpointFlow>>,
    items: Vec<PairFrameTask>,
}

/// Runs Motiq's bounded streaming VFI pipeline:
/// Decode (SIMD Rgb8 for SDR / Rgb16 for HDR) -> Vision (Scene Cuts + Anime 2s/3s Dedup + Static Skip)
/// -> Multi-Queue Vulkan FP16 RIFE (with Full-Res Parallel Backward Warping) or ONNX Runtime
/// -> Ordered Encode (HW AMF/NVENC/QSV + ITU-T H.273 VUI Remux).
pub fn run_vfi_pipeline<F>(
    config: &JobConfig,
    opts: &PipelineRunOptions,
    on_telemetry: F,
) -> Result<PipelineSummary, PipelineError>
where
    F: FnMut(&TelemetrySnapshot),
{
    run_vfi_pipeline_with_log(config, opts, on_telemetry, |_| {})
}

/// Runs Motiq's bounded streaming VFI pipeline with structured diagnostic log emission.
pub fn run_vfi_pipeline_with_log<F, L>(
    config: &JobConfig,
    opts: &PipelineRunOptions,
    on_telemetry: F,
    on_log: L,
) -> Result<PipelineSummary, PipelineError>
where
    F: FnMut(&TelemetrySnapshot),
    L: FnMut(&PipelineLogEntry),
{
    run_vfi_pipeline_with_hooks(config, opts, on_telemetry, on_log, |_| {})
}

/// Runs Motiq's bounded streaming VFI pipeline with structured logs and checkpoint notifications.
pub fn run_vfi_pipeline_with_hooks<F, L, C>(
    config: &JobConfig,
    opts: &PipelineRunOptions,
    mut on_telemetry: F,
    mut on_log: L,
    mut on_checkpoint: C,
) -> Result<PipelineSummary, PipelineError>
where
    F: FnMut(&TelemetrySnapshot),
    L: FnMut(&PipelineLogEntry),
    C: FnMut(&CheckpointEvent) + Send + 'static,
{
    let start_all = Instant::now();
    let mut emit_log = |level: PipelineLogLevel, stage: &str, message: String| {
        let entry = PipelineLogEntry {
            elapsed_ms: start_all.elapsed().as_millis() as u64,
            level,
            stage: stage.to_string(),
            message,
        };
        on_log(&entry);
    };

    let is_cancelled = || {
        opts.cancel_flag
            .as_ref()
            .map(|f| f.load(Ordering::Relaxed))
            .unwrap_or(false)
    };
    if is_cancelled() {
        emit_log(
            PipelineLogLevel::Warn,
            "cancel",
            "Render cancelled before pipeline initialization.".to_string(),
        );
        return Err(PipelineError::Cancelled);
    }

    emit_log(
        PipelineLogLevel::Info,
        "init",
        format!(
            "Probing input media: {}",
            config.input_path.display()
        ),
    );
    let media: MediaInfo = match probe_media(&opts.ffprobe_bin, &config.input_path) {
        Ok(m) => m,
        Err(e) => {
            emit_log(
                PipelineLogLevel::Error,
                "init",
                format!("ffprobe failed: {e}"),
            );
            return Err(e.into());
        }
    };
    let effective_color =
        resolve_effective_color(&media.color, config.color_override, config.force_10bit);

    emit_log(
        PipelineLogLevel::Info,
        "init",
        format!(
            "Source: {}x{} {} {}-bit | fps={} (vfr={}) | frames={} | audio={} sub={} | color={:?}/{:?}/{:?} hdr={}",
            media.width,
            media.height,
            media.codec_name,
            media.color.bit_depth,
            media.r_frame_rate,
            media.is_vfr,
            media
                .estimated_frames
                .map(|n| n.to_string())
                .unwrap_or_else(|| "unknown".to_string()),
            media.audio_streams,
            media.subtitle_streams,
            effective_color.color_primaries,
            effective_color.color_transfer,
            effective_color.color_space,
            effective_color.is_hdr()
        ),
    );

    // Use fast SIMD-accelerated 8-bit RGB24 intermediate frames for all SDR videos
    // (even 10-bit SDR ProRes/HEVC sources, which still encode as 10-bit p010le/yuv420p10le!),
    // reserving 16-bit RGB48 strictly for true HDR (PQ / HLG).
    let high_bit = config.preserve_hdr && effective_color.is_hdr();
    let pixel_format = match (high_bit, config.keep_alpha) {
        (true, true) => PixelFormat::Rgba16,
        (true, false) => PixelFormat::Rgb16,
        (false, true) => PixelFormat::Rgba8,
        (false, false) => PixelFormat::Rgb8,
    };

    let (detected_hw_decode, encoder_used) = resolve_encoder(
        &config.encoder,
        &opts.ffmpeg_bin,
        &opts.ffprobe_bin,
        effective_color.is_hdr(),
        effective_color.requires_high_bit_depth() || config.force_10bit,
    );
    let hw_decode = opts.hw_decode.clone().or(detected_hw_decode);

    emit_log(
        PipelineLogLevel::Info,
        "init",
        format!(
            "Target: {} fps (safe_fps={}, slowmo={:.2}x) | format={:?} | encoder={} (requested={}) | hw_decode={}",
            config.target_fps.ffmpeg_string(),
            config.safe_fps,
            config.slow_motion_factor,
            pixel_format,
            encoder_used,
            config.encoder,
            hw_decode.as_deref().unwrap_or("software")
        ),
    );

    let decoder = match FfmpegPipeDecoder::open(
        &opts.ffmpeg_bin,
        &config.input_path,
        &media,
        hw_decode.as_deref(),
        pixel_format,
        config.geometry.crop_x,
        config.geometry.crop_y,
    ) {
        Ok(d) => d,
        Err(e) => {
            emit_log(
                PipelineLogLevel::Error,
                "decode",
                format!("Failed to open decoder: {e}"),
            );
            return Err(e.into());
        }
    };
    let descriptor: FrameDescriptor = decoder.descriptor();

    let min_frames_budget = descriptor.byte_len().saturating_mul(24);
    let budget_bytes = (config.ram_pool_budget_mb.max(256) * 1024 * 1024).max(min_frames_budget);
    let pool = FramePool::new(descriptor, budget_bytes)?;

    let effective_flow_scale =
        resolve_flow_scale(config.flow_scale, descriptor.width, descriptor.height);

    emit_log(
        PipelineLogLevel::Info,
        "decode",
        format!(
            "Decoder opened: {}x{} {:?} | ram_pool={} MB | flow_scale={:.2}x (cfg={:.2}) | dedup={:?} | scene_detect={:?}",
            descriptor.width,
            descriptor.height,
            descriptor.format,
            budget_bytes / (1024 * 1024),
            effective_flow_scale,
            config.flow_scale,
            config.dedup,
            config.scene_detect
        ),
    );
    if config.roi_mask.enabled && !config.roi_mask.regions.is_empty() {
        emit_log(
            PipelineLogLevel::Info,
            "init",
            format!(
                "ROI HUD mask active: {} region(s), feather={}px",
                config.roi_mask.regions.len(),
                config.roi_mask.feather_px
            ),
        );
    }

    let ncnn_dir = detect_ncnn_dir(opts);
    let want_vulkan = matches!(
        opts.provider,
        ExecutionProviderKind::Auto | ExecutionProviderKind::Vulkan
    );
    let vk_engine_opt: Option<Arc<RifeVulkanEngine>> = if want_vulkan {
        if let Some(dir) = ncnn_dir.as_ref() {
            if probe_vulkan_ncnn().available {
                emit_log(
                    PipelineLogLevel::Info,
                    "model",
                    format!(
                        "Loading Vulkan ncnn model: {} (fp16={}, tta={}, threads={})",
                        dir.display(),
                        config.fp16,
                        config.tta_ensemble,
                        config.inference_threads
                    ),
                );
                match RifeVulkanEngine::load(
                    dir,
                    descriptor,
                    opts.padding_multiple,
                    effective_flow_scale,
                    config.fp16,
                    config.tta_ensemble,
                    config.inference_threads,
                ) {
                    Ok(eng) => Some(Arc::new(eng)),
                    Err(e) if opts.provider == ExecutionProviderKind::Vulkan => {
                        emit_log(
                            PipelineLogLevel::Error,
                            "model",
                            format!("Vulkan ncnn load failed: {e}"),
                        );
                        return Err(e.into());
                    }
                    Err(e) => {
                        emit_log(
                            PipelineLogLevel::Warn,
                            "model",
                            format!("Vulkan ncnn unavailable ({e}); falling back to ONNX Runtime."),
                        );
                        None
                    }
                }
            } else if opts.provider == ExecutionProviderKind::Vulkan {
                let msg = "Vulkan (ncnn) unavailable on this system".to_string();
                emit_log(PipelineLogLevel::Error, "model", msg.clone());
                return Err(motiq_infer::InferError::UnsupportedProvider(msg).into());
            } else {
                emit_log(
                    PipelineLogLevel::Warn,
                    "model",
                    "Vulkan (ncnn) probe unavailable; falling back to ONNX Runtime.".to_string(),
                );
                None
            }
        } else if opts.provider == ExecutionProviderKind::Vulkan {
            let msg = "Selected model does not have Vulkan (ncnn) weights".to_string();
            emit_log(PipelineLogLevel::Error, "model", msg.clone());
            return Err(motiq_infer::InferError::UnsupportedProvider(msg).into());
        } else {
            None
        }
    } else {
        None
    };

    let mut onnx_engine_opt: Option<RifeOnnxEngine> = if vk_engine_opt.is_none() {
        emit_log(
            PipelineLogLevel::Info,
            "model",
            format!(
                "Loading ONNX Runtime VFI model: {} (provider={:?}, tta={}, threads={})",
                opts.model_path.display(),
                opts.provider,
                config.tta_ensemble,
                config.inference_threads
            ),
        );
        match RifeOnnxEngine::load(
            &opts.model_path,
            descriptor,
            opts.provider,
            opts.padding_multiple,
            config.tta_ensemble,
            config.inference_threads,
        ) {
            Ok(eng) => Some(eng),
            Err(e) => {
                emit_log(
                    PipelineLogLevel::Error,
                    "model",
                    format!("ONNX VFI load failed: {e}"),
                );
                return Err(e.into());
            }
        }
    } else {
        None
    };

    let mut sr_engine_opt: Option<SrOnnxEngine> = if let Some(sr_path) = &opts.sr_model_path {
        emit_log(
            PipelineLogLevel::Info,
            "model",
            format!(
                "Loading SR model: {} ({}x, tile={}, overlap={})",
                sr_path.display(),
                opts.sr_scale.max(1),
                opts.sr_tile_size.max(64),
                opts.sr_tile_overlap
            ),
        );
        match SrOnnxEngine::load(
            sr_path,
            opts.provider,
            opts.sr_scale.max(1),
            opts.sr_tile_size.max(64),
            opts.sr_tile_overlap,
            config.inference_threads,
        ) {
            Ok(eng) => {
                let (nx, ny) =
                    eng.estimate_tile_count(descriptor.width as usize, descriptor.height as usize);
                let out_desc = eng.output_descriptor(descriptor);
                if eng.is_cpu_fallback() {
                    emit_log(
                        PipelineLogLevel::Warn,
                        "sr",
                        format!(
                            "SR running on CPU fallback (capped to {} threads, below-normal priority) to prevent desktop lag | grid={}x{} tiles | tip: Real-ESRGAN AnimeVideo v3 4x uses DirectML GPU.",
                            eng.cpu_thread_cap(),
                            nx,
                            ny
                        ),
                    );
                } else {
                    emit_log(
                        PipelineLogLevel::Info,
                        "sr",
                        format!(
                            "SR backend: {} (cpu_cap={} threads) | grid={}x{} tiles | out={}x{}",
                            eng.provider_name(),
                            eng.cpu_thread_cap(),
                            nx,
                            ny,
                            out_desc.width,
                            out_desc.height
                        ),
                    );
                }
                if (u64::from(out_desc.width) * u64::from(out_desc.height)) > 4096 * 2160 {
                    emit_log(
                        PipelineLogLevel::Warn,
                        "sr",
                        format!(
                            "SR output resolution is very large ({}x{}). Processing will use heavy RAM/bandwidth; consider lowering source resolution or using a 2x model.",
                            out_desc.width, out_desc.height
                        ),
                    );
                }
                Some(eng)
            }
            Err(e) => {
                emit_log(
                    PipelineLogLevel::Error,
                    "model",
                    format!("SR model load failed: {e}"),
                );
                return Err(e.into());
            }
        }
    } else {
        None
    };

    let encode_descriptor = if let Some(sr) = &sr_engine_opt {
        sr.output_descriptor(descriptor)
    } else {
        descriptor
    };

    let provider_used = if let Some(vk) = &vk_engine_opt {
        vk.provider_name().to_string()
    } else if let Some(ort_eng) = &onnx_engine_opt {
        ort_eng.provider_name().to_string()
    } else {
        "Unknown".to_string()
    };
    let use_vk_overlap = vk_engine_opt
        .as_ref()
        .map(|vk| config.gpu_cpu_overlap && vk.uses_scaled_flow())
        .unwrap_or(false);
    emit_log(
        PipelineLogLevel::Info,
        "model",
        format!(
            "Active inference backend: {provider_used}{}{}{}",
            if vk_engine_opt
                .as_ref()
                .map(|vk| vk.uses_scaled_flow())
                .unwrap_or(false)
            {
                " [midpoint flow cache + advected linear-t]"
            } else {
                ""
            },
            if vk_engine_opt.is_some() {
                if use_vk_overlap {
                    " [pace=fast overlap: 1-pair GPU prefetch]"
                } else {
                    " [pace=relaxed: sequential GPU -> CPU]"
                }
            } else {
                ""
            },
            if sr_engine_opt.is_some() {
                format!(" + SR {}x ({}x{})", opts.sr_scale.max(1), encode_descriptor.width, encode_descriptor.height)
            } else {
                String::new()
            }
        ),
    );

    let final_output_path =
        resolve_unique_output_path(&config.output_path, config.output_image_sequence);

    let encode_target = if config.output_image_sequence {
        final_output_path.clone()
    } else {
        temp_video_path(&final_output_path)
    };

    let encode_opts = EncodeOptions {
        encoder: encoder_used.clone(),
        rate_control: config.rate_control,
        crf: config.crf,
        target_bitrate_mbps: config.target_bitrate_mbps,
        speed_preset: config.encode_preset,
        force_10bit: config.force_10bit,
        geometry: config.geometry,
        output_image_sequence: config.output_image_sequence,
        image_format: config.image_format.clone(),
    };

    // Determine whether chunk checkpointing / resume is active for this run.
    let chunk_size = config.chunk.frames_per_chunk.max(30);
    let use_chunks = config.chunk.enabled
        && !config.output_image_sequence
        && config.chunk.frames_per_chunk > 0
        && media.estimated_frames.unwrap_or(0) > chunk_size;

    let chunk_cache_root = resolved_checkpoint_cache_dir();
    if config.chunk.enabled {
        let pruned = prune_expired_checkpoints(&chunk_cache_root, CHECKPOINT_MAX_AGE_SECS);
        if pruned.removed_jobs > 0 {
            emit_log(
                PipelineLogLevel::Info,
                "checkpoint",
                format!(
                    "Pruned {} expired checkpoint(s) older than {}h ({:.1} MB freed).",
                    pruned.removed_jobs,
                    CHECKPOINT_MAX_AGE_HOURS,
                    pruned.freed_bytes as f64 / (1024.0 * 1024.0)
                ),
            );
        }
    }

    let chunk_ext = final_output_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase())
        .filter(|s| matches!(s.as_str(), "mp4" | "mkv" | "mov"))
        .unwrap_or_else(|| "mp4".to_string());

    let mut resume_chunk_idx = 0u64;
    let mut resume_boundary_frame = 0u64;
    let mut resume_start_out_k = 0u64;
    let shared_chunk_state: Option<Arc<std::sync::Mutex<ChunkRuntimeState>>> = if use_chunks {
        let job_key = compute_checkpoint_key(
            config,
            &media,
            &encoder_used,
            effective_flow_scale,
            &chunk_ext,
        );
        let job_dir = chunk_cache_root.join(&job_key);
        let _ = std::fs::create_dir_all(&job_dir);
        let total_chunks_est = media
            .estimated_frames
            .map(|n| n.saturating_sub(1).div_ceil(chunk_size).max(1));

        let manifest = if let Some(existing) = load_verified_manifest(
            &job_dir,
            &job_key,
            &chunk_ext,
            config.chunk.frames_per_chunk,
            CHECKPOINT_MAX_AGE_SECS,
        ) {
            let last = existing.completed_chunks.last().unwrap();
            resume_chunk_idx = last.chunk_index + 1;
            resume_boundary_frame = last.end_input_frame;
            resume_start_out_k = last.start_out_k + last.out_frames;
            emit_log(
                PipelineLogLevel::Info,
                "checkpoint",
                format!(
                    "Resuming job {job_key}: {} chunk(s) verified on disk ({} source frames / {} output frames skipped).",
                    existing.completed_chunks.len(),
                    resume_boundary_frame,
                    resume_start_out_k
                ),
            );
            existing
        } else {
            let now = now_epoch_secs();
            emit_log(
                PipelineLogLevel::Info,
                "checkpoint",
                format!(
                    "Chunk checkpoint enabled: key={job_key} | chunk={} source frames | auto-clean after {}h (2 days) or on completion.",
                    chunk_size, CHECKPOINT_MAX_AGE_HOURS
                ),
            );
            ChunkManifest {
                schema_version: CHECKPOINT_SCHEMA_VERSION,
                job_key: job_key.clone(),
                input_path: config.input_path.to_string_lossy().to_string(),
                output_path: final_output_path.to_string_lossy().to_string(),
                chunk_ext: chunk_ext.clone(),
                frames_per_chunk: config.chunk.frames_per_chunk,
                total_input_frames_est: media.estimated_frames,
                target_fps_num: config.target_fps.num(),
                target_fps_den: config.target_fps.den(),
                encoder_used: encoder_used.clone(),
                completed_chunks: Vec::new(),
                created_epoch_secs: now,
                updated_epoch_secs: now,
            }
        };
        let cached_bytes = dir_size_bytes(&job_dir);
        if resume_chunk_idx > 0 {
            on_checkpoint(&CheckpointEvent {
                job_key: manifest.job_key.clone(),
                completed_chunks: resume_chunk_idx,
                total_chunks_est,
                cached_bytes,
                cleared: false,
            });
        }
        Some(Arc::new(std::sync::Mutex::new(ChunkRuntimeState {
            job_dir,
            chunk_ext: chunk_ext.clone(),
            manifest,
            total_chunks_est,
            current_part_path: None,
        })))
    } else {
        None
    };

    let on_checkpoint_shared = Arc::new(std::sync::Mutex::new(on_checkpoint));

    let initial_encoder_path = if let Some(cs) = &shared_chunk_state {
        let mut st = cs.lock().unwrap();
        let part_path = st
            .job_dir
            .join(chunk_part_name(resume_chunk_idx, &st.chunk_ext));
        st.current_part_path = Some(part_path.clone());
        part_path
    } else {
        encode_target.clone()
    };

    let initial_encoder = match FfmpegPipeEncoder::open(
        &opts.ffmpeg_bin,
        &initial_encoder_path,
        encode_descriptor,
        config.target_fps,
        &effective_color,
        &encode_opts,
    ) {
        Ok(enc) => enc,
        Err(e) => {
            emit_log(
                PipelineLogLevel::Error,
                "encode",
                format!("Failed to open encoder: {e}"),
            );
            return Err(e.into());
        }
    };
    emit_log(
        PipelineLogLevel::Info,
        "encode",
        if config.output_image_sequence {
            format!(
                "Image sequence encoder opened: {} ({})",
                encode_target.display(),
                config.image_format
            )
        } else {
            format!(
                "Encoder opened: {} | codec={} rc={:?} crf={} bitrate={:.1}Mbps preset={:?} 10bit={} -> temp={}",
                final_output_path.display(),
                encoder_used,
                config.rate_control,
                config.crf,
                config.target_bitrate_mbps,
                config.encode_preset,
                config.force_10bit,
                initial_encoder_path.display()
            )
        },
    );

    let (decode_tx, decode_rx) = bounded::<Arc<PooledFrame>>(8);
    let (ordered_tx, ordered_rx) = bounded::<EncoderItem>(8);

    let rpt_us = Arc::new(AtomicU64::new(0));
    let wpt_us = Arc::new(AtomicU64::new(0));
    let completed_out = Arc::new(AtomicU64::new(resume_start_out_k));
    let interp_count_atomic = Arc::new(AtomicU64::new(0));
    let total_infer_us_atomic = Arc::new(AtomicU64::new(0));

    let decode_pool = pool.clone();
    let decode_rpt = Arc::clone(&rpt_us);
    let decode_cancel = opts.cancel_flag.clone();
    let decode_skip_before = resume_boundary_frame;
    let decode_handle = thread::Builder::new()
        .name("motiq-decode".to_string())
        .spawn(move || -> Result<u64, PipelineError> {
            let mut dec = decoder;
            let mut count = 0u64;
            if decode_skip_before > 0 {
                let mut throwaway = decode_pool.acquire(0, 0);
                while count < decode_skip_before {
                    if decode_cancel
                        .as_ref()
                        .map(|f| f.load(Ordering::Relaxed))
                        .unwrap_or(false)
                    {
                        break;
                    }
                    let has_frame = dec.read_next_frame(&mut throwaway)?;
                    if !has_frame {
                        break;
                    }
                    count += 1;
                }
            }
            loop {
                if decode_cancel
                    .as_ref()
                    .map(|f| f.load(Ordering::Relaxed))
                    .unwrap_or(false)
                {
                    break;
                }
                let t0 = Instant::now();
                let mut frame = decode_pool.acquire(count, 0);
                let has_frame = dec.read_next_frame(&mut frame)?;
                let elapsed = t0.elapsed().as_micros() as u64;
                decode_rpt.store(elapsed, Ordering::Relaxed);
                if !has_frame {
                    break;
                }
                count += 1;
                if decode_tx.send(Arc::new(frame)).is_err() {
                    break;
                }
            }
            let cancelled = decode_cancel
                .as_ref()
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false);
            drop(decode_tx);
            if !cancelled {
                dec.close()?;
            }
            Ok(count)
        })?;

    let encode_wpt = Arc::clone(&wpt_us);
    let encode_completed = Arc::clone(&completed_out);
    let encode_cancel = opts.cancel_flag.clone();
    let enc_ffmpeg_bin = opts.ffmpeg_bin.clone();
    let enc_color = effective_color.clone();
    let enc_fps = config.target_fps;
    let enc_opts = encode_opts.clone();
    let enc_chunk_state = shared_chunk_state.clone();
    let enc_ckpt_cb = Arc::clone(&on_checkpoint_shared);
    let encode_handle = thread::Builder::new()
        .name("motiq-encode".to_string())
        .spawn(move || -> Result<u64, PipelineError> {
            let mut enc: Option<Box<dyn VideoEncoder>> = Some(Box::new(initial_encoder));
            let sr_out_pool = if sr_engine_opt.is_some() {
                Some(FramePool::new(
                    encode_descriptor,
                    encode_descriptor.byte_len().saturating_mul(2),
                )?)
            } else {
                None
            };
            let mut sr_out_frame = sr_out_pool.as_ref().map(|p| p.acquire(0, 0));
            let mut last_sr_src: Option<Arc<PooledFrame>> = None;
            let mut pending = BTreeMap::<u64, Arc<PooledFrame>>::new();
            let mut next_seq = resume_start_out_k;
            let mut written_total = resume_start_out_k;

            let flush_ready = |pending: &mut BTreeMap<u64, Arc<PooledFrame>>,
                                   next_seq: &mut u64,
                                   written_total: &mut u64,
                                   enc: &mut Option<Box<dyn VideoEncoder>>,
                                   last_sr_src: &mut Option<Arc<PooledFrame>>,
                                   sr_engine_opt: &mut Option<SrOnnxEngine>,
                                   sr_out_frame: &mut Option<PooledFrame>|
             -> Result<(), PipelineError> {
                while let Some(ready) = pending.remove(next_seq) {
                    if enc.is_none() {
                        if let Some(cs) = &enc_chunk_state {
                            let mut st = cs.lock().unwrap();
                            let next_idx = st.manifest.completed_chunks.len() as u64;
                            let part_path = st
                                .job_dir
                                .join(chunk_part_name(next_idx, &st.chunk_ext));
                            st.current_part_path = Some(part_path.clone());
                            let next_enc = FfmpegPipeEncoder::open(
                                &enc_ffmpeg_bin,
                                &part_path,
                                encode_descriptor,
                                enc_fps,
                                &enc_color,
                                &enc_opts,
                            )?;
                            *enc = Some(Box::new(next_enc));
                        }
                    }
                    let t0 = Instant::now();
                    if let (Some(sr), Some(sr_buf)) = (sr_engine_opt.as_mut(), sr_out_frame.as_mut())
                    {
                        let same_as_prev = last_sr_src
                            .as_ref()
                            .is_some_and(|prev| Arc::ptr_eq(prev, &ready));
                        if !same_as_prev {
                            sr.upscale_frame(&ready, sr_buf)?;
                            *last_sr_src = Some(Arc::clone(&ready));
                        }
                        if let Some(e) = enc.as_mut() {
                            e.write_frame(sr_buf)?;
                        }
                    } else if let Some(e) = enc.as_mut() {
                        e.write_frame(&ready)?;
                    }
                    let elapsed = t0.elapsed().as_micros() as u64;
                    encode_wpt.store(elapsed, Ordering::Relaxed);
                    *written_total += 1;
                    *next_seq += 1;
                    encode_completed.store(*written_total, Ordering::Relaxed);
                }
                Ok(())
            };

            for item in ordered_rx {
                if encode_cancel
                    .as_ref()
                    .map(|f| f.load(Ordering::Relaxed))
                    .unwrap_or(false)
                {
                    return Err(PipelineError::Cancelled);
                }
                match item {
                    EncoderItem::Frame { seq, frame } => {
                        pending.insert(seq, frame);
                        flush_ready(
                            &mut pending,
                            &mut next_seq,
                            &mut written_total,
                            &mut enc,
                            &mut last_sr_src,
                            &mut sr_engine_opt,
                            &mut sr_out_frame,
                        )?;
                    }
                    EncoderItem::FinishChunk {
                        chunk_idx,
                        start_input,
                        end_input,
                        start_out_k,
                        out_frames,
                    } => {
                        flush_ready(
                            &mut pending,
                            &mut next_seq,
                            &mut written_total,
                            &mut enc,
                            &mut last_sr_src,
                            &mut sr_engine_opt,
                            &mut sr_out_frame,
                        )?;
                        if let Some(active_enc) = enc.take() {
                            active_enc.finish()?;
                            if let Some(cs) = &enc_chunk_state {
                                let mut st = cs.lock().unwrap();
                                let part_path = st
                                    .current_part_path
                                    .take()
                                    .unwrap_or_else(|| {
                                        st.job_dir
                                            .join(chunk_part_name(chunk_idx, &st.chunk_ext))
                                    });
                                let final_name = chunk_file_name(chunk_idx, &st.chunk_ext);
                                let final_chunk_path = st.job_dir.join(&final_name);
                                std::fs::rename(&part_path, &final_chunk_path).or_else(|_| {
                                    let res =
                                        std::fs::copy(&part_path, &final_chunk_path).map(|_| ());
                                    let _ = std::fs::remove_file(&part_path);
                                    res
                                })?;
                                let size_bytes = std::fs::metadata(&final_chunk_path)
                                    .map(|m| m.len())
                                    .unwrap_or(0);
                                st.manifest.completed_chunks.push(CompletedChunkEntry {
                                    chunk_index: chunk_idx,
                                    start_input_frame: start_input,
                                    end_input_frame: end_input,
                                    start_out_k,
                                    out_frames,
                                    file_name: final_name,
                                    size_bytes,
                                });
                                st.manifest.updated_epoch_secs = now_epoch_secs();
                                save_manifest_atomic(&st.job_dir, &st.manifest)?;
                                let cached_bytes = dir_size_bytes(&st.job_dir);
                                let event = CheckpointEvent {
                                    job_key: st.manifest.job_key.clone(),
                                    completed_chunks: st.manifest.completed_chunks.len() as u64,
                                    total_chunks_est: st.total_chunks_est,
                                    cached_bytes,
                                    cleared: false,
                                };
                                drop(st);
                                if let Ok(mut cb) = enc_ckpt_cb.lock() {
                                    cb(&event);
                                }
                            }
                        }
                    }
                }
            }

            if encode_cancel
                .as_ref()
                .map(|f| f.load(Ordering::Relaxed))
                .unwrap_or(false)
            {
                return Err(PipelineError::Cancelled);
            }

            if let Some(active_enc) = enc.take() {
                active_enc.finish()?;
            }
            Ok(written_total)
        })?;

    let slow_mo = f64::from(config.slow_motion_factor.clamp(0.05, 8.0));
    let eff_src_fps = media.r_frame_rate.as_f64() * slow_mo;
    let dst_fps = config.target_fps.as_f64();
    let step = eff_src_fps / dst_fps;
    let out_frame_us = 1_000_000.0 / dst_fps;
    let total_frames_est = media
        .estimated_frames
        .map(|n| estimate_output_frames(n, step));

    let first_frame = match decode_rx.recv() {
        Ok(f) => f,
        Err(_) => {
            drop(ordered_tx);
            let _ = decode_handle.join();
            let _ = encode_handle.join();
            if is_cancelled() {
                if !config.output_image_sequence {
                    let _ = std::fs::remove_file(&encode_target);
                }
                return Err(PipelineError::Cancelled);
            }
            return Err(PipelineError::EmptyVideo);
        }
    };

    let mut scene_detector = SceneDetector::new(config.scene_detect);
    let mut anchor_scaled = vk_engine_opt.as_ref().and_then(|vk| {
        if vk.uses_scaled_flow() {
            Some(Arc::new(vk.prepare_scaled_rgb8(&first_frame)))
        } else {
            None
        }
    });
    let mut anchor = first_frame;
    let mut anchor_idx: u64 = resume_boundary_frame;
    let mut last_idx: u64 = resume_boundary_frame;
    let mut held_dups: u8 = 0;
    let mut last_emitted_src_idx: Option<u64> = None;

    let mut out_k: u64 = resume_start_out_k;
    let mut current_chunk_idx: u64 = resume_chunk_idx;
    let mut current_chunk_start_input: u64 = resume_boundary_frame;
    let mut current_chunk_start_out_k: u64 = resume_start_out_k;
    let mut next_chunk_boundary: u64 = (current_chunk_idx + 1).saturating_mul(chunk_size);
    let mut passthrough_frames: u64 = 0;
    let mut scene_cuts_detected: u64 = 0;
    let mut duplicates_skipped: u64 = 0;
    let mut last_emit = Instant::now();
    let mut last_log_progress = Instant::now();
    let mut logged_cuts: u64 = 0;
    let mut pipeline_err: Option<PipelineError> = None;

    let max_span_dups: u8 = match config.dedup {
        DedupMode::AnimeCadence { max_pass, .. } => max_pass.max(1),
        DedupMode::SingleThreshold { .. } => 4,
        // Actually bridge isolated dropped/duplicate frames (up to 3 consecutive)
        // by interpolating cleanly from anchor directly to the next moving frame.
        DedupMode::StaticSkip { .. } => 3,
        DedupMode::Off => 0,
    };

    // Initialize optional wgpu GPU compute warper for RGB8 frames (falls back cleanly to CPU Rayon).
    let gpu_warper_opt: Option<GpuWarper> = if let Some(vk) = &vk_engine_opt {
        if vk.uses_scaled_flow() && std::env::var_os("MOTIQ_CPU_WARP").is_none() {
            let (sw, sh) = vk.scaled_dimensions();
            match GpuWarper::try_new(descriptor, sw, sh) {
                Ok(gw) => {
                    emit_log(
                        PipelineLogLevel::Info,
                        "warp",
                        format!(
                            "GPU compute warper active: {} (flow={}x{}, out={}x{})",
                            gw.adapter_label(),
                            sw,
                            sh,
                            descriptor.width,
                            descriptor.height
                        ),
                    );
                    Some(gw)
                }
                Err(err) => {
                    emit_log(
                        PipelineLogLevel::Info,
                        "warp",
                        format!("GPU compute warper skipped ({err}); using CPU Rayon warper."),
                    );
                    None
                }
            }
        } else {
            emit_log(
                PipelineLogLevel::Info,
                "warp",
                "Using CPU Rayon warper (MOTIQ_CPU_WARP set or non-flow-head mode).".to_string(),
            );
            None
        }
    } else {
        None
    };

    // Spawn Vulkan workers: either 2-stage bounded overlap (GPU flow N+1 || CPU warp N)
    // for Fast/Max Speed, or 1 sequential worker for Relaxed/cool multitasking.
    let (pair_tx_opt, vk_worker_handles) = if let Some(vk_eng) = &vk_engine_opt {
        let (p_tx, p_rx) = bounded::<PairBatch>(1);
        let mut handles = Vec::with_capacity(2);

        if use_vk_overlap {
            let (prep_tx, prep_rx) = bounded::<PreparedPairBatch>(1);

            let vk_flow = Arc::clone(vk_eng);
            let cancel_flow = opts.cancel_flag.clone();
            let flow_h = thread::Builder::new()
                .name("motiq-vk-flow-0".to_string())
                .spawn(move || -> Result<(), PipelineError> {
                    for batch in p_rx {
                        if cancel_flow
                            .as_ref()
                            .map(|f| f.load(Ordering::Relaxed))
                            .unwrap_or(false)
                        {
                            return Err(PipelineError::Cancelled);
                        }
                        let needs_interp = batch
                            .items
                            .iter()
                            .any(|t| matches!(t, PairFrameTask::Interpolate { .. }));
                        let flow = if needs_interp {
                            Some(Arc::new(vk_flow.estimate_midpoint_flow(
                                &batch.anchor,
                                batch.anchor_scaled.as_deref().map(|v| v.as_slice()),
                                &batch.curr,
                                batch.curr_scaled.as_deref().map(|v| v.as_slice()),
                            )?))
                        } else {
                            None
                        };
                        if prep_tx
                            .send(PreparedPairBatch {
                                anchor: batch.anchor,
                                curr: batch.curr,
                                flow,
                                items: batch.items,
                            })
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(())
                })?;
            handles.push(flow_h);

            let tx = ordered_tx.clone();
            let vk_warp = Arc::clone(vk_eng);
            let w_pool = pool.clone();
            let roi = config.roi_mask.clone();
            let cancel_warp = opts.cancel_flag.clone();
            let interp_cnt = Arc::clone(&interp_count_atomic);
            let infer_us = Arc::clone(&total_infer_us_atomic);
            let mut gpu_warper = gpu_warper_opt;
            let warp_h = thread::Builder::new()
                .name("motiq-vk-warp-0".to_string())
                .spawn(move || -> Result<(), PipelineError> {
                    for batch in prep_rx {
                        if let (Some(gw), Some(flow)) = (gpu_warper.as_ref(), batch.flow.as_ref()) {
                            gw.upload_pair(
                                batch.anchor.as_slice(),
                                batch.curr.as_slice(),
                                &flow.fx0,
                                &flow.fy0,
                                &flow.fx1,
                                &flow.fy1,
                                &flow.mask,
                            );
                        }
                        for task in batch.items {
                            if cancel_warp
                                .as_ref()
                                .map(|f| f.load(Ordering::Relaxed))
                                .unwrap_or(false)
                            {
                                return Err(PipelineError::Cancelled);
                            }
                            match task {
                                PairFrameTask::Ready { seq, frame } => {
                                    if tx.send(EncoderItem::Frame { seq, frame }).is_err() {
                                        return Ok(());
                                    }
                                }
                                PairFrameTask::FinishChunk {
                                    chunk_idx,
                                    start_input,
                                    end_input,
                                    start_out_k,
                                    out_frames,
                                } => {
                                    if tx
                                        .send(EncoderItem::FinishChunk {
                                            chunk_idx,
                                            start_input,
                                            end_input,
                                            start_out_k,
                                            out_frames,
                                        })
                                        .is_err()
                                    {
                                        return Ok(());
                                    }
                                }
                                PairFrameTask::Interpolate { seq, alpha, pts_us } => {
                                    let Some(flow) = batch.flow.as_ref() else {
                                        continue;
                                    };
                                    let mut out_frame = w_pool.acquire(seq, pts_us);
                                    let t0 = Instant::now();
                                    let used_gpu = if let Some(gw) = gpu_warper.as_ref() {
                                        if gw
                                            .warp_timestep(alpha, out_frame.as_mut_slice())
                                            .is_ok()
                                        {
                                            true
                                        } else {
                                            gpu_warper = None;
                                            false
                                        }
                                    } else {
                                        false
                                    };
                                    if !used_gpu {
                                        vk_warp.warp_from_midpoint_flow(
                                            &batch.anchor,
                                            &batch.curr,
                                            flow,
                                            alpha,
                                            &mut out_frame,
                                        );
                                    }
                                    if roi.enabled && !roi.regions.is_empty() {
                                        let hud_src =
                                            if alpha < 0.5 { &batch.anchor } else { &batch.curr };
                                        apply_roi_mask(hud_src, &mut out_frame, &roi);
                                    }
                                    let dt_us = t0.elapsed().as_micros() as u64;
                                    infer_us.fetch_add(dt_us, Ordering::Relaxed);
                                    interp_cnt.fetch_add(1, Ordering::Relaxed);
                                    if tx
                                        .send(EncoderItem::Frame {
                                            seq,
                                            frame: Arc::new(out_frame),
                                        })
                                        .is_err()
                                    {
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            handles.push(warp_h);
        } else {
            let tx = ordered_tx.clone();
            let vk = Arc::clone(vk_eng);
            let w_pool = pool.clone();
            let roi = config.roi_mask.clone();
            let cancel = opts.cancel_flag.clone();
            let interp_cnt = Arc::clone(&interp_count_atomic);
            let infer_us = Arc::clone(&total_infer_us_atomic);
            let mut gpu_warper = gpu_warper_opt;
            let seq_h = thread::Builder::new()
                .name("motiq-vk-worker-0".to_string())
                .spawn(move || -> Result<(), PipelineError> {
                    for batch in p_rx {
                        let needs_interp = batch
                            .items
                            .iter()
                            .any(|t| matches!(t, PairFrameTask::Interpolate { .. }));
                        let cached_flow = if needs_interp && vk.uses_scaled_flow() {
                            Some(vk.estimate_midpoint_flow(
                                &batch.anchor,
                                batch.anchor_scaled.as_deref().map(|v| v.as_slice()),
                                &batch.curr,
                                batch.curr_scaled.as_deref().map(|v| v.as_slice()),
                            )?)
                        } else {
                            None
                        };
                        if let (Some(gw), Some(flow)) = (gpu_warper.as_ref(), cached_flow.as_ref()) {
                            gw.upload_pair(
                                batch.anchor.as_slice(),
                                batch.curr.as_slice(),
                                &flow.fx0,
                                &flow.fy0,
                                &flow.fx1,
                                &flow.fy1,
                                &flow.mask,
                            );
                        }
                        for task in batch.items {
                            if cancel
                                .as_ref()
                                .map(|f| f.load(Ordering::Relaxed))
                                .unwrap_or(false)
                            {
                                return Err(PipelineError::Cancelled);
                            }
                            match task {
                                PairFrameTask::Ready { seq, frame } => {
                                    if tx.send(EncoderItem::Frame { seq, frame }).is_err() {
                                        return Ok(());
                                    }
                                }
                                PairFrameTask::FinishChunk {
                                    chunk_idx,
                                    start_input,
                                    end_input,
                                    start_out_k,
                                    out_frames,
                                } => {
                                    if tx
                                        .send(EncoderItem::FinishChunk {
                                            chunk_idx,
                                            start_input,
                                            end_input,
                                            start_out_k,
                                            out_frames,
                                        })
                                        .is_err()
                                    {
                                        return Ok(());
                                    }
                                }
                                PairFrameTask::Interpolate { seq, alpha, pts_us } => {
                                    let mut out_frame = w_pool.acquire(seq, pts_us);
                                    let t0 = Instant::now();
                                    if let Some(flow) = cached_flow.as_ref() {
                                        let used_gpu = if let Some(gw) = gpu_warper.as_ref() {
                                            if gw
                                                .warp_timestep(alpha, out_frame.as_mut_slice())
                                                .is_ok()
                                            {
                                                true
                                            } else {
                                                gpu_warper = None;
                                                false
                                            }
                                        } else {
                                            false
                                        };
                                        if !used_gpu {
                                            vk.warp_from_midpoint_flow(
                                                &batch.anchor,
                                                &batch.curr,
                                                flow,
                                                alpha,
                                                &mut out_frame,
                                            );
                                        }
                                    } else {
                                        vk.interpolate_with_scaled(
                                            &batch.anchor,
                                            batch.anchor_scaled.as_deref().map(|v| v.as_slice()),
                                            &batch.curr,
                                            batch.curr_scaled.as_deref().map(|v| v.as_slice()),
                                            alpha,
                                            &mut out_frame,
                                        )?;
                                    }
                                    if roi.enabled && !roi.regions.is_empty() {
                                        let hud_src =
                                            if alpha < 0.5 { &batch.anchor } else { &batch.curr };
                                        apply_roi_mask(hud_src, &mut out_frame, &roi);
                                    }
                                    let dt_us = t0.elapsed().as_micros() as u64;
                                    infer_us.fetch_add(dt_us, Ordering::Relaxed);
                                    interp_cnt.fetch_add(1, Ordering::Relaxed);
                                    if tx
                                        .send(EncoderItem::Frame {
                                            seq,
                                            frame: Arc::new(out_frame),
                                        })
                                        .is_err()
                                    {
                                        return Ok(());
                                    }
                                }
                            }
                        }
                    }
                    Ok(())
                })?;
            handles.push(seq_h);
        }

        (Some(p_tx), handles)
    } else {
        (None, Vec::new())
    };

    let emit_telemetry = |done_frames: u64,
                          scene_cuts_detected: u64,
                          duplicates_skipped: u64,
                          on_telemetry: &mut F| {
        let elapsed = start_all.elapsed().as_secs_f64();
        let out_fps = if elapsed > 0.0 {
            done_frames as f64 / elapsed
        } else {
            0.0
        };
        let interp_done = interp_count_atomic.load(Ordering::Relaxed);
        let infer_total_ms = total_infer_us_atomic.load(Ordering::Relaxed) as f64 / 1000.0;
        let avg_inf = if interp_done > 0 {
            (infer_total_ms / interp_done as f64) as f32
        } else {
            0.0
        };
        let q_dec = decode_rx.len();
        let q_enc = ordered_tx.len();
        let eta_sec = total_frames_est.and_then(|tot| {
            if out_fps > 0.0 && tot > done_frames {
                Some((tot - done_frames) as f64 / out_fps)
            } else {
                None
            }
        });
        let snap = TelemetrySnapshot {
            rpt_ms: rpt_us.load(Ordering::Relaxed) as f32 / 1000.0,
            infer_ms: avg_inf,
            wpt_ms: wpt_us.load(Ordering::Relaxed) as f32 / 1000.0,
            queue_decode_len: q_dec,
            queue_encode_len: q_enc,
            decode_pressure: if q_dec == 0 { 1 } else { 0 },
            render_pressure: if q_enc >= 6 { 1 } else { 0 },
            output_fps: out_fps as f32,
            completed_frames: done_frames,
            total_frames_est,
            current_chunk: 1,
            vram_used_mb: None,
            eta_sec,
            scene_cuts_detected,
            duplicates_skipped,
        };
        on_telemetry(&snap);
    };

    for curr in decode_rx.iter() {
        if is_cancelled() {
            pipeline_err = Some(PipelineError::Cancelled);
            break;
        }

        let curr_idx = last_idx + 1;
        let diff = compute_frame_diff(&anchor, &curr);
        let is_cut = scene_detector.is_scene_cut(diff);
        let is_dup = !is_cut && is_duplicate_frame(config.dedup, diff);
        let at_chunk_boundary = shared_chunk_state.is_some() && curr_idx >= next_chunk_boundary;

        if !at_chunk_boundary && is_dup && max_span_dups > 0 && held_dups < max_span_dups {
            held_dups += 1;
            duplicates_skipped += 1;
            last_idx = curr_idx;
            continue;
        }

        if is_cut {
            scene_cuts_detected += 1;
            if logged_cuts < 20 {
                logged_cuts += 1;
                emit_log(
                    PipelineLogLevel::Info,
                    "cuts",
                    format!(
                        "Scene cut #{} at source frame {} (score={:.2}, mad={:.2}%, hist={:.2}%, corr={:.2}, action={:?})",
                        scene_cuts_detected,
                        curr_idx,
                        diff.cut_score,
                        diff.luma_mad_pct,
                        diff.hist_delta_pct,
                        diff.luma_corr,
                        config.scene_detect.action
                    ),
                );
            } else if logged_cuts == 20 {
                logged_cuts += 1;
                emit_log(
                    PipelineLogLevel::Info,
                    "cuts",
                    "Further per-frame cut logs suppressed (final count shown in summary).".to_string(),
                );
            }
        }
        if is_dup {
            duplicates_skipped += 1;
        }

        let curr_scaled = vk_engine_opt.as_ref().and_then(|vk| {
            if vk.uses_scaled_flow() {
                Some(Arc::new(vk.prepare_scaled_rgb8(&curr)))
            } else {
                None
            }
        });

        let span_len = (curr_idx - anchor_idx).max(1) as f64;
        let mut pair_items: Vec<PairFrameTask> = Vec::new();
        while (out_k as f64) * step < (curr_idx as f64) - 1e-6 {
            if is_cancelled() {
                pipeline_err = Some(PipelineError::Cancelled);
                break;
            }

            let pos = (out_k as f64) * step;
            let alpha = ((pos - anchor_idx as f64) / span_len).clamp(0.0, 1.0);
            let pts_us = (out_k as f64 * out_frame_us).round() as i64;
            let seq = out_k;

            if alpha < 1e-4 || is_dup {
                passthrough_frames += 1;
                last_emitted_src_idx = Some(anchor_idx);
                let f = Arc::clone(&anchor);
                if pair_tx_opt.is_some() {
                    pair_items.push(PairFrameTask::Ready { seq, frame: f });
                } else if ordered_tx.send(EncoderItem::Frame { seq, frame: f }).is_err() {
                    break;
                }
            } else if alpha > 1.0 - 1e-4 {
                passthrough_frames += 1;
                last_emitted_src_idx = Some(curr_idx);
                let f = Arc::clone(&curr);
                if pair_tx_opt.is_some() {
                    pair_items.push(PairFrameTask::Ready { seq, frame: f });
                } else if ordered_tx.send(EncoderItem::Frame { seq, frame: f }).is_err() {
                    break;
                }
            } else if is_cut {
                let f = match config.scene_detect.action {
                    SceneCutAction::Hold => {
                        if alpha < 0.5 {
                            last_emitted_src_idx = Some(anchor_idx);
                            Arc::clone(&anchor)
                        } else {
                            last_emitted_src_idx = Some(curr_idx);
                            Arc::clone(&curr)
                        }
                    }
                    SceneCutAction::Blend => {
                        last_emitted_src_idx = None;
                        let mut out_frame = pool.acquire(seq, pts_us);
                        blend_frames(&anchor, &curr, alpha as f32, &mut out_frame);
                        Arc::new(out_frame)
                    }
                };
                passthrough_frames += 1;
                if pair_tx_opt.is_some() {
                    pair_items.push(PairFrameTask::Ready { seq, frame: f });
                } else if ordered_tx.send(EncoderItem::Frame { seq, frame: f }).is_err() {
                    break;
                }
            } else if pair_tx_opt.is_some() {
                last_emitted_src_idx = None;
                pair_items.push(PairFrameTask::Interpolate {
                    seq,
                    alpha: alpha as f32,
                    pts_us,
                });
            } else if let Some(ort_eng) = &mut onnx_engine_opt {
                last_emitted_src_idx = None;
                let mut out_frame = pool.acquire(seq, pts_us);
                let t0 = Instant::now();
                if let Err(e) = ort_eng.interpolate(&anchor, &curr, alpha as f32, &mut out_frame) {
                    pipeline_err = Some(e.into());
                    break;
                }
                if config.roi_mask.enabled && !config.roi_mask.regions.is_empty() {
                    let hud_src = if alpha < 0.5 { &anchor } else { &curr };
                    apply_roi_mask(hud_src, &mut out_frame, &config.roi_mask);
                }
                let dt_us = t0.elapsed().as_micros() as u64;
                total_infer_us_atomic.fetch_add(dt_us, Ordering::Relaxed);
                interp_count_atomic.fetch_add(1, Ordering::Relaxed);
                if ordered_tx
                    .send(EncoderItem::Frame {
                        seq,
                        frame: Arc::new(out_frame),
                    })
                    .is_err()
                {
                    break;
                }
            }

            out_k += 1;

            if last_emit.elapsed() >= Duration::from_millis(150) {
                let done = completed_out.load(Ordering::Relaxed).max(1);
                emit_telemetry(
                    done,
                    scene_cuts_detected,
                    duplicates_skipped,
                    &mut on_telemetry,
                );
                if last_log_progress.elapsed() >= Duration::from_secs(2) {
                    let elapsed = start_all.elapsed().as_secs_f64();
                    let out_fps = if elapsed > 0.0 {
                        done as f64 / elapsed
                    } else {
                        0.0
                    };
                    let interp_done = interp_count_atomic.load(Ordering::Relaxed);
                    let avg_inf = if interp_done > 0 {
                        (total_infer_us_atomic.load(Ordering::Relaxed) as f64 / 1000.0)
                            / interp_done as f64
                    } else {
                        0.0
                    };
                    let eta_txt = total_frames_est
                        .and_then(|tot| {
                            if out_fps > 0.0 && tot > done {
                                Some(format!("{:.1}s", (tot - done) as f64 / out_fps))
                            } else {
                                None
                            }
                        })
                        .unwrap_or_else(|| "-".to_string());
                    emit_log(
                        PipelineLogLevel::Info,
                        "progress",
                        format!(
                            "frames={}/{} | out={:.2} fps | infer={:.1}ms | rpt={:.1}ms | wpt={:.1}ms | cuts={} dups={} | q={}/{} | eta={}",
                            done,
                            total_frames_est
                                .map(|n| n.to_string())
                                .unwrap_or_else(|| "?".to_string()),
                            out_fps,
                            avg_inf,
                            rpt_us.load(Ordering::Relaxed) as f64 / 1000.0,
                            wpt_us.load(Ordering::Relaxed) as f64 / 1000.0,
                            scene_cuts_detected,
                            duplicates_skipped,
                            decode_rx.len(),
                            ordered_tx.len(),
                            eta_txt
                        ),
                    );
                    last_log_progress = Instant::now();
                }
                last_emit = Instant::now();
            }
        }

        if pipeline_err.is_some() {
            break;
        }

        if at_chunk_boundary && out_k > current_chunk_start_out_k {
            let fin_task = PairFrameTask::FinishChunk {
                chunk_idx: current_chunk_idx,
                start_input: current_chunk_start_input,
                end_input: curr_idx,
                start_out_k: current_chunk_start_out_k,
                out_frames: out_k - current_chunk_start_out_k,
            };
            if pair_tx_opt.is_some() {
                pair_items.push(fin_task);
            } else if ordered_tx
                .send(EncoderItem::FinishChunk {
                    chunk_idx: current_chunk_idx,
                    start_input: current_chunk_start_input,
                    end_input: curr_idx,
                    start_out_k: current_chunk_start_out_k,
                    out_frames: out_k - current_chunk_start_out_k,
                })
                .is_err()
            {
                break;
            }
            current_chunk_idx += 1;
            current_chunk_start_input = curr_idx;
            current_chunk_start_out_k = out_k;
            next_chunk_boundary = (current_chunk_idx + 1).saturating_mul(chunk_size);
        }

        if let Some(p_tx) = &pair_tx_opt {
            if !pair_items.is_empty()
                && p_tx
                    .send(PairBatch {
                        anchor: Arc::clone(&anchor),
                        anchor_scaled: anchor_scaled.clone(),
                        curr: Arc::clone(&curr),
                        curr_scaled: curr_scaled.clone(),
                        items: pair_items,
                    })
                    .is_err()
            {
                break;
            }
        }

        anchor = curr;
        anchor_scaled = curr_scaled;
        anchor_idx = curr_idx;
        last_idx = curr_idx;
        held_dups = 0;
    }

    let total_input_frames = last_idx + 1;
    if pipeline_err.is_none() && !is_cancelled() {
        let mut tail_items: Vec<PairFrameTask> = Vec::new();
        // Emit the final source frame at most once so interpolated exports end cleanly
        // on the last moving frame instead of repeating it `dst_fps / src_fps` times.
        if should_emit_final_anchor(out_k, anchor_idx, step, last_emitted_src_idx) {
            passthrough_frames += 1;
            let seq = out_k;
            let f = Arc::clone(&anchor);
            if pair_tx_opt.is_some() {
                tail_items.push(PairFrameTask::Ready { seq, frame: f });
            } else {
                let _ = ordered_tx.send(EncoderItem::Frame { seq, frame: f });
            }
            out_k += 1;
        }
        if shared_chunk_state.is_some() && out_k > current_chunk_start_out_k {
            if pair_tx_opt.is_some() {
                tail_items.push(PairFrameTask::FinishChunk {
                    chunk_idx: current_chunk_idx,
                    start_input: current_chunk_start_input,
                    end_input: total_input_frames,
                    start_out_k: current_chunk_start_out_k,
                    out_frames: out_k - current_chunk_start_out_k,
                });
            } else {
                let _ = ordered_tx.send(EncoderItem::FinishChunk {
                    chunk_idx: current_chunk_idx,
                    start_input: current_chunk_start_input,
                    end_input: total_input_frames,
                    start_out_k: current_chunk_start_out_k,
                    out_frames: out_k - current_chunk_start_out_k,
                });
            }
        }
        if let Some(p_tx) = &pair_tx_opt {
            if !tail_items.is_empty() {
                let _ = p_tx.send(PairBatch {
                    anchor: Arc::clone(&anchor),
                    anchor_scaled: None,
                    curr: Arc::clone(&anchor),
                    curr_scaled: None,
                    items: tail_items,
                });
            }
        }
    }

    drop(pair_tx_opt);
    for (idx, h) in vk_worker_handles.into_iter().enumerate() {
        match h.join() {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                if pipeline_err.is_none() {
                    pipeline_err = Some(e);
                }
            }
            Err(_) => {
                if pipeline_err.is_none() {
                    pipeline_err = Some(PipelineError::ThreadPanic(format!(
                        "motiq-vk-worker-{idx}"
                    )));
                }
            }
        }
    }

    drop(ordered_tx);
    drop(decode_rx);

    let dec_res = decode_handle
        .join()
        .map_err(|_| PipelineError::ThreadPanic("motiq-decode".to_string()))?;
    let enc_res = encode_handle
        .join()
        .map_err(|_| PipelineError::ThreadPanic("motiq-encode".to_string()))?;

    let cleanup_partial_chunk = || {
        if let Some(cs) = &shared_chunk_state {
            let mut st = cs.lock().unwrap();
            if let Some(part) = st.current_part_path.take() {
                let _ = std::fs::remove_file(part);
            }
            let saved = st.manifest.completed_chunks.len();
            let cached_bytes = dir_size_bytes(&st.job_dir);
            (saved, st.manifest.job_key.clone(), cached_bytes)
        } else {
            (0, String::new(), 0)
        }
    };

    if is_cancelled() {
        if let Some(_cs) = &shared_chunk_state {
            let (saved, key, bytes) = cleanup_partial_chunk();
            emit_log(
                PipelineLogLevel::Warn,
                "cancel",
                format!(
                    "Render cancelled; kept {saved} completed chunk(s) for Resume ({:.1} MB, auto-expires in {}h).",
                    bytes as f64 / (1024.0 * 1024.0),
                    CHECKPOINT_MAX_AGE_HOURS
                ),
            );
            if saved > 0 {
                if let Ok(mut cb) = on_checkpoint_shared.lock() {
                    cb(&CheckpointEvent {
                        job_key: key,
                        completed_chunks: saved as u64,
                        total_chunks_est: None,
                        cached_bytes: bytes,
                        cleared: false,
                    });
                }
            }
        } else {
            if !config.output_image_sequence {
                let _ = std::fs::remove_file(&encode_target);
            }
            emit_log(
                PipelineLogLevel::Warn,
                "cancel",
                "Render cancelled by user; temporary output removed.".to_string(),
            );
        }
        return Err(PipelineError::Cancelled);
    }

    if let Some(err) = pipeline_err {
        if shared_chunk_state.is_some() {
            let (saved, _, _) = cleanup_partial_chunk();
            emit_log(
                PipelineLogLevel::Warn,
                "checkpoint",
                format!("Job stopped with {saved} saved chunk(s) available for Resume (48h TTL)."),
            );
        } else if !config.output_image_sequence {
            let _ = std::fs::remove_file(&encode_target);
        }
        emit_log(PipelineLogLevel::Error, "pipeline", err.to_string());
        return Err(err);
    }

    let input_frames = match dec_res {
        Ok(n) => {
            emit_log(
                PipelineLogLevel::Info,
                "decode",
                format!("Decode finished: {n} input frames read."),
            );
            n
        }
        Err(err) => {
            let _ = cleanup_partial_chunk();
            emit_log(
                PipelineLogLevel::Error,
                "decode",
                format!("Decode thread failed: {err}"),
            );
            return Err(err);
        }
    };
    let output_frames = match enc_res {
        Ok(w) => {
            emit_log(
                PipelineLogLevel::Info,
                "encode",
                format!("Encode finished: {w} output frames written."),
            );
            w
        }
        Err(err) => {
            if shared_chunk_state.is_some() {
                let _ = cleanup_partial_chunk();
            } else if !config.output_image_sequence {
                let _ = std::fs::remove_file(&encode_target);
            }
            emit_log(
                PipelineLogLevel::Error,
                "encode",
                format!("Encode thread failed: {err}"),
            );
            return Err(err);
        }
    };

    if let Some(cs) = &shared_chunk_state {
        let (job_dir, chunks) = {
            let st = cs.lock().unwrap();
            (st.job_dir.clone(), st.manifest.completed_chunks.clone())
        };
        emit_log(
            PipelineLogLevel::Info,
            "checkpoint",
            format!(
                "Concatenating {} completed chunk(s) via stream copy...",
                chunks.len()
            ),
        );
        if let Err(err) = concat_chunk_files(&opts.ffmpeg_bin, &job_dir, &chunks, &encode_target) {
            emit_log(
                PipelineLogLevel::Error,
                "checkpoint",
                format!("Chunk concat failed: {err}"),
            );
            return Err(err.into());
        }
    }

    let final_output_path = if !config.output_image_sequence {
        let safe_final = resolve_unique_output_path(&final_output_path, false);
        emit_log(
            PipelineLogLevel::Info,
            "remux",
            format!(
                "Remuxing into {} (audio={:?}, subs={}, slowmo={:.2}x)",
                safe_final.display(),
                config.audio_mode,
                config.keep_subtitles,
                config.slow_motion_factor
            ),
        );
        let rendered_video_dur_sec =
            (output_frames > 0 && dst_fps > 0.0).then(|| output_frames as f64 / dst_fps);
        if let Err(err) = remux_with_source_tracks(
            &opts.ffmpeg_bin,
            &encode_target,
            &config.input_path,
            &safe_final,
            &encoder_used,
            &effective_color,
            config.audio_mode,
            config.keep_subtitles,
            config.slow_motion_factor,
            rendered_video_dur_sec,
        ) {
            emit_log(
                PipelineLogLevel::Error,
                "remux",
                format!("Remux failed: {err}"),
            );
            return Err(err.into());
        }
        let _ = std::fs::remove_file(&encode_target);
        emit_log(
            PipelineLogLevel::Info,
            "remux",
            "Remux complete; temporary video removed.".to_string(),
        );
        safe_final
    } else {
        final_output_path
    };

    if let Some(cs) = &shared_chunk_state {
        if !config.chunk.keep_chunks_on_finish {
            let (job_dir, job_key, freed) = {
                let st = cs.lock().unwrap();
                (
                    st.job_dir.clone(),
                    st.manifest.job_key.clone(),
                    dir_size_bytes(&st.job_dir),
                )
            };
            let _ = std::fs::remove_dir_all(&job_dir);
            emit_log(
                PipelineLogLevel::Info,
                "checkpoint",
                format!(
                    "Cleared checkpoint cache for job {job_key} ({:.1} MB freed on completion).",
                    freed as f64 / (1024.0 * 1024.0)
                ),
            );
            if let Ok(mut cb) = on_checkpoint_shared.lock() {
                cb(&CheckpointEvent {
                    job_key,
                    completed_chunks: 0,
                    total_chunks_est: None,
                    cached_bytes: 0,
                    cleared: true,
                });
            }
        }
    }

    let interpolated_frames = interp_count_atomic.load(Ordering::Relaxed);
    let total_infer_ms = total_infer_us_atomic.load(Ordering::Relaxed) as f64 / 1000.0;
    let elapsed_sec = start_all.elapsed().as_secs_f64();
    let avg_output_fps = if elapsed_sec > 0.0 {
        output_frames as f64 / elapsed_sec
    } else {
        0.0
    };
    let avg_infer_ms = if interpolated_frames > 0 {
        // Wall-clock equivalent per interpolated frame across parallel workers
        total_infer_ms / interpolated_frames as f64
    } else {
        0.0
    };

    emit_log(
        PipelineLogLevel::Info,
        "done",
        format!(
            "Completed in {:.2}s | in={} out={} (interp={}, passthrough={}) | cuts={} dups={} | avg={:.2} fps ({:.1}ms/frame) | backend={} | encoder={} | file={}",
            elapsed_sec,
            input_frames,
            output_frames,
            interpolated_frames,
            passthrough_frames,
            scene_cuts_detected,
            duplicates_skipped,
            avg_output_fps,
            avg_infer_ms,
            provider_used,
            if config.output_image_sequence {
                format!("image2 ({})", config.image_format)
            } else {
                encoder_used.clone()
            },
            final_output_path.display()
        ),
    );

    Ok(PipelineSummary {
        input_path: config.input_path.to_string_lossy().to_string(),
        output_path: final_output_path.to_string_lossy().to_string(),
        width: if config.geometry.width > 0 {
            config.geometry.width & !1
        } else {
            encode_descriptor.width
        },
        height: if config.geometry.height > 0 {
            config.geometry.height & !1
        } else {
            encode_descriptor.height
        },
        source_fps: media.r_frame_rate,
        output_fps: config.target_fps,
        provider_used,
        encoder_used: if config.output_image_sequence {
            format!("image2 ({})", config.image_format)
        } else {
            encoder_used
        },
        input_frames,
        output_frames,
        passthrough_frames,
        interpolated_frames,
        scene_cuts_detected,
        duplicates_skipped,
        elapsed_sec,
        avg_output_fps,
        avg_infer_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unique_output_path_never_overwrites_existing_files() {
        let dir = std::env::temp_dir().join(format!("motiq_uniq_test_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let base = dir.join("clip_motiq_60fps.mkv");
        assert_eq!(resolve_unique_output_path(&base, false), base);

        std::fs::write(&base, b"existing-1").unwrap();
        let second = resolve_unique_output_path(&base, false);
        assert_eq!(second, dir.join("clip_motiq_60fps_2.mkv"));

        std::fs::write(&second, b"existing-2").unwrap();
        let third = resolve_unique_output_path(&base, false);
        assert_eq!(third, dir.join("clip_motiq_60fps_3.mkv"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn unique_output_path_handles_non_empty_image_sequence_dir() {
        let dir = std::env::temp_dir().join(format!("motiq_uniq_seq_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let seq_base = dir.join("clip_motiq_60fps_frames");
        std::fs::create_dir_all(&seq_base).unwrap();

        // Empty folder is safe to reuse
        assert_eq!(resolve_unique_output_path(&seq_base, true), seq_base);

        // Non-empty folder gets bumped to _2
        std::fs::write(seq_base.join("frame_000001.png"), b"png").unwrap();
        assert_eq!(
            resolve_unique_output_path(&seq_base, true),
            dir.join("clip_motiq_60fps_frames_2")
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn exact_end_frame_eliminates_trailing_deadframe_padding() {
        // 30 -> 480 fps (16x) on 90 frames: 89 pairs * 16 + 1 exact final frame = 1425 (was 1440 with 16 frozen copies)
        let step_16x = 30.0 / 480.0;
        assert_eq!(estimate_output_frames(90, step_16x), 1425);
        assert!(should_emit_final_anchor(1424, 89, step_16x, None));

        // 24 -> 60 fps (2.5x) on 10 frames: 23 loop frames + 1 exact final frame = 24
        let step_25x = 24.0 / 60.0;
        assert_eq!(estimate_output_frames(10, step_25x), 24);
        assert!(should_emit_final_anchor(23, 9, step_25x, None));

        // Fractional dedup FPS (810/29 -> 480) on 27 frames: 447 loop frames + 1 = 448 (was 464 with 17 frozen copies)
        let step_frac = (810.0 / 29.0) / 480.0;
        assert_eq!(estimate_output_frames(27, step_frac), 448);
        assert!(should_emit_final_anchor(447, 26, step_frac, None));

        // If the final pair already emitted `curr` (alpha > 1 - 1e-4 or SceneCutAction::Hold), emit 0 extra copies
        assert!(!should_emit_final_anchor(880, 54, step_16x, Some(54)));

        // Single-frame video always emits its 1 frame
        assert_eq!(estimate_output_frames(1, step_16x), 1);
        assert!(should_emit_final_anchor(0, 0, step_16x, None));

        // 1:1 (60 -> 60) keeps exact 10 frames; 2:1 downsampling (60 -> 30) keeps exact 5 / 6 frames
        assert_eq!(estimate_output_frames(10, 1.0), 10);
        assert!(should_emit_final_anchor(9, 9, 1.0, Some(8)));
        assert_eq!(estimate_output_frames(10, 2.0), 5);
        assert!(!should_emit_final_anchor(5, 9, 2.0, Some(8)));
        assert!(should_emit_final_anchor(5, 10, 2.0, Some(8)));
    }
}
