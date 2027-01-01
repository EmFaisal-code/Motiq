#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod cutter;
mod detect_frame;
mod mpv_player;
mod scene_split;

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;
use std::time::{SystemTime, UNIX_EPOCH};

use base64::Engine as _;
use motiq_core::{
    AudioMode, ChunkConfig, ColorProfileOverride, ContentProfile, DedupMode, EncodeSpeedPreset,
    JobConfig, OutputGeometryConfig, PipelineOrder, Preset, RateControlMode, RoiMask,
    SceneDetectConfig, TileConfig, builtin_presets,
};
use motiq_gpu::{GpuAdapterInfo, primary_gpu_vendor, probe_gpu_adapters};
use motiq_infer::{
    BenchReport, ExecutionProviderKind, ModelRegistry, OrtProbeReport, SrModelManifest,
    VfiModelManifest, benchmark_vfi_onnx, probe_ort_runtime,
};
use motiq_media::{
    FfmpegCapabilities, MediaInfo, SyntheticClipInfo, generate_test_suite, probe_ffmpeg,
    probe_media, resolve_ffmpeg_bin, resolve_ffprobe_bin, silent_command,
};
use motiq_pipeline::{
    CHECKPOINT_MAX_AGE_SECS, PipelineError, PipelineLogLevel, PipelineRunOptions, PipelineSummary,
    clear_all_checkpoints, default_checkpoint_cache_dir, inspect_resume_cache,
    prune_expired_checkpoints, remove_job_checkpoint, resolve_unique_output_path,
    run_vfi_pipeline_with_hooks,
};
use serde::{Deserialize, Serialize};
use sysinfo::System;
use tauri::{AppHandle, Emitter};

static RENDER_BUSY: AtomicBool = AtomicBool::new(false);
static RENDER_CANCEL: AtomicBool = AtomicBool::new(false);

fn find_workspace_root() -> PathBuf {
    // Prefer the executable's own directory tree first so packaged portable builds
    // launched via desktop shortcuts or arbitrary working directories always find
    // their bundled `models/` and `runtime/` folders.
    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.as_path();
        while let Some(p) = cur.parent() {
            if p.join("models").join("models.toml").is_file() {
                return p.to_path_buf();
            }
            cur = p;
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        let mut cur = cwd.as_path();
        loop {
            if cur.join("models").join("models.toml").is_file() {
                return cur.to_path_buf();
            }
            match cur.parent() {
                Some(p) => cur = p,
                None => break,
            }
        }
    }
    std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|p| p.to_path_buf()))
        .or_else(|| std::env::current_dir().ok())
        .unwrap_or_else(|| PathBuf::from("."))
}

fn ensure_ort_env_path(root: &Path) {
    let runtime_dir = root.join("runtime");
    if std::env::var_os("MOTIQ_RUNTIME_DIR").is_none() && runtime_dir.is_dir() {
        unsafe {
            std::env::set_var("MOTIQ_RUNTIME_DIR", &runtime_dir);
        }
    }
    if std::env::var_os("ORT_DYLIB_PATH").is_none() {
        let candidate = runtime_dir.join("onnxruntime.dll");
        if candidate.is_file() {
            // Safe at startup before worker threads spawn.
            unsafe {
                std::env::set_var("ORT_DYLIB_PATH", &candidate);
            }
        }
    }
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct HardwareProbeResponse {
    cpu_brand: String,
    logical_cores: usize,
    total_ram_gb: f64,
    available_ram_gb: f64,
    recommended_ram_pool_mb: usize,
    gpu_adapters: Vec<GpuAdapterInfo>,
    ort: OrtProbeReport,
    ffmpeg: Option<FfmpegCapabilities>,
    ffmpeg_error: Option<String>,
    workspace_root: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct InspectResponse {
    media: MediaInfo,
    safe_target_fps: String,
    safe_target_fps_float: f64,
    source_fps_label: String,
    suggested_output_path: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ModelItem {
    id: String,
    name: String,
    family: String,
    kind: String,
    recommended_for: Vec<String>,
    filename: String,
    full_path: String,
    installed: bool,
    has_onnx: bool,
    download_url: String,
    scale: Option<u32>,
    precision: String,
    padding_or_tile: u32,
    notes: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct PreviewFrameResponse {
    data_url: String,
    timestamp_sec: f64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RenderRequest {
    job_id: String,
    input_path: String,
    output_path: String,
    preset_id: Option<String>,
    target_fps: u32,
    safe_fps: bool,
    slow_motion_factor: f32,
    model_id: String,
    sr_model_id: Option<String>,
    provider: String,
    encoder: String,
    crf: u8,
    rate_control: RateControlMode,
    target_bitrate_mbps: f32,
    encode_preset: EncodeSpeedPreset,
    force_10bit: bool,
    keep_alpha: bool,
    color_override: ColorProfileOverride,
    audio_mode: AudioMode,
    keep_subtitles: bool,
    output_image_sequence: bool,
    image_format: String,
    geometry: OutputGeometryConfig,
    flow_scale: f32,
    fp16: bool,
    tta_ensemble: bool,
    inference_threads: usize,
    #[serde(default = "default_true_req")]
    gpu_cpu_overlap: bool,
    #[serde(default = "default_true_req")]
    resume_enabled: bool,
    #[serde(default = "default_chunk_frames_req")]
    chunk_frames: u64,
    ram_budget_mb: usize,
    dedup: DedupMode,
    scene_detect: SceneDetectConfig,
    roi_mask: RoiMask,
}

fn default_true_req() -> bool {
    true
}

fn default_chunk_frames_req() -> u64 {
    300
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct CheckpointEventPayload {
    job_id: String,
    job_key: String,
    completed_chunks: u64,
    total_chunks_est: Option<u64>,
    cached_bytes: u64,
    cleared: bool,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ResumeCacheInfoPayload {
    cache_dir: String,
    total_bytes: u64,
    job_count: u64,
    max_age_hours: u64,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct ClearCacheResultPayload {
    freed_bytes: u64,
    removed_jobs: u64,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct JobFinishedEvent {
    job_id: String,
    summary: PipelineSummary,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct JobErrorEvent {
    job_id: String,
    message: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct JobCancelledEvent {
    job_id: String,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct TelemetryEvent {
    job_id: String,
    snapshot: motiq_core::TelemetrySnapshot,
}

#[derive(Serialize, Clone)]
#[serde(rename_all = "camelCase")]
struct LogEventPayload {
    job_id: String,
    log_path: String,
    time: String,
    elapsed_ms: u64,
    level: String,
    stage: String,
    message: String,
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct LogFileInfo {
    name: String,
    path: String,
    size_bytes: u64,
    modified_epoch_ms: u64,
}

fn logs_dir() -> PathBuf {
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        PathBuf::from(local).join("Motiq").join("logs")
    } else {
        find_workspace_root().join("logs")
    }
}

fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = z.div_euclid(146_097);
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    (year, m as u32, d as u32)
}

fn format_utc_now() -> (String, String, String) {
    let dur = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let total_secs = dur.as_secs() as i64;
    let ms = dur.subsec_millis();
    let days = total_secs.div_euclid(86_400);
    let secs_of_day = total_secs.rem_euclid(86_400);
    let hour = secs_of_day / 3600;
    let min = (secs_of_day % 3600) / 60;
    let sec = secs_of_day % 60;
    let (year, month, day) = civil_from_days(days);
    let file_stamp = format!("{year:04}{month:02}{day:02}_{hour:02}{min:02}{sec:02}");
    let full_utc = format!("{year:04}-{month:02}-{day:02} {hour:02}:{min:02}:{sec:02}.{ms:03} UTC");
    let short_time = format!("{hour:02}:{min:02}:{sec:02}.{ms:03}");
    (file_stamp, full_utc, short_time)
}

fn sanitize_log_stem(input: &Path) -> String {
    let stem = input
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("render");
    let cleaned: String = stem
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    let trimmed = cleaned.trim_matches('_');
    if trimmed.is_empty() {
        "render".to_string()
    } else {
        trimmed.to_string()
    }
}

fn create_job_log_file(input_path: &Path) -> Result<(PathBuf, std::fs::File), std::io::Error> {
    let dir = logs_dir();
    std::fs::create_dir_all(&dir)?;
    let (stamp, _, _) = format_utc_now();
    let stem = sanitize_log_stem(input_path);
    let candidate = dir.join(format!("motiq_{stamp}_{stem}.log"));
    let log_path = resolve_unique_output_path(&candidate, false);
    let file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&log_path)?;
    Ok((log_path, file))
}

fn parse_provider(raw: &str) -> ExecutionProviderKind {
    match raw.to_ascii_lowercase().as_str() {
        "vulkan" | "ncnn" | "vulkan_ncnn" => ExecutionProviderKind::Vulkan,
        "directml" => ExecutionProviderKind::DirectMl,
        "cuda" => ExecutionProviderKind::Cuda,
        "tensorrt" => ExecutionProviderKind::TensorRt,
        "cpu" => ExecutionProviderKind::Cpu,
        _ => ExecutionProviderKind::Auto,
    }
}

#[tauri::command]
fn probe_hardware() -> Result<HardwareProbeResponse, String> {
    let root = find_workspace_root();
    ensure_ort_env_path(&root);

    let mut sys = System::new_all().map_err(|e| e.to_string())?;
    sys.refresh_all();

    let cpu_brand = sys
        .cpus()
        .first()
        .map(|c| c.brand().trim().to_string())
        .unwrap_or_else(|| "Unknown CPU".to_string());
    let logical_cores = sys.cpus().len();
    let total_ram_bytes = sys.total_memory();
    let avail_ram_bytes = sys.available_memory();
    let total_ram_gb = total_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let available_ram_gb = avail_ram_bytes as f64 / (1024.0 * 1024.0 * 1024.0);
    let total_ram_mb = (total_ram_bytes / (1024 * 1024)) as usize;
    let recommended_ram_pool_mb = (((total_ram_mb / 10) + 64) / 128 * 128).clamp(512, 3072);

    let gpu_adapters = probe_gpu_adapters();
    let vendor_hint = primary_gpu_vendor(&gpu_adapters);
    let ort = probe_ort_runtime();
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let ffprobe_bin = resolve_ffprobe_bin();
    let (ffmpeg, ffmpeg_error) = match probe_ffmpeg(&ffmpeg_bin, &ffprobe_bin, vendor_hint.as_deref()) {
        Ok(caps) => (Some(caps), None),
        Err(err) => (None, Some(err.to_string())),
    };

    Ok(HardwareProbeResponse {
        cpu_brand,
        logical_cores,
        total_ram_gb,
        available_ram_gb,
        recommended_ram_pool_mb,
        gpu_adapters,
        ort,
        ffmpeg,
        ffmpeg_error,
        workspace_root: root.to_string_lossy().to_string(),
    })
}

#[tauri::command]
fn get_presets() -> Vec<Preset> {
    builtin_presets()
}

#[tauri::command]
fn get_models() -> Result<Vec<ModelItem>, String> {
    let root = find_workspace_root();
    let reg_path = root.join("models").join("models.toml");
    let cache_dir = root.join("models").join("cache");
    let registry = ModelRegistry::load_from_file(&reg_path).map_err(|e| e.to_string())?;

    let mut items = Vec::new();
    for m in registry.vfi_models {
        let VfiModelManifest {
            id,
            name,
            family,
            recommended_for,
            filename,
            ncnn_dir,
            padding_multiple,
            precision,
            notes,
            download_url,
            ..
        } = m;
        let full_file = cache_dir.join(&filename);
        let has_onnx = filename.to_ascii_lowercase().ends_with(".onnx");
        let ncnn_installed = ncnn_dir
            .as_ref()
            .map(|d| {
                let dir = cache_dir.join(d);
                dir.join("flownet.param").is_file() && dir.join("flownet.bin").is_file()
            })
            .unwrap_or(false);
        let display_path = if ncnn_installed {
            cache_dir
                .join(ncnn_dir.as_deref().unwrap_or(&filename))
                .to_string_lossy()
                .to_string()
        } else {
            full_file.to_string_lossy().to_string()
        };
        items.push(ModelItem {
            id,
            name,
            family,
            kind: "vfi".to_string(),
            recommended_for,
            filename,
            full_path: display_path,
            installed: full_file.is_file() || ncnn_installed,
            has_onnx,
            download_url,
            scale: None,
            precision,
            padding_or_tile: padding_multiple,
            notes,
        });
    }
    for m in registry.sr_models {
        let SrModelManifest {
            id,
            name,
            family,
            recommended_for,
            scale,
            filename,
            default_tile_size,
            precision,
            notes,
            download_url,
            ..
        } = m;
        let full = cache_dir.join(&filename);
        items.push(ModelItem {
            id,
            name,
            family,
            kind: "sr".to_string(),
            recommended_for,
            filename,
            full_path: full.to_string_lossy().to_string(),
            installed: full.is_file(),
            has_onnx: true,
            download_url,
            scale: Some(scale),
            precision,
            padding_or_tile: default_tile_size,
            notes,
        });
    }
    Ok(items)
}

#[tauri::command]
fn get_unique_output_path(path: String, is_image_sequence: bool) -> String {
    resolve_unique_output_path(Path::new(&path), is_image_sequence)
        .to_string_lossy()
        .to_string()
}

#[tauri::command]
fn inspect_media(path: String, target_fps: u32, safe_fps: bool) -> Result<InspectResponse, String> {
    let media_path = PathBuf::from(&path);
    let media = probe_media(&resolve_ffprobe_bin(), &media_path).map_err(|e| e.to_string())?;
    let safe = media
        .r_frame_rate
        .resolve_safe_target(target_fps, safe_fps)
        .map_err(|e| e.to_string())?;

    let stem = media_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let parent = media_path.parent().unwrap_or_else(|| Path::new("."));
    let raw_suggested = parent.join(format!("{stem}_motiq_{target_fps}fps.mp4"));
    let suggested = resolve_unique_output_path(&raw_suggested, false);

    Ok(InspectResponse {
        source_fps_label: media.r_frame_rate.to_string(),
        safe_target_fps: safe.ffmpeg_string(),
        safe_target_fps_float: safe.as_f64(),
        suggested_output_path: suggested.to_string_lossy().to_string(),
        media,
    })
}

#[tauri::command]
fn extract_preview_frame(path: String, timestamp_sec: f64) -> Result<PreviewFrameResponse, String> {
    let ts = timestamp_sec.max(0.0);
    let ts_arg = format!("{ts:.3}");
    let output = silent_command(&resolve_ffmpeg_bin())
        .args([
            "-v",
            "error",
            "-ss",
            &ts_arg,
            "-i",
            &path,
            "-frames:v",
            "1",
            "-vf",
            "scale=min(1280\\,iw):-2",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "4",
            "pipe:1",
        ])
        .output()
        .map_err(|e| format!("failed to spawn ffmpeg for preview frame: {e}"))?;

    if !output.status.success() || output.stdout.is_empty() {
        return Err(format!(
            "ffmpeg preview frame extraction failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }

    let b64 = base64::engine::general_purpose::STANDARD.encode(&output.stdout);
    Ok(PreviewFrameResponse {
        data_url: format!("data:image/jpeg;base64,{b64}"),
        timestamp_sec: ts,
    })
}

#[tauri::command]
fn cancel_render() -> Result<(), String> {
    if RENDER_BUSY.load(Ordering::Acquire) {
        RENDER_CANCEL.store(true, Ordering::Release);
    }
    Ok(())
}

#[tauri::command]
fn start_render(request: RenderRequest, app: AppHandle) -> Result<(), String> {
    if RENDER_BUSY
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err("Another render job is currently running. Wait for it to finish before starting a new one.".to_string());
    }
    RENDER_CANCEL.store(false, Ordering::Release);

    let root = find_workspace_root();
    ensure_ort_env_path(&root);

    let reg_path = root.join("models").join("models.toml");
    let cache_dir = root.join("models").join("cache");
    let registry = ModelRegistry::load_from_file(&reg_path).map_err(|e| {
        RENDER_BUSY.store(false, Ordering::Release);
        e.to_string()
    })?;

    let vfi_manifest = registry
        .vfi_models
        .into_iter()
        .find(|m| m.id == request.model_id)
        .ok_or_else(|| {
            RENDER_BUSY.store(false, Ordering::Release);
            format!("VFI model not found in registry: {}", request.model_id)
        })?;

    let model_path = cache_dir.join(&vfi_manifest.filename);
    let ncnn_model_dir = vfi_manifest
        .ncnn_dir
        .as_ref()
        .map(|d| cache_dir.join(d))
        .filter(|dir| dir.join("flownet.param").is_file() && dir.join("flownet.bin").is_file());

    if !model_path.is_file() && ncnn_model_dir.is_none() {
        RENDER_BUSY.store(false, Ordering::Release);
        return Err(format!(
            "Model weights not found at {}. Place or download the model in Models & Hardware first.",
            model_path.display()
        ));
    }

    let req_provider = parse_provider(&request.provider);
    if matches!(
        req_provider,
        ExecutionProviderKind::Cuda
            | ExecutionProviderKind::TensorRt
            | ExecutionProviderKind::DirectMl
            | ExecutionProviderKind::Cpu
    ) && !model_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("onnx"))
        .unwrap_or(false)
    {
        RENDER_BUSY.store(false, Ordering::Release);
        return Err(format!(
            "{} only ships Vulkan FP16 (ncnn) weights. Switch Inference Backend to Vulkan FP16, or select RIFE v4.26 for CUDA/TensorRT/DirectML/CPU.",
            vfi_manifest.name
        ));
    }

    let (sr_model_path, sr_scale, sr_tile_size, sr_tile_overlap, resolved_sr_id) =
        if let Some(sr_id) = request
            .sr_model_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let sr_manifest = registry
                .sr_models
                .into_iter()
                .find(|m| m.id == sr_id)
                .ok_or_else(|| {
                    RENDER_BUSY.store(false, Ordering::Release);
                    format!("SR model not found in registry: {sr_id}")
                })?;
            let sr_path = cache_dir.join(&sr_manifest.filename);
            if !sr_path.is_file() {
                RENDER_BUSY.store(false, Ordering::Release);
                return Err(format!(
                    "SR model weights not installed at {}. Download it in Models & Hardware first.",
                    sr_path.display()
                ));
            }
            (
                Some(sr_path),
                sr_manifest.scale,
                sr_manifest.default_tile_size,
                sr_manifest.tile_overlap,
                Some(sr_manifest.id),
            )
        } else {
            (None, 1, 512, 32, None)
        };

    let input_path = PathBuf::from(&request.input_path);
    let ffmpeg_bin = resolve_ffmpeg_bin();
    let ffprobe_bin = resolve_ffprobe_bin();
    let media = probe_media(&ffprobe_bin, &input_path).map_err(|e| {
        RENDER_BUSY.store(false, Ordering::Release);
        e.to_string()
    })?;
    let target_fps = media
        .r_frame_rate
        .resolve_safe_target(request.target_fps, request.safe_fps)
        .map_err(|e| {
            RENDER_BUSY.store(false, Ordering::Release);
            e.to_string()
        })?;

    let profile = match request.preset_id.as_deref() {
        Some(id) if id.starts_with("anime") => ContentProfile::Anime,
        Some(id) if id.starts_with("game3d") => ContentProfile::Game3d,
        _ => ContentProfile::Custom,
    };

    let config = JobConfig {
        input_path,
        output_path: PathBuf::from(&request.output_path),
        profile,
        pipeline_order: PipelineOrder::VfiOnly,
        target_fps,
        safe_fps: request.safe_fps,
        slow_motion_factor: request.slow_motion_factor,
        vfi_model_id: request.model_id,
        sr_model_id: resolved_sr_id,
        flow_scale: request.flow_scale,
        fp16: request.fp16,
        tta_ensemble: request.tta_ensemble,
        dedup: request.dedup,
        scene_detect: request.scene_detect,
        roi_mask: request.roi_mask,
        tile: TileConfig::default(),
        chunk: ChunkConfig {
            enabled: request.resume_enabled,
            frames_per_chunk: request.chunk_frames.max(30),
            keep_chunks_on_finish: false,
        },
        preserve_hdr: true,
        copy_audio_and_subtitles: request.audio_mode != AudioMode::Mute || request.keep_subtitles,
        ram_pool_budget_mb: request.ram_budget_mb.clamp(256, 4096),
        encoder: request.encoder,
        crf: request.crf,
        rate_control: request.rate_control,
        target_bitrate_mbps: request.target_bitrate_mbps,
        encode_preset: request.encode_preset,
        force_10bit: request.force_10bit,
        keep_alpha: request.keep_alpha,
        color_override: request.color_override,
        audio_mode: request.audio_mode,
        keep_subtitles: request.keep_subtitles,
        output_image_sequence: request.output_image_sequence,
        image_format: request.image_format,
        geometry: request.geometry,
        inference_threads: request.inference_threads,
        gpu_cpu_overlap: request.gpu_cpu_overlap,
    };

    let cancel_arc = Arc::new(AtomicBool::new(false));
    let opts = PipelineRunOptions {
        ffmpeg_bin,
        ffprobe_bin,
        model_path,
        ncnn_model_dir,
        padding_multiple: vfi_manifest.padding_multiple as usize,
        provider: req_provider,
        hw_decode: None,
        sr_model_path,
        sr_scale,
        sr_tile_size,
        sr_tile_overlap,
        cancel_flag: Some(Arc::clone(&cancel_arc)),
    };

    let job_id = request.job_id;
    let model_id_hdr = config.vfi_model_id.clone();
    let sr_id_hdr = config
        .sr_model_id
        .clone()
        .unwrap_or_else(|| "none".to_string());
    let provider_hdr = request.provider.clone();
    let input_hdr = config.input_path.to_string_lossy().to_string();
    let output_hdr = config.output_path.to_string_lossy().to_string();
    let target_fps_hdr = config.target_fps.ffmpeg_string();
    let safe_fps_hdr = config.safe_fps;
    let encoder_hdr = config.encoder.clone();
    let rc_hdr = format!("{:?}", config.rate_control);
    let crf_hdr = config.crf;
    let bitrate_hdr = config.target_bitrate_mbps;
    let flow_hdr = config.flow_scale;
    let fp16_hdr = config.fp16;
    let tta_hdr = config.tta_ensemble;
    let ram_hdr = config.ram_pool_budget_mb;
    let overlap_hdr = config.gpu_cpu_overlap;

    thread::spawn(move || {
        let app_tel = app.clone();
        let job_tel = job_id.clone();
        let cancel_for_tel = Arc::clone(&cancel_arc);

        let (log_path_str, log_file_opt) = match create_job_log_file(&config.input_path) {
            Ok((p, mut f)) => {
                let (_, full_utc, short_time) = format_utc_now();
                let header = format!(
                    "=== Motiq Interpolation Log ===\nStarted: {full_utc}\nJob ID: {job_id}\nInput: {input_hdr}\nOutput: {output_hdr}\nModel: {model_id_hdr} | SR: {sr_id_hdr} | Requested Backend: {provider_hdr}\nTarget FPS: {target_fps_hdr} (safe_fps={safe_fps_hdr}) | Flow Scale: {flow_hdr:.2} | FP16: {fp16_hdr} | TTA: {tta_hdr} | Overlap: {overlap_hdr} | RAM Pool: {ram_hdr} MB\nEncoder: {encoder_hdr} | Rate Control: {rc_hdr} | CRF: {crf_hdr} | Bitrate: {bitrate_hdr:.1} Mbps\n===============================\n"
                );
                let _ = f.write_all(header.as_bytes());
                let _ = f.flush();
                let p_str = p.to_string_lossy().to_string();
                let _ = app.emit(
                    "motiq://log",
                    LogEventPayload {
                        job_id: job_id.clone(),
                        log_path: p_str.clone(),
                        time: short_time,
                        elapsed_ms: 0,
                        level: "info".to_string(),
                        stage: "session".to_string(),
                        message: format!("Log file: {p_str}"),
                    },
                );
                (p_str, Some(f))
            }
            Err(err) => {
                let (_, _, short_time) = format_utc_now();
                let _ = app.emit(
                    "motiq://log",
                    LogEventPayload {
                        job_id: job_id.clone(),
                        log_path: String::new(),
                        time: short_time,
                        elapsed_ms: 0,
                        level: "warn".to_string(),
                        stage: "session".to_string(),
                        message: format!("Could not create log file on disk: {err}"),
                    },
                );
                (String::new(), None)
            }
        };

        let app_log = app.clone();
        let job_log = job_id.clone();
        let log_path_for_cb = log_path_str.clone();
        let app_ckpt = app.clone();
        let job_ckpt = job_id.clone();
        let log_path_for_ckpt = log_path_str.clone();
        let log_file_shared = Arc::new(std::sync::Mutex::new(log_file_opt));
        let log_file_for_log = Arc::clone(&log_file_shared);
        let log_file_for_ckpt = Arc::clone(&log_file_shared);

        // Bridge global RENDER_CANCEL atomic into per-job cancel_arc via a lightweight watcher
        // plus telemetry callback check.
        let cancel_watcher = Arc::clone(&cancel_arc);
        let done_flag = Arc::new(AtomicBool::new(false));
        let done_watcher = Arc::clone(&done_flag);
        thread::spawn(move || {
            while !done_watcher.load(Ordering::Relaxed) {
                if RENDER_CANCEL.load(Ordering::Acquire) {
                    cancel_watcher.store(true, Ordering::Release);
                    break;
                }
                thread::sleep(std::time::Duration::from_millis(50));
            }
        });

        let res = run_vfi_pipeline_with_hooks(
            &config,
            &opts,
            move |snapshot| {
                if RENDER_CANCEL.load(Ordering::Acquire) {
                    cancel_for_tel.store(true, Ordering::Release);
                }
                let _ = app_tel.emit(
                    "motiq://telemetry",
                    TelemetryEvent {
                        job_id: job_tel.clone(),
                        snapshot: snapshot.clone(),
                    },
                );
            },
            move |entry| {
                let (_, full_utc, short_time) = format_utc_now();
                let level_str = match entry.level {
                    PipelineLogLevel::Info => "info",
                    PipelineLogLevel::Warn => "warn",
                    PipelineLogLevel::Error => "error",
                };
                if let Ok(mut guard) = log_file_for_log.lock() {
                    if let Some(f) = guard.as_mut() {
                        let line = format!(
                            "[{full_utc}] [+{:.3}s] [{}] [{}] {}\n",
                            entry.elapsed_ms as f64 / 1000.0,
                            level_str.to_ascii_uppercase(),
                            entry.stage,
                            entry.message
                        );
                        let _ = f.write_all(line.as_bytes());
                        let _ = f.flush();
                    }
                }
                let _ = app_log.emit(
                    "motiq://log",
                    LogEventPayload {
                        job_id: job_log.clone(),
                        log_path: log_path_for_cb.clone(),
                        time: short_time,
                        elapsed_ms: entry.elapsed_ms,
                        level: level_str.to_string(),
                        stage: entry.stage.clone(),
                        message: entry.message.clone(),
                    },
                );
            },
            move |ckpt| {
                let _ = app_ckpt.emit(
                    "motiq://checkpoint",
                    CheckpointEventPayload {
                        job_id: job_ckpt.clone(),
                        job_key: ckpt.job_key.clone(),
                        completed_chunks: ckpt.completed_chunks,
                        total_chunks_est: ckpt.total_chunks_est,
                        cached_bytes: ckpt.cached_bytes,
                        cleared: ckpt.cleared,
                    },
                );
                if !ckpt.cleared && ckpt.completed_chunks > 0 {
                    let (_, full_utc, short_time) = format_utc_now();
                    let tot = ckpt
                        .total_chunks_est
                        .map(|n| n.to_string())
                        .unwrap_or_else(|| "?".to_string());
                    let msg = format!(
                        "Saved chunk {}/{} (key={}, cache={:.1} MB, 48h TTL).",
                        ckpt.completed_chunks,
                        tot,
                        ckpt.job_key,
                        ckpt.cached_bytes as f64 / (1024.0 * 1024.0)
                    );
                    if let Ok(mut guard) = log_file_for_ckpt.lock() {
                        if let Some(f) = guard.as_mut() {
                            let line = format!("[{full_utc}] [INFO] [checkpoint] {msg}\n");
                            let _ = f.write_all(line.as_bytes());
                            let _ = f.flush();
                        }
                    }
                    let _ = app_ckpt.emit(
                        "motiq://log",
                        LogEventPayload {
                            job_id: job_ckpt.clone(),
                            log_path: log_path_for_ckpt.clone(),
                            time: short_time,
                            elapsed_ms: 0,
                            level: "info".to_string(),
                            stage: "checkpoint".to_string(),
                            message: msg,
                        },
                    );
                }
            },
        );

        done_flag.store(true, Ordering::Release);
        RENDER_CANCEL.store(false, Ordering::Release);
        RENDER_BUSY.store(false, Ordering::Release);
        match res {
            Ok(summary) => {
                let _ = app.emit("motiq://job-finished", JobFinishedEvent { job_id, summary });
            }
            Err(PipelineError::Cancelled) => {
                let _ = app.emit("motiq://job-cancelled", JobCancelledEvent { job_id });
            }
            Err(err) => {
                let _ = app.emit(
                    "motiq://job-error",
                    JobErrorEvent {
                        job_id,
                        message: err.to_string(),
                    },
                );
            }
        }
    });

    Ok(())
}

#[tauri::command]
fn run_model_benchmark(
    model_id: String,
    width: usize,
    height: usize,
    iters: usize,
    provider: String,
) -> Result<BenchReport, String> {
    let root = find_workspace_root();
    ensure_ort_env_path(&root);
    let reg = ModelRegistry::load_from_file(&root.join("models").join("models.toml"))
        .map_err(|e| e.to_string())?;
    let manifest = reg
        .vfi_models
        .into_iter()
        .find(|m| m.id == model_id)
        .ok_or_else(|| format!("Model not found: {model_id}"))?;
    let path = manifest
        .ncnn_dir
        .as_ref()
        .map(|d| root.join("models").join("cache").join(d))
        .filter(|dir| dir.join("flownet.param").is_file() && dir.join("flownet.bin").is_file())
        .unwrap_or_else(|| root.join("models").join("cache").join(&manifest.filename));
    benchmark_vfi_onnx(&path, parse_provider(&provider), width, height, iters)
        .map_err(|e| e.to_string())
}

#[tauri::command]
fn download_model(model_id: String) -> Result<String, String> {
    let root = find_workspace_root();
    let reg_path = root.join("models").join("models.toml");
    let cache_dir = root.join("models").join("cache");
    std::fs::create_dir_all(&cache_dir).map_err(|e| e.to_string())?;
    let registry = ModelRegistry::load_from_file(&reg_path).map_err(|e| e.to_string())?;

    let (filename, url, expected_sha) = if let Some(v) =
        registry.vfi_models.into_iter().find(|m| m.id == model_id)
    {
        (v.filename, v.download_url, v.sha256)
    } else if let Some(s) = registry.sr_models.into_iter().find(|m| m.id == model_id) {
        (s.filename, s.download_url, s.sha256)
    } else {
        return Err(format!("Model not found in registry: {model_id}"));
    };

    if !url.starts_with("https://") || !filename.to_ascii_lowercase().ends_with(".onnx") {
        return Err(
            "Automatic download is supported for direct HTTPS .onnx model files. Place ncnn folders in models/cache."
                .to_string(),
        );
    }

    let dest = cache_dir.join(&filename);
    if let Some(parent) = dest.parent() {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    let tmp = dest.with_extension("onnx.part");
    let tmp_str = tmp.to_string_lossy().to_string();

    let status = silent_command("curl.exe")
        .args(["-L", "--fail", "--silent", "--show-error", "-o", &tmp_str, &url])
        .output()
        .map_err(|e| format!("failed to run curl.exe: {e}"))?;
    if !status.status.success() {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!(
            "Download failed: {}",
            String::from_utf8_lossy(&status.stderr).trim()
        ));
    }

    let expected_trim = expected_sha.trim().to_ascii_lowercase();
    if !expected_trim.is_empty() {
        let hash_cmd = format!(
            "(Get-FileHash -Algorithm SHA256 -LiteralPath '{}').Hash.ToLower()",
            tmp_str.replace('\'', "''")
        );
        let hash_out = silent_command("powershell")
            .args(["-NoProfile", "-Command", &hash_cmd])
            .output()
            .map_err(|e| {
                let _ = std::fs::remove_file(&tmp);
                format!("failed to verify SHA256: {e}")
            })?;
        let actual = String::from_utf8_lossy(&hash_out.stdout)
            .trim()
            .to_ascii_lowercase();
        if actual != expected_trim {
            let _ = std::fs::remove_file(&tmp);
            return Err(format!(
                "SHA256 mismatch: expected {expected_trim}, got {actual}"
            ));
        }
    }

    std::fs::rename(&tmp, &dest).or_else(|_| {
        let res = std::fs::copy(&tmp, &dest).map(|_| ());
        let _ = std::fs::remove_file(&tmp);
        res
    }).map_err(|e| e.to_string())?;

    Ok(dest.to_string_lossy().to_string())
}

fn normalize_windows_path_string(raw: &Path) -> String {
    let resolved = std::fs::canonicalize(raw).unwrap_or_else(|_| raw.to_path_buf());
    let text = resolved.to_string_lossy().to_string();
    let stripped = if let Some(rest) = text.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{rest}")
    } else if let Some(rest) = text.strip_prefix(r"\\?\") {
        rest.to_string()
    } else {
        text
    };
    stripped.replace('/', "\\")
}

/// Formats an argument string for `explorer.exe` using raw quoting so paths containing
/// spaces, `[brackets]`, or commas select the exact file instead of falling back to Documents.
fn build_explorer_raw_arg(path: &Path, is_dir: bool) -> String {
    let clean = normalize_windows_path_string(path);
    if is_dir {
        format!("\"{clean}\"")
    } else {
        format!("/select,\"{clean}\"")
    }
}

fn spawn_explorer(path: &Path, is_dir: bool) -> Result<(), String> {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        let raw = build_explorer_raw_arg(path, is_dir);
        Command::new("explorer.exe")
            .raw_arg(raw)
            .spawn()
            .map_err(|e| format!("failed to open Explorer: {e}"))?;
        Ok(())
    }
    #[cfg(not(windows))]
    {
        let _ = is_dir;
        Command::new("explorer.exe")
            .arg(path)
            .spawn()
            .map_err(|e| format!("failed to open Explorer: {e}"))?;
        Ok(())
    }
}

#[tauri::command]
fn reveal_in_explorer(path: String) -> Result<(), String> {
    let target = PathBuf::from(&path);
    if !target.exists() {
        return Err(format!("Path does not exist: {}", target.display()));
    }
    spawn_explorer(&target, target.is_dir())
}

const APP_VERSION: &str = env!("CARGO_PKG_VERSION");
const GITHUB_RELEASES_API: &str = "https://api.github.com/repos/EmFaisal-code/Motiq/releases/latest";
const GITHUB_RELEASES_PAGE: &str = "https://github.com/EmFaisal-code/Motiq/releases";

#[derive(Serialize, Clone, Debug)]
#[serde(rename_all = "camelCase")]
struct UpdateCheckResult {
    current_version: String,
    latest_version: String,
    update_available: bool,
    no_releases_yet: bool,
    release_name: String,
    release_notes: String,
    release_url: String,
    installer_url: Option<String>,
    portable_url: Option<String>,
    published_at: Option<String>,
}

fn parse_semver_tuple(raw: &str) -> Option<(u64, u64, u64)> {
    let trimmed = raw.trim().trim_start_matches(['v', 'V']);
    let core = trimmed.split(['-', '+']).next()?.trim();
    let mut parts = core.split('.');
    let major = parts.next()?.parse::<u64>().ok()?;
    let minor = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    let patch = parts.next().unwrap_or("0").parse::<u64>().ok()?;
    Some((major, minor, patch))
}

fn is_newer_version(current: &str, latest: &str) -> bool {
    match (parse_semver_tuple(current), parse_semver_tuple(latest)) {
        (Some(cur), Some(lat)) => lat > cur,
        _ => false,
    }
}

fn parse_github_release_payload(body: &str, current_version: &str) -> Result<UpdateCheckResult, String> {
    let json: serde_json::Value =
        serde_json::from_str(body).map_err(|e| format!("Invalid GitHub release payload: {e}"))?;
    let tag = json
        .get("tag_name")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();
    if tag.is_empty() {
        return Err("GitHub release is missing tag_name.".to_string());
    }
    let latest_clean = tag.trim_start_matches(['v', 'V']).to_string();
    let release_name = json
        .get("name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(tag)
        .to_string();
    let release_notes = json
        .get("body")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let release_url = json
        .get("html_url")
        .and_then(|v| v.as_str())
        .filter(|s| s.starts_with("https://github.com/"))
        .unwrap_or(GITHUB_RELEASES_PAGE)
        .to_string();
    let published_at = json
        .get("published_at")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string());

    let mut installer_url: Option<String> = None;
    let mut portable_url: Option<String> = None;
    if let Some(assets) = json.get("assets").and_then(|v| v.as_array()) {
        for asset in assets {
            let name = asset
                .get("name")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .to_ascii_lowercase();
            let dl = asset
                .get("browser_download_url")
                .and_then(|v| v.as_str())
                .filter(|u| u.starts_with("https://github.com/"))
                .map(|s| s.to_string());
            let Some(url) = dl else { continue };
            if name.ends_with(".exe") && (name.contains("setup") || installer_url.is_none()) {
                installer_url = Some(url);
            } else if name.ends_with(".zip") && portable_url.is_none() {
                portable_url = Some(url);
            }
        }
    }

    Ok(UpdateCheckResult {
        current_version: current_version.to_string(),
        update_available: is_newer_version(current_version, &latest_clean),
        latest_version: latest_clean,
        no_releases_yet: false,
        release_name,
        release_notes,
        release_url,
        installer_url,
        portable_url,
        published_at,
    })
}

#[tauri::command]
fn get_app_version() -> String {
    APP_VERSION.to_string()
}

#[tauri::command]
async fn check_app_update() -> Result<UpdateCheckResult, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let user_agent = format!("Motiq/{APP_VERSION}");
        let output = silent_command("curl.exe")
            .args([
                "-L",
                "--silent",
                "--show-error",
                "--max-time",
                "8",
                "-w",
                "\n%{http_code}",
                "-H",
                "Accept: application/vnd.github+json",
                "-H",
                &format!("User-Agent: {user_agent}"),
                GITHUB_RELEASES_API,
            ])
            .output()
            .map_err(|e| format!("Failed to reach update server: {e}"))?;

        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr).trim().to_string();
            return Err(if err.is_empty() {
                "Unable to reach GitHub Releases (offline or network blocked).".to_string()
            } else {
                format!("Update check failed: {err}")
            });
        }

        let raw = String::from_utf8_lossy(&output.stdout);
        let (body, code_str) = raw
            .rsplit_once('\n')
            .map(|(b, c)| (b.trim(), c.trim()))
            .unwrap_or((raw.trim(), ""));
        let status_code = code_str.parse::<u16>().unwrap_or(0);

        if status_code == 404 {
            return Ok(UpdateCheckResult {
                current_version: APP_VERSION.to_string(),
                latest_version: APP_VERSION.to_string(),
                update_available: false,
                no_releases_yet: true,
                release_name: String::new(),
                release_notes: String::new(),
                release_url: GITHUB_RELEASES_PAGE.to_string(),
                installer_url: None,
                portable_url: None,
                published_at: None,
            });
        }
        if status_code == 403 {
            return Err(
                "GitHub API rate limit reached. Open the Releases page to check manually."
                    .to_string(),
            );
        }
        if status_code != 200 {
            return Err(format!(
                "Update server returned HTTP {status_code}. Check your connection or try later."
            ));
        }

        parse_github_release_payload(body, APP_VERSION)
    })
    .await
    .map_err(|e| format!("Update check task failed: {e}"))?
}

fn is_allowed_external_url(url: &str) -> bool {
    let trimmed = url.trim();
    if trimmed.is_empty()
        || trimmed.contains(['"', '\'', '&', '|', ';', '<', '>', '\r', '\n', ' '])
    {
        return false;
    }
    trimmed.starts_with("https://github.com/EmFaisal-code/Motiq")
        || trimmed.starts_with("https://objects.githubusercontent.com/")
        || trimmed == "https://www.tiktok.com/@em.n.ef"
        || trimmed == "https://sociabuzz.com/emef/tribe"
}

#[tauri::command]
fn open_external_url(url: String) -> Result<(), String> {
    let trimmed = url.trim();
    if !is_allowed_external_url(trimmed) {
        return Err("Refused to open untrusted external URL.".to_string());
    }
    #[cfg(target_os = "windows")]
    {
        silent_command("rundll32.exe")
            .args(["url.dll,FileProtocolHandler", trimmed])
            .spawn()
            .map_err(|e| format!("Failed to open browser: {e}"))?;
        Ok(())
    }
    #[cfg(not(target_os = "windows"))]
    {
        let _ = trimmed;
        Err("Opening external URLs is currently supported on Windows.".to_string())
    }
}

#[tauri::command]
fn open_models_folder() -> Result<String, String> {
    let dir = find_workspace_root().join("models").join("cache");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    spawn_explorer(&dir, true)?;
    Ok(dir.to_string_lossy().to_string())
}

#[tauri::command]
fn open_logs_folder() -> Result<String, String> {
    let dir = logs_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    spawn_explorer(&dir, true)?;
    Ok(dir.to_string_lossy().to_string())
}

#[tauri::command]
fn open_cache_folder() -> Result<String, String> {
    let dir = default_checkpoint_cache_dir();
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    spawn_explorer(&dir, true)?;
    Ok(dir.to_string_lossy().to_string())
}

#[tauri::command]
async fn get_resume_cache_info() -> Result<ResumeCacheInfoPayload, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let dir = default_checkpoint_cache_dir();
        let _ = prune_expired_checkpoints(&dir, CHECKPOINT_MAX_AGE_SECS);
        let info = inspect_resume_cache(&dir);
        ResumeCacheInfoPayload {
            cache_dir: info.cache_dir,
            total_bytes: info.total_bytes,
            job_count: info.job_count,
            max_age_hours: info.max_age_hours,
        }
    })
    .await
    .map_err(|e| format!("Failed to inspect resume cache: {e}"))
}

#[tauri::command]
async fn clear_resume_cache() -> Result<ClearCacheResultPayload, String> {
    tauri::async_runtime::spawn_blocking(|| {
        let dir = default_checkpoint_cache_dir();
        let res = clear_all_checkpoints(&dir);
        ClearCacheResultPayload {
            freed_bytes: res.freed_bytes,
            removed_jobs: res.removed_jobs,
        }
    })
    .await
    .map_err(|e| format!("Failed to clear resume cache: {e}"))
}

#[tauri::command]
fn delete_job_checkpoint(job_key: String) -> u64 {
    let dir = default_checkpoint_cache_dir();
    remove_job_checkpoint(&dir, &job_key)
}

#[tauri::command]
fn list_log_files() -> Result<Vec<LogFileInfo>, String> {
    let dir = logs_dir();
    if !dir.is_dir() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::new();
    for item in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
        let item = item.map_err(|e| e.to_string())?;
        let path = item.path();
        if !path.is_file() {
            continue;
        }
        let is_log = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("log"))
            .unwrap_or(false);
        if !is_log {
            continue;
        }
        let meta = item.metadata().map_err(|e| e.to_string())?;
        let modified_epoch_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        entries.push(LogFileInfo {
            name: item.file_name().to_string_lossy().to_string(),
            path: path.to_string_lossy().to_string(),
            size_bytes: meta.len(),
            modified_epoch_ms,
        });
    }
    entries.sort_by(|a, b| b.modified_epoch_ms.cmp(&a.modified_epoch_ms));
    entries.truncate(50);
    Ok(entries)
}

#[tauri::command]
fn read_log_file(path: String) -> Result<String, String> {
    let base = logs_dir();
    if !base.is_dir() {
        return Err("Logs directory does not exist yet.".to_string());
    }
    let canon_base = std::fs::canonicalize(&base).map_err(|e| e.to_string())?;
    let canon_target = std::fs::canonicalize(&path).map_err(|e| e.to_string())?;
    if !canon_target.starts_with(&canon_base) {
        return Err("Access denied: log file is outside Motiq logs directory.".to_string());
    }
    let bytes = std::fs::read(&canon_target).map_err(|e| e.to_string())?;
    const MAX_BYTES: usize = 512 * 1024;
    if bytes.len() > MAX_BYTES {
        let slice = &bytes[bytes.len() - MAX_BYTES..];
        let text = String::from_utf8_lossy(slice);
        Ok(format!("... (showing last 512 KB)\n{text}"))
    } else {
        Ok(String::from_utf8_lossy(&bytes).to_string())
    }
}

#[tauri::command]
fn trim_video_clip(
    input_path: String,
    output_path: String,
    start_sec: f64,
    end_sec: f64,
) -> Result<String, String> {
    let start = start_sec.max(0.0);
    if !end_sec.is_finite() || end_sec <= start {
        return Err("End time must be greater than start time.".to_string());
    }
    let out = resolve_unique_output_path(Path::new(&output_path), false);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let ext = out
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let start_arg = format!("{start:.3}");
    let end_arg = format!("{end_sec:.3}");
    let mut cmd = silent_command(&resolve_ffmpeg_bin());
    cmd.args([
        "-y",
        "-v",
        "error",
        "-ss",
        &start_arg,
        "-to",
        &end_arg,
        "-i",
        &input_path,
        "-c",
        "copy",
        "-avoid_negative_ts",
        "make_zero",
    ]);
    if ext == "mp4" || ext == "mov" {
        cmd.args(["-movflags", "+faststart"]);
    }
    cmd.arg(&out);

    let output = cmd.output().map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    Ok(out.to_string_lossy().to_string())
}

#[tauri::command]
fn remux_media_container(
    input_path: String,
    output_path: String,
    audio_mode: String,
) -> Result<String, String> {
    let media = probe_media(&resolve_ffprobe_bin(), Path::new(&input_path)).map_err(|e| e.to_string())?;
    let out = resolve_unique_output_path(Path::new(&output_path), false);
    if let Some(parent) = out.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let ext = out
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    let is_mp4_mov = ext == "mp4" || ext == "mov";
    let is_mkv = ext == "mkv";

    let mut cmd = silent_command(&resolve_ffmpeg_bin());
    cmd.args(["-y", "-v", "error", "-i", &input_path, "-map", "0:v:0", "-c:v", "copy"]);

    match audio_mode.as_str() {
        "mute" => {}
        "encode_aac" => {
            cmd.args(["-map", "0:a?", "-c:a", "aac", "-b:a", "192k"]);
        }
        _ => {
            cmd.args(["-map", "0:a?", "-c:a", "copy"]);
        }
    }
    if is_mkv {
        cmd.args(["-map", "0:s?", "-map", "0:t?", "-c:s", "copy"]);
    }
    if is_mp4_mov {
        if media.codec_name.eq_ignore_ascii_case("hevc")
            || media.codec_name.eq_ignore_ascii_case("h265")
        {
            cmd.args(["-tag:v", "hvc1"]);
        }
        cmd.args(["-movflags", "+faststart"]);
    }
    cmd.arg(&out);

    let output = cmd.output().map_err(|e| e.to_string())?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    Ok(out.to_string_lossy().to_string())
}

#[tauri::command]
fn generate_synthetic_clips() -> Result<Vec<SyntheticClipInfo>, String> {
    let root = find_workspace_root();
    let out_dir = root.join("test_output").join("clips");
    generate_test_suite(&resolve_ffmpeg_bin(), &out_dir).map_err(|e| e.to_string())
}

#[tauri::command]
fn extract_image_sequence(
    input_path: String,
    out_dir: String,
    format: String,
) -> Result<String, String> {
    let ext = match format.to_ascii_lowercase().as_str() {
        "jpg" | "jpeg" => "jpg",
        _ => "png",
    };
    std::fs::create_dir_all(&out_dir).map_err(|e| e.to_string())?;
    let pattern = PathBuf::from(&out_dir).join(format!("frame_%06d.{ext}"));
    let pattern_str = pattern.to_string_lossy().to_string();

    let output = silent_command(&resolve_ffmpeg_bin())
        .args(["-y", "-v", "error", "-i", &input_path, &pattern_str])
        .output()
        .map_err(|e| e.to_string())?;

    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    Ok(out_dir)
}

#[tauri::command]
fn convert_video_to_gif(
    input_path: String,
    output_path: String,
    fps: u32,
    width: u32,
) -> Result<String, String> {
    let clamped_fps = fps.clamp(5, 50);
    let clamped_w = width.clamp(160, 1280);
    let vf = format!(
        "fps={clamped_fps},scale={clamped_w}:-1:flags=lanczos,split[s0][s1];[s0]palettegen[p];[s1][p]paletteuse"
    );

    let output = silent_command(&resolve_ffmpeg_bin())
        .args([
            "-y",
            "-v",
            "error",
            "-i",
            &input_path,
            "-vf",
            &vf,
            &output_path,
        ])
        .output()
        .map_err(|e| e.to_string())?;

    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).trim().to_string());
    }
    Ok(output_path)
}

#[tauri::command]
async fn prepare_cutter_media(
    source_path: String,
    preview_quality: String,
    window_center_sec: Option<f64>,
    app: AppHandle,
) -> Result<cutter::CutterMediaPayload, String> {
    let emitter = std::sync::Arc::new(move |ev: cutter::CutterProgressEvent| {
        let _ = app.emit("motiq://cutter-progress", ev);
    });
    tauri::async_runtime::spawn_blocking(move || {
        cutter::prepare_cutter_media(&source_path, &preview_quality, window_center_sec, emitter)
    })
    .await
    .map_err(|e| format!("proxy task failed: {e}"))?
}

#[tauri::command]
fn cancel_cutter_prepare() {
    cutter::cancel_prepare();
}

#[tauri::command]
async fn inspect_cutter_ae_cache(
    source_path: String,
    quality: String,
) -> Result<cutter::AeCacheSessionPayload, String> {
    tauri::async_runtime::spawn_blocking(move || cutter::inspect_ae_cache(&source_path, &quality))
        .await
        .map_err(|e| format!("AE cache inspect failed: {e}"))?
}

#[tauri::command]
async fn start_cutter_ae_cache(
    source_path: String,
    quality: String,
    priority_chunk: u32,
    app: AppHandle,
) -> Result<cutter::AeCacheSessionPayload, String> {
    let emitter = std::sync::Arc::new(move |ev: cutter::AeCacheChunkEvent| {
        let _ = app.emit("motiq://cutter-ae-chunk", ev);
    });
    tauri::async_runtime::spawn_blocking(move || {
        cutter::start_ae_cache(&source_path, &quality, priority_chunk, emitter)
    })
    .await
    .map_err(|e| format!("AE cache start failed: {e}"))?
}

#[tauri::command]
fn set_cutter_ae_priority(chunk_index: u32) {
    cutter::set_ae_priority_chunk(chunk_index);
}

#[tauri::command]
fn stop_cutter_ae_cache() {
    cutter::stop_ae_cache();
}

#[tauri::command]
fn mpv_status() -> mpv_player::MpvAvailableInfo {
    mpv_player::probe_mpv_available(&find_workspace_root())
}

#[tauri::command]
async fn mpv_load_file(
    source_path: String,
    bounds: mpv_player::MpvBounds,
    muted: bool,
    app: AppHandle,
) -> Result<mpv_player::MpvLoadedPayload, String> {
    let root = find_workspace_root();
    tauri::async_runtime::spawn_blocking(move || {
        mpv_player::load_file(&app, &root, &source_path, bounds, muted)
    })
    .await
    .map_err(|e| format!("mpv load task failed: {e}"))?
}

#[tauri::command]
fn mpv_set_bounds(bounds: mpv_player::MpvBounds, app: AppHandle) -> Result<(), String> {
    mpv_player::set_bounds(&app, bounds)
}

#[tauri::command]
fn mpv_command(
    action: String,
    value: Option<f64>,
    flag: Option<bool>,
    app: AppHandle,
) -> Result<(), String> {
    mpv_player::run_command(&app, &action, value, flag)
}

#[tauri::command]
async fn export_cutter_clip(
    request: cutter::CutterExportRequest,
) -> Result<cutter::CutterExportResult, String> {
    tauri::async_runtime::spawn_blocking(move || cutter::export_cutter_clip(request))
        .await
        .map_err(|e| format!("clip export task failed: {e}"))?
}

#[tauri::command]
async fn get_proxy_cache_info() -> Result<cutter::ProxyCacheInfo, String> {
    tauri::async_runtime::spawn_blocking(cutter::inspect_proxy_cache)
        .await
        .map_err(|e| format!("Failed to inspect proxy cache: {e}"))
}

#[tauri::command]
async fn clear_proxy_cache() -> Result<u64, String> {
    tauri::async_runtime::spawn_blocking(cutter::clear_proxy_cache)
        .await
        .map_err(|e| format!("Failed to clear proxy cache: {e}"))
}

#[tauri::command]
async fn scan_detect_frames(
    app: AppHandle,
    request: detect_frame::DetectScanRequest,
) -> Result<detect_frame::DetectScanResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        detect_frame::scan_detect_frames(request, |ev| {
            let _ = app.emit("motiq://detect-progress", ev);
        })
    })
    .await
    .map_err(|e| format!("detect frame scan task failed: {e}"))?
}

#[tauri::command]
fn cancel_detect_scan() {
    detect_frame::cancel_scan();
}

#[tauri::command]
fn cancel_detect_export() {
    detect_frame::cancel_export();
}

#[tauri::command]
async fn reanalyze_detect_roi(
    request: detect_frame::DetectRoiRequest,
) -> Result<detect_frame::DetectRoiResult, String> {
    tauri::async_runtime::spawn_blocking(move || detect_frame::reanalyze_detect_roi(request))
        .await
        .map_err(|e| format!("ROI analysis task failed: {e}"))?
}

#[tauri::command]
async fn ensure_detect_preview_frame(
    session_id: String,
    frame_index: u32,
) -> Result<(), String> {
    tauri::async_runtime::spawn_blocking(move || {
        detect_frame::ensure_preview_frame(&session_id, frame_index)
    })
    .await
    .map_err(|e| format!("preview frame extraction failed: {e}"))?
}

#[tauri::command]
async fn export_detect_cleaned_video(
    app: AppHandle,
    request: detect_frame::DetectExportRequest,
) -> Result<detect_frame::DetectExportResult, String> {
    let root = find_workspace_root();
    tauri::async_runtime::spawn_blocking(move || {
        detect_frame::export_cleaned_video(&root, request, |ev| {
            let _ = app.emit("motiq://detect-export-progress", ev);
        })
    })
    .await
    .map_err(|e| format!("detect frame export failed: {e}"))?
}

#[tauri::command]
async fn scan_video_scenes(
    app: AppHandle,
    request: scene_split::SceneScanRequest,
) -> Result<scene_split::SceneScanResult, String> {
    let app_prog = app.clone();
    let app_live = app.clone();
    tauri::async_runtime::spawn_blocking(move || {
        scene_split::scan_video_scenes(
            request,
            move |ev| {
                let _ = app_prog.emit("motiq://scene-scan-progress", ev);
            },
            move |chunk| {
                let _ = app_live.emit("motiq://scene-live-chunk", chunk);
            },
        )
    })
    .await
    .map_err(|e| format!("scene scan task failed: {e}"))?
}

#[tauri::command]
fn cancel_scene_scan() {
    scene_split::cancel_scan();
}

#[tauri::command]
fn stop_scene_scan_keep() {
    scene_split::stop_scan_keep();
}

#[tauri::command]
async fn ensure_scene_frames(
    session_id: String,
    frame_indices: Vec<u32>,
) -> Result<Vec<u32>, String> {
    tauri::async_runtime::spawn_blocking(move || {
        scene_split::ensure_scene_frames(&session_id, frame_indices)
    })
    .await
    .map_err(|e| format!("scene frame preview task failed: {e}"))?
}

#[tauri::command]
async fn refine_scene_gops(
    session_id: String,
    items: Vec<scene_split::SceneRefineItem>,
) -> Result<scene_split::RefinedGopMetrics, String> {
    tauri::async_runtime::spawn_blocking(move || scene_split::refine_scene_gops(&session_id, items))
        .await
        .map_err(|e| format!("scene GOP refinement task failed: {e}"))?
}

#[tauri::command]
async fn prepare_scene_preview_clip(
    session_id: String,
    start_frame: u32,
    end_frame: u32,
) -> Result<String, String> {
    tauri::async_runtime::spawn_blocking(move || {
        scene_split::prepare_scene_preview_clip(&session_id, start_frame, end_frame)
    })
    .await
    .map_err(|e| format!("scene preview clip task failed: {e}"))?
}

#[tauri::command]
fn resolve_scene_time_range(
    session_id: String,
    start_frame: u32,
    end_frame: u32,
) -> Result<(f64, f64), String> {
    scene_split::resolve_scene_time_range(&session_id, start_frame, end_frame)
}

#[tauri::command]
async fn export_selected_scenes(
    app: AppHandle,
    request: scene_split::SceneExportRequest,
) -> Result<scene_split::SceneExportResult, String> {
    tauri::async_runtime::spawn_blocking(move || {
        scene_split::export_selected_scenes(request, |ev| {
            let _ = app.emit("motiq://scene-export-progress", ev);
        })
    })
    .await
    .map_err(|e| format!("scene export task failed: {e}"))?
}

#[tauri::command]
fn cancel_scene_export() {
    scene_split::cancel_export();
}

fn main() {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,wgpu_hal=off")),
        )
        .init();

    let root = find_workspace_root();
    ensure_ort_env_path(&root);
    // Auto-clean abandoned chunk checkpoint & proxy preview caches on a background thread
    // so startup and UI rendering never stall on large cache folders.
    std::thread::spawn(|| {
        let _ = prune_expired_checkpoints(&default_checkpoint_cache_dir(), CHECKPOINT_MAX_AGE_SECS);
        let _ = cutter::prune_expired_proxies();
    });

    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .invoke_handler(tauri::generate_handler![
            probe_hardware,
            get_presets,
            get_models,
            inspect_media,
            get_unique_output_path,
            extract_preview_frame,
            start_render,
            cancel_render,
            run_model_benchmark,
            download_model,
            get_app_version,
            check_app_update,
            open_external_url,
            reveal_in_explorer,
            open_models_folder,
            open_logs_folder,
            open_cache_folder,
            get_resume_cache_info,
            clear_resume_cache,
            delete_job_checkpoint,
            list_log_files,
            read_log_file,
            trim_video_clip,
            remux_media_container,
            generate_synthetic_clips,
            extract_image_sequence,
            convert_video_to_gif,
            prepare_cutter_media,
            cancel_cutter_prepare,
            inspect_cutter_ae_cache,
            start_cutter_ae_cache,
            set_cutter_ae_priority,
            stop_cutter_ae_cache,
            mpv_status,
            mpv_load_file,
            mpv_set_bounds,
            mpv_command,
            export_cutter_clip,
            get_proxy_cache_info,
            clear_proxy_cache,
            scan_detect_frames,
            reanalyze_detect_roi,
            cancel_detect_scan,
            cancel_detect_export,
            ensure_detect_preview_frame,
            export_detect_cleaned_video,
            scan_video_scenes,
            cancel_scene_scan,
            stop_scene_scan_keep,
            ensure_scene_frames,
            prepare_scene_preview_clip,
            refine_scene_gops,
            resolve_scene_time_range,
            export_selected_scenes,
            cancel_scene_export,
        ])
        .build(tauri::generate_context!())
        .expect("error while building Motiq desktop application")
        .run(|_app_handle, event| {
            if let tauri::RunEvent::Exit = event {
                RENDER_CANCEL.store(true, Ordering::Release);
                cutter::cancel_prepare();
                cutter::stop_ae_cache();
                detect_frame::cancel_scan();
                detect_frame::cancel_export();
                scene_split::cancel_scan();
                scene_split::cancel_export();
                mpv_player::shutdown_mpv();
                motiq_infer::shutdown_vulkan_ncnn();
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explorer_raw_arg_handles_spaces_brackets_and_slashes() {
        let p = Path::new(r"\\?\D:/Videos/1Project/[Test] Space Name/clip.mp4");
        let file_arg = build_explorer_raw_arg(p, false);
        assert_eq!(
            file_arg,
            r#"/select,"D:\Videos\1Project\[Test] Space Name\clip.mp4""#
        );

        let dir_arg = build_explorer_raw_arg(p, true);
        assert_eq!(
            dir_arg,
            r#""D:\Videos\1Project\[Test] Space Name\clip.mp4""#
        );
    }

    #[test]
    fn semver_comparison_detects_newer_releases() {
        assert!(!is_newer_version("1.3.4", "v1.3.4"));
        assert!(!is_newer_version("1.3.4", "1.3.3"));
        assert!(!is_newer_version("1.3.4", "v0.1.0"));
        assert!(is_newer_version("1.3.4", "v1.3.5"));
        assert!(is_newer_version("1.3.4", "1.4.0"));
        assert!(is_newer_version("1.3.4", "v2.0.0"));
        assert!(is_newer_version("1.3.4", "v1.3.5-beta.1"));
    }

    #[test]
    fn github_release_json_parses_installer_and_portable_assets() {
        let sample = r#"{
            "tag_name": "v1.4.0",
            "name": "Motiq v1.4.0",
            "body": "- Faster RIFE\n- Better 2D Anime detection",
            "html_url": "https://github.com/EmFaisal-code/Motiq/releases/tag/v1.4.0",
            "published_at": "2026-12-30T10:00:00Z",
            "assets": [
                {
                    "name": "Motiq-v1.4.0-win64-Setup.exe",
                    "browser_download_url": "https://github.com/EmFaisal-code/Motiq/releases/download/v1.4.0/Motiq-v1.4.0-win64-Setup.exe"
                },
                {
                    "name": "Motiq-v1.4.0-win64.zip",
                    "browser_download_url": "https://github.com/EmFaisal-code/Motiq/releases/download/v1.4.0/Motiq-v1.4.0-win64.zip"
                }
            ]
        }"#;
        let parsed = parse_github_release_payload(sample, "1.3.4").expect("valid payload");
        assert!(parsed.update_available);
        assert_eq!(parsed.current_version, "1.3.4");
        assert_eq!(parsed.latest_version, "1.4.0");
        assert!(parsed.installer_url.as_deref().unwrap().ends_with("Setup.exe"));
        assert!(parsed.portable_url.as_deref().unwrap().ends_with(".zip"));
    }

    #[test]
    fn external_url_allowlist_permits_creator_and_github_only() {
        assert!(is_allowed_external_url("https://github.com/EmFaisal-code/Motiq/releases"));
        assert!(is_allowed_external_url("https://www.tiktok.com/@em.n.ef"));
        assert!(is_allowed_external_url("https://sociabuzz.com/emef/tribe"));
        assert!(!is_allowed_external_url("https://evil.example.com/phish"));
        assert!(!is_allowed_external_url("https://www.tiktok.com/@em.n.ef&calc"));
        assert!(!is_allowed_external_url("file:///C:/Windows/System32/cmd.exe"));
    }
}
