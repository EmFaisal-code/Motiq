use std::io::{self, Write};
use std::path::PathBuf;

use anyhow::{Context, Result};
use clap::{Parser, Subcommand, ValueEnum};
use motiq_core::{
    AudioMode, ChunkConfig, ColorProfileOverride, ContentProfile, DedupMode, EncodeSpeedPreset,
    JobConfig, OutputGeometryConfig, PipelineOrder, RateControlMode, RoiMask, SceneDetectConfig,
    TileConfig, builtin_presets,
};
use motiq_gpu::{GpuAdapterInfo, primary_gpu_vendor, probe_gpu_adapters};
use motiq_infer::{
    ExecutionProviderKind, ModelRegistry, OrtProbeReport, benchmark_vfi_onnx, probe_ort_runtime,
};
use motiq_media::{
    FfmpegCapabilities, generate_test_suite, probe_ffmpeg, probe_media, resolve_ffmpeg_bin,
    resolve_ffprobe_bin,
};
use motiq_pipeline::{PipelineRunOptions, run_vfi_pipeline};
use serde::Serialize;
use sysinfo::System;

#[derive(Parser)]
#[command(
    name = "motiq",
    version,
    about = "Motiq: Rust AI Video Frame Interpolation & Super-Resolution Engine (Anime & 3D Games)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Clone, Copy, ValueEnum)]
enum ProviderArg {
    Auto,
    Vulkan,
    Directml,
    Cpu,
}

impl From<ProviderArg> for ExecutionProviderKind {
    fn from(value: ProviderArg) -> Self {
        match value {
            ProviderArg::Auto => Self::Auto,
            ProviderArg::Vulkan => Self::Vulkan,
            ProviderArg::Directml => Self::DirectMl,
            ProviderArg::Cpu => Self::Cpu,
        }
    }
}

#[derive(Subcommand)]
enum Commands {
    /// Detect local CPU, RAM, DX12/Vulkan GPUs, ONNX Runtime EPs, and FFmpeg HW codecs.
    Probe {
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
        #[arg(long, default_value = "ffprobe")]
        ffprobe: String,
    },
    /// Inspect a video file (rational FPS, Safe FPS target, VFR check, color/HDR, audio/ASS tracks).
    Inspect {
        input: PathBuf,
        #[arg(long, default_value_t = 60)]
        target_fps: u32,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = "ffprobe")]
        ffprobe: String,
    },
    /// Run AI Video Frame Interpolation end-to-end (Decode -> RIFE ONNX -> Encode + Remux).
    Run {
        #[arg(short, long)]
        input: PathBuf,
        #[arg(short, long)]
        output: PathBuf,
        /// Optional built-in preset id (e.g. anime-2s3s-60, game3d-120, game3d-slowmo-4x).
        #[arg(long)]
        preset: Option<String>,
        /// Target nominal output FPS (e.g. 60, 120). Respects Safe FPS unless --no-safe-fps is set.
        #[arg(long)]
        target_fps: Option<u32>,
        /// Slow-motion playback speed factor (e.g. 1.0 normal, 0.5 half-speed, 0.25 quarter-speed).
        #[arg(long)]
        slow_mo: Option<f32>,
        /// Optical flow resolution scale (0.0 = Auto, 1.0 = 100%, 0.5 = 50%, 0.25 = 25%).
        #[arg(long)]
        flow_scale: Option<f32>,
        /// Path to Vulkan ncnn model directory or ONNX VFI model file.
        #[arg(long, default_value = "models/cache/rife-v4.26-ncnn")]
        model: PathBuf,
        /// Optional Super-Resolution ONNX model file (e.g. Real-CUGAN 2x or Real-ESRGAN 4x).
        #[arg(long)]
        sr_model: Option<PathBuf>,
        /// Super-Resolution upscale factor (e.g. 2 or 4).
        #[arg(long, default_value_t = 2)]
        sr_scale: u32,
        /// Padding alignment multiple required by the model (64 for RIFE v4.26, 32 for v4.25).
        #[arg(long, default_value_t = 64)]
        pad: usize,
        #[arg(long, value_enum, default_value_t = ProviderArg::Auto)]
        ep: ProviderArg,
        /// Video encoder: auto, h264_amf, hevc_amf, h264_nvenc, hevc_nvenc, libx264, libx265, libsvtav1.
        #[arg(long, default_value = "auto")]
        encoder: String,
        #[arg(long, default_value_t = 16)]
        crf: u8,
        #[arg(long, default_value_t = 1024)]
        ram_budget_mb: usize,
        #[arg(long)]
        no_safe_fps: bool,
        #[arg(long)]
        no_copy_tracks: bool,
        /// Disable 2-stage GPU+CPU overlap (run sequential Relaxed mode).
        #[arg(long)]
        relaxed: bool,
        /// Disable chunk checkpoint/resume caching for long videos.
        #[arg(long)]
        no_resume: bool,
        /// Source frames per checkpoint chunk when resume is enabled (default: 300).
        #[arg(long, default_value_t = 300)]
        chunk_frames: u64,
        #[arg(long)]
        json: bool,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
        #[arg(long, default_value = "ffprobe")]
        ffprobe: String,
    },
    /// Generate deterministic synthetic Anime 2s/cuts, Game 3D HUD, and BT.709 test clips.
    GenTestClips {
        #[arg(long, default_value = "test_output/clips")]
        out_dir: PathBuf,
        #[arg(long, default_value = "ffmpeg")]
        ffmpeg: String,
    },
    /// List built-in Anime and 3D Game presets.
    Presets {
        #[arg(long)]
        json: bool,
    },
    /// List declarative VFI/SR models from models/models.toml and check local presence.
    Models {
        #[arg(long, default_value = "models/models.toml")]
        registry: PathBuf,
        #[arg(long, default_value = "models/cache")]
        cache_dir: PathBuf,
    },
    /// Benchmark an ONNX VFI model (e.g. RIFE v4.25/v4.26) on DirectML or CPU.
    BenchOnnx {
        model: PathBuf,
        #[arg(long, default_value_t = 1280)]
        width: usize,
        #[arg(long, default_value_t = 720)]
        height: usize,
        #[arg(long, default_value_t = 10)]
        iters: usize,
        #[arg(long, value_enum, default_value_t = ProviderArg::Auto)]
        ep: ProviderArg,
    },
}

#[derive(Serialize)]
struct HardwareProbeReport {
    cpu_brand: String,
    logical_cores: usize,
    total_ram_gb: f64,
    available_ram_gb: f64,
    recommended_ram_pool_mb: usize,
    gpu_adapters: Vec<GpuAdapterInfo>,
    ort: OrtProbeReport,
    ffmpeg: Option<FfmpegCapabilities>,
    ffmpeg_error: Option<String>,
}

fn run_probe(json_out: bool, ffmpeg_bin: &str, ffprobe_bin: &str) -> Result<()> {
    let mut sys = System::new_all()?;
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

    let recommended_ram_pool_mb = ((total_ram_bytes / (1024 * 1024)) as usize / 10).clamp(512, 2048);

    let gpu_adapters = probe_gpu_adapters();
    let vendor_hint = primary_gpu_vendor(&gpu_adapters);
    let ort = probe_ort_runtime();

    let (ffmpeg, ffmpeg_error) = match probe_ffmpeg(ffmpeg_bin, ffprobe_bin, vendor_hint.as_deref()) {
        Ok(caps) => (Some(caps), None),
        Err(err) => (None, Some(err.to_string())),
    };

    let report = HardwareProbeReport {
        cpu_brand,
        logical_cores,
        total_ram_gb,
        available_ram_gb,
        recommended_ram_pool_mb,
        gpu_adapters,
        ort,
        ffmpeg,
        ffmpeg_error,
    };

    if json_out {
        println!("{}", serde_json::to_string_pretty(&report)?);
        return Ok(());
    }

    println!("=== Motiq Hardware & Codec Probe ===");
    println!(
        "CPU       : {} ({} threads)",
        report.cpu_brand, report.logical_cores
    );
    println!(
        "RAM       : {:.2} GB total ({:.2} GB available) | Recommended FramePool: {} MB",
        report.total_ram_gb, report.available_ram_gb, report.recommended_ram_pool_mb
    );

    println!("\n[GPU Adapters (wgpu DX12 / Vulkan)]");
    if report.gpu_adapters.is_empty() {
        println!("  (none detected)");
    } else {
        for (idx, g) in report.gpu_adapters.iter().enumerate() {
            println!(
                "  #{idx} {} [{} | {} | {}] driver={} max2d={}px maxBuf={}MB",
                g.name,
                g.vendor_name,
                g.device_type,
                g.backend,
                g.driver_info,
                g.max_texture_dimension_2d,
                g.max_buffer_size_mb
            );
        }
    }

    println!("\n[ONNX Runtime Execution Providers]");
    println!(
        "  DLL Path   : {}",
        report.ort.dylib_path.as_deref().unwrap_or("(not found)")
    );
    if let Some(err) = &report.ort.load_error {
        println!("  Status     : {err}");
    }
    for ep in &report.ort.providers {
        let status = match (ep.compiled, ep.available) {
            (true, true) => "READY",
            (true, false) => "COMPILED (UNAVAILABLE)",
            (false, _) => "NOT COMPILED",
        };
        println!("  {:<10} {:<22} {}", ep.name, status, ep.detail);
    }

    println!("\n[FFmpeg & Hardware Codecs]");
    if let Some(ff) = &report.ffmpeg {
        println!("  FFmpeg     : {}", ff.ffmpeg_version);
        println!("  HW Accels  : {}", ff.hwaccels.join(", "));
        println!("  HW Encoders: {}", ff.hw_encoders.join(", "));
        println!("  SW Encoders: {}", ff.sw_encoders.join(", "));
        println!(
            "  Recommended: decode={} | fast_h264={} | fast_hevc={} | archival_10bit={}",
            ff.recommended.hw_decode.as_deref().unwrap_or("software"),
            ff.recommended.fast_h264_encode,
            ff.recommended.fast_hevc_encode,
            ff.recommended.archival_10bit_encode
        );
    } else if let Some(err) = &report.ffmpeg_error {
        println!("  ERROR: {err}");
    }

    Ok(())
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("warn,wgpu_hal=off")),
        )
        .init();

    let cli = Cli::parse();
    match cli.command {
        Commands::Probe {
            json,
            ffmpeg,
            ffprobe,
        } => {
            let ff = if ffmpeg == "ffmpeg" { resolve_ffmpeg_bin() } else { ffmpeg };
            let fp = if ffprobe == "ffprobe" { resolve_ffprobe_bin() } else { ffprobe };
            run_probe(json, &ff, &fp)?
        }

        Commands::Inspect {
            input,
            target_fps,
            json,
            ffprobe,
        } => {
            let fp = if ffprobe == "ffprobe" { resolve_ffprobe_bin() } else { ffprobe };
            let info = probe_media(&fp, &input)?;
            let safe_target = info.r_frame_rate.resolve_safe_target(target_fps, true)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&info)?);
            } else {
                println!("=== Motiq Media Inspector ===");
                println!("File        : {}", info.path);
                println!("Resolution  : {}x{} ({})", info.width, info.height, info.codec_name);
                println!("Source FPS  : {}", info.r_frame_rate);
                println!("Safe Target : {} (nominal {})", safe_target, target_fps);
                println!(
                    "VFR Warning : {}",
                    if info.is_vfr {
                        "YES (will normalize to CFR)"
                    } else {
                        "No (CFR)"
                    }
                );
                println!(
                    "Color / HDR : {} ({}-bit) space={:?} trc={:?} prim={:?} range={:?} hdr={}",
                    info.color.pixel_format,
                    info.color.bit_depth,
                    info.color.color_space,
                    info.color.color_transfer,
                    info.color.color_primaries,
                    info.color.color_range,
                    info.color.is_hdr()
                );
                println!(
                    "Tracks      : audio={} subtitles={} attachments/fonts={}",
                    info.audio_streams, info.subtitle_streams, info.attachment_streams
                );
            }
        }

        Commands::Run {
            input,
            output,
            preset,
            target_fps,
            slow_mo,
            flow_scale,
            model,
            sr_model,
            sr_scale,
            pad,
            ep,
            encoder,
            crf,
            ram_budget_mb,
            no_safe_fps,
            no_copy_tracks,
            relaxed,
            no_resume,
            chunk_frames,
            json,
            ffmpeg,
            ffprobe,
        } => {
            let ff = if ffmpeg == "ffmpeg" { resolve_ffmpeg_bin() } else { ffmpeg };
            let fp = if ffprobe == "ffprobe" { resolve_ffprobe_bin() } else { ffprobe };
            let media = probe_media(&fp, &input)
                .with_context(|| format!("failed to probe input {}", input.display()))?;

            let chosen_preset = if let Some(preset_id) = &preset {
                Some(
                    builtin_presets()
                        .into_iter()
                        .find(|p| p.id == *preset_id)
                        .with_context(|| format!("unknown preset id: {preset_id}"))?,
                )
            } else {
                None
            };

            let nominal_fps = target_fps
                .or_else(|| chosen_preset.as_ref().map(|p| p.target_nominal_fps))
                .unwrap_or(60);
            let safe_fps = if no_safe_fps {
                false
            } else {
                chosen_preset.as_ref().map(|p| p.safe_fps).unwrap_or(true)
            };
            let resolved_target = media.r_frame_rate.resolve_safe_target(nominal_fps, safe_fps)?;
            let slow_motion_factor = slow_mo
                .or_else(|| chosen_preset.as_ref().map(|p| p.slow_motion_factor))
                .unwrap_or(1.0);

            let config = JobConfig {
                input_path: input,
                output_path: output,
                profile: chosen_preset
                    .as_ref()
                    .map(|p| p.profile)
                    .unwrap_or(ContentProfile::Custom),
                pipeline_order: PipelineOrder::VfiOnly,
                target_fps: resolved_target,
                safe_fps,
                slow_motion_factor,
                vfi_model_id: chosen_preset
                    .as_ref()
                    .map(|p| p.vfi_model_id.clone())
                    .unwrap_or_else(|| "rife-v4.26".to_string()),
                sr_model_id: None,
                flow_scale: flow_scale
                    .or_else(|| chosen_preset.as_ref().map(|p| p.flow_scale))
                    .unwrap_or(0.0),
                fp16: chosen_preset.as_ref().map(|p| p.fp16).unwrap_or(true),
                tta_ensemble: false,
                dedup: chosen_preset
                    .as_ref()
                    .map(|p| p.dedup)
                    .unwrap_or(DedupMode::Off),
                scene_detect: chosen_preset
                    .as_ref()
                    .map(|p| p.scene_detect)
                    .unwrap_or_else(SceneDetectConfig::default),
                roi_mask: RoiMask::default(),
                tile: TileConfig::default(),
                chunk: ChunkConfig {
                    enabled: !no_resume,
                    frames_per_chunk: chunk_frames,
                    keep_chunks_on_finish: false,
                },
                preserve_hdr: true,
                copy_audio_and_subtitles: !no_copy_tracks,
                ram_pool_budget_mb: ram_budget_mb,
                encoder,
                crf,
                rate_control: RateControlMode::Crf,
                target_bitrate_mbps: 40.0,
                encode_preset: EncodeSpeedPreset::Balanced,
                force_10bit: false,
                keep_alpha: false,
                color_override: ColorProfileOverride::Auto,
                audio_mode: if no_copy_tracks {
                    AudioMode::Mute
                } else {
                    AudioMode::Copy
                },
                keep_subtitles: !no_copy_tracks,
                output_image_sequence: false,
                image_format: "png".to_string(),
                geometry: OutputGeometryConfig::default(),
                inference_threads: 0,
                gpu_cpu_overlap: !relaxed,
            };

            let ncnn_model_dir = if model.is_dir() {
                Some(model.clone())
            } else {
                None
            };

            let opts = PipelineRunOptions {
                ffmpeg_bin: ff,
                ffprobe_bin: fp,
                model_path: model,
                ncnn_model_dir,
                padding_multiple: pad,
                provider: ep.into(),
                hw_decode: None,
                sr_model_path: sr_model,
                sr_scale,
                sr_tile_size: 512,
                sr_tile_overlap: 32,
                cancel_flag: None,
            };

            if !json {
                println!(
                    "Motiq VFI: {}x{} {} -> {} (slow_mo={}x) | model={}",
                    media.width,
                    media.height,
                    media.r_frame_rate,
                    resolved_target,
                    slow_motion_factor,
                    opts.model_path.display()
                );
            }

            let summary = run_vfi_pipeline(&config, &opts, |tel| {
                if !json {
                    let tot = tel
                        .total_frames_est
                        .map(|t| format!("/{t}"))
                        .unwrap_or_default();
                    let eta = tel
                        .eta_sec
                        .map(|s| format!("{s:.1}s"))
                        .unwrap_or_else(|| "--".to_string());
                    print!(
                        "\r  frames={}{} | out={:.2} fps | infer={:.1}ms | RPT={:.1}ms WPT={:.1}ms | QL={}/{} | ETA={}   ",
                        tel.completed_frames,
                        tot,
                        tel.output_fps,
                        tel.infer_ms,
                        tel.rpt_ms,
                        tel.wpt_ms,
                        tel.queue_decode_len,
                        tel.queue_encode_len,
                        eta
                    );
                    let _ = io::stdout().flush();
                }
            })?;

            if json {
                println!("{}", serde_json::to_string_pretty(&summary)?);
            } else {
                println!("\n\n=== Motiq Render Complete ===");
                println!("Output       : {}", summary.output_path);
                println!(
                    "Frames       : {} in -> {} out ({} passthrough, {} interpolated)",
                    summary.input_frames,
                    summary.output_frames,
                    summary.passthrough_frames,
                    summary.interpolated_frames
                );
                println!(
                    "Engine       : EP={} | Encoder={} | Avg Infer={:.1} ms",
                    summary.provider_used, summary.encoder_used, summary.avg_infer_ms
                );
                println!(
                    "Performance  : {:.2}s total ({:.2} output fps)",
                    summary.elapsed_sec, summary.avg_output_fps
                );
            }
        }

        Commands::GenTestClips { out_dir, ffmpeg } => {
            let ff = if ffmpeg == "ffmpeg" { resolve_ffmpeg_bin() } else { ffmpeg };
            let clips = generate_test_suite(&ff, &out_dir)?;
            println!("Generated {} synthetic test clips:", clips.len());
            for c in clips {
                println!("  - {} ({})", c.path.display(), c.purpose);
            }
        }

        Commands::Presets { json } => {
            let presets = builtin_presets();
            if json {
                println!("{}", serde_json::to_string_pretty(&presets)?);
            } else {
                println!("=== Motiq Built-in Presets (Anime & Game 3D) ===");
                for p in presets {
                    println!(
                        "  [{:<16}] {} ({:?}) -> {}fps | model={} | flow_scale={}",
                        p.id,
                        p.name,
                        p.profile,
                        p.target_nominal_fps,
                        p.vfi_model_id,
                        p.flow_scale
                    );
                    println!("      {}", p.description);
                }
            }
        }

        Commands::Models {
            registry,
            cache_dir,
        } => {
            let reg = ModelRegistry::load_from_file(&registry)?;
            println!("=== Motiq Model Registry (schema v{}) ===", reg.schema_version);
            println!("\n[VFI Models]");
            for m in reg.vfi_models {
                let onnx_ok = cache_dir.join(&m.filename).is_file();
                let vk_ok = m
                    .ncnn_dir
                    .as_ref()
                    .map(|d| {
                        let dir = cache_dir.join(d);
                        dir.join("flownet.param").is_file() && dir.join("flownet.bin").is_file()
                    })
                    .unwrap_or(false);
                let installed = onnx_ok || vk_ok;
                println!(
                    "  [{:<16}] {} ({}) | installed={} | pad={} | for={:?}",
                    m.id, m.name, m.precision, installed, m.padding_multiple, m.recommended_for
                );
            }
            println!("\n[Super-Resolution Models]");
            for m in reg.sr_models {
                let installed = cache_dir.join(&m.filename).exists();
                println!(
                    "  [{:<26}] {} ({}x) | installed={} | tile={}px",
                    m.id, m.name, m.scale, installed, m.default_tile_size
                );
            }
        }

        Commands::BenchOnnx {
            model,
            width,
            height,
            iters,
            ep,
        } => {
            let report = benchmark_vfi_onnx(&model, ep.into(), width, height, iters)?;
            println!("{}", serde_json::to_string_pretty(&report)?);
        }
    }

    motiq_infer::shutdown_vulkan_ncnn();
    Ok(())
}
