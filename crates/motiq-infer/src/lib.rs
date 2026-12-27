pub mod ncnn_vulkan;
pub mod rife;
pub mod sr;
pub mod transnet;

pub use ncnn_vulkan::{
    MidpointFlow, RifeVulkanEngine, VulkanNcnnStatus, compute_scaled_dims, downsample_frame_to_rgb8,
    probe_vulkan_ncnn, shutdown_vulkan_ncnn, warp_full_res_with_scaled_flow,
};
pub use rife::{RifeOnnxEngine, VfiEngine};
pub use sr::SrOnnxEngine;
pub use transnet::{
    TRANSNET_FRAME_BYTES, TRANSNET_H, TRANSNET_W, TransNetFramePred, TransNetModelInfo,
    TransNetV2Engine, benchmark_transnet, nv12_to_transnet_rgb48x27, rgb8_to_transnet_rgb48x27,
};

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::Instant;

use ndarray::Array4;
use ort::ep::ExecutionProvider;
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;
use serde::{Deserialize, Serialize};

#[derive(Debug, thiserror::Error)]
pub enum InferError {
    #[error("failed to read model registry {path}: {source}")]
    RegistryIo {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to parse model registry TOML: {0}")]
    RegistryParse(#[from] toml::de::Error),
    #[error("ONNX Runtime DLL not found (checked ORT_DYLIB_PATH, executable dir, and ./runtime/onnxruntime.dll)")]
    RuntimeNotFound,
    #[error("ONNX Runtime error: {0}")]
    Ort(String),
    #[error("Vulkan ncnn error: {0}")]
    VulkanNcnn(String),
    #[error("model file not found: {0}")]
    ModelNotFound(PathBuf),
    #[error("unsupported execution provider requested: {0}")]
    UnsupportedProvider(String),
}

impl<R> From<ort::Error<R>> for InferError {
    fn from(value: ort::Error<R>) -> Self {
        Self::Ort(value.to_string())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionProviderKind {
    Auto,
    Vulkan,
    TensorRt,
    Cuda,
    DirectMl,
    WebGpu,
    Cpu,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ProviderStatus {
    pub name: String,
    pub compiled: bool,
    pub available: bool,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OrtProbeReport {
    pub dylib_path: Option<String>,
    pub runtime_loaded: bool,
    pub load_error: Option<String>,
    pub providers: Vec<ProviderStatus>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelRegistry {
    pub schema_version: u32,
    #[serde(default)]
    pub vfi_models: Vec<VfiModelManifest>,
    #[serde(default)]
    pub sr_models: Vec<SrModelManifest>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VfiModelManifest {
    pub id: String,
    pub name: String,
    pub family: String,
    pub recommended_for: Vec<String>,
    pub filename: String,
    #[serde(default)]
    pub ncnn_dir: Option<String>,
    pub supports_arbitrary_timestep: bool,
    pub supports_flow_scale: bool,
    pub padding_multiple: u32,
    pub input_color_range: String,
    pub precision: String,
    pub inputs: Vec<String>,
    pub output: String,
    pub sha256: String,
    pub download_url: String,
    pub notes: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SrModelManifest {
    pub id: String,
    pub name: String,
    pub family: String,
    pub recommended_for: Vec<String>,
    pub scale: u32,
    pub filename: String,
    pub default_tile_size: u32,
    pub tile_overlap: u32,
    pub precision: String,
    pub sha256: String,
    pub download_url: String,
    pub notes: String,
}

impl ModelRegistry {
    pub fn load_from_file(path: &Path) -> Result<Self, InferError> {
        let raw = fs::read_to_string(path).map_err(|source| InferError::RegistryIo {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(toml::from_str(&raw)?)
    }
}

/// Resolves `onnxruntime.dll` dynamically so a single Motiq binary supports DirectML (AMD/Intel)
/// or CUDA/TensorRT (NVIDIA) runtime packs without MSVC static-link mismatches.
pub fn resolve_ort_dylib() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("ORT_DYLIB_PATH") {
        let p = PathBuf::from(env_path);
        if p.is_file() {
            return Some(p);
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidate = dir.join("onnxruntime.dll");
            if candidate.is_file() {
                return Some(candidate);
            }
            let sub = dir.join("runtime").join("onnxruntime.dll");
            if sub.is_file() {
                return Some(sub);
            }
        }
    }

    let cwd_runtime = PathBuf::from("runtime").join("onnxruntime.dll");
    if cwd_runtime.is_file() {
        return Some(cwd_runtime);
    }

    None
}

static SHARED_ORT_ENV: OnceLock<Result<(PathBuf, ort::environment::Environment), String>> =
    OnceLock::new();
static PRELOADED_ORT_DEPS: OnceLock<Vec<libloading::Library>> = OnceLock::new();

pub(crate) fn init_ort_env() -> Result<(PathBuf, ort::environment::Environment), InferError> {
    let entry = SHARED_ORT_ENV.get_or_init(|| {
        let dylib = resolve_ort_dylib().ok_or_else(|| {
            "runtime/onnxruntime.dll not found (download DirectML or CUDA runtime pack)".to_string()
        })?;
        // Preload app-local MSVC runtime and DirectML DLLs when bundled beside onnxruntime.dll
        // so fresh Windows 10/11 PCs without VC++ Redistributable or newer inbox DirectML work.
        if let Some(dir) = dylib.parent() {
            let _ = PRELOADED_ORT_DEPS.get_or_init(|| {
                let mut libs = Vec::new();
                for dep in [
                    "vcruntime140.dll",
                    "vcruntime140_1.dll",
                    "msvcp140.dll",
                    "msvcp140_1.dll",
                ] {
                    let p = dir.join(dep);
                    if p.is_file() {
                        if let Ok(lib) = unsafe { libloading::Library::new(&p) } {
                            libs.push(lib);
                        }
                    }
                }
                libs
            });
        }
        let builder = ort::init_from(&dylib).map_err(|e| e.to_string())?;
        let env = builder
            .with_name("motiq")
            .build()
            .map_err(|e| e.to_string())?;
        Ok((dylib, env))
    });

    match entry {
        Ok((path, env)) => Ok((path.clone(), env.clone())),
        Err(msg) => Err(InferError::Ort(msg.clone())),
    }
}

/// Configures an ONNX Runtime `SessionBuilder` for the requested execution provider.
/// Handles Auto (TensorRT -> CUDA -> DirectML -> CPU) as well as explicit NVIDIA TensorRT/CUDA,
/// DirectML, and CPU providers cleanly.
pub(crate) fn configure_ort_provider(
    mut builder: ort::session::builder::SessionBuilder,
    provider: ExecutionProviderKind,
) -> Result<(ort::session::builder::SessionBuilder, String), InferError> {
    let mut provider_used = "CPU".to_string();
    match provider {
        ExecutionProviderKind::Auto => {
            #[cfg(feature = "tensorrt")]
            let trt_ok = ort::ep::TensorRT::is_available().unwrap_or(false);
            #[cfg(not(feature = "tensorrt"))]
            let trt_ok = false;

            #[cfg(feature = "cuda")]
            let cuda_ok = ort::ep::CUDA::is_available().unwrap_or(false);
            #[cfg(not(feature = "cuda"))]
            let cuda_ok = false;

            #[cfg(feature = "directml")]
            let dml_ok = ort::ep::DirectML::is_available().unwrap_or(false);
            #[cfg(not(feature = "directml"))]
            let dml_ok = false;

            if trt_ok {
                #[cfg(feature = "tensorrt")]
                {
                    builder = builder.with_execution_providers([ort::ep::TensorRT::default()
                        .with_fp16(true)
                        .with_engine_cache(true)
                        .build()])?;
                    provider_used = "TensorRT".to_string();
                }
            } else if cuda_ok {
                #[cfg(feature = "cuda")]
                {
                    builder = builder.with_execution_providers([ort::ep::CUDA::default().build()])?;
                    provider_used = "CUDA".to_string();
                }
            } else if dml_ok {
                #[cfg(feature = "directml")]
                {
                    builder = builder
                        .with_memory_pattern(false)?
                        .with_parallel_execution(false)?
                        .with_execution_providers([ort::ep::DirectML::default().build()])?;
                    provider_used = "DirectML".to_string();
                }
            }
        }
        ExecutionProviderKind::TensorRt => {
            #[cfg(feature = "tensorrt")]
            {
                if ort::ep::TensorRT::is_available().unwrap_or(false) {
                    builder = builder.with_execution_providers([ort::ep::TensorRT::default()
                        .with_fp16(true)
                        .with_engine_cache(true)
                        .build()])?;
                    provider_used = "TensorRT".to_string();
                } else {
                    return Err(InferError::UnsupportedProvider(
                        "NVIDIA TensorRT EP unavailable (install CUDA/TensorRT runtime pack)"
                            .to_string(),
                    ));
                }
            }
            #[cfg(not(feature = "tensorrt"))]
            {
                return Err(InferError::UnsupportedProvider(
                    "TensorRT feature not compiled in this build".to_string(),
                ));
            }
        }
        ExecutionProviderKind::Cuda => {
            #[cfg(feature = "cuda")]
            {
                if ort::ep::CUDA::is_available().unwrap_or(false) {
                    builder = builder.with_execution_providers([ort::ep::CUDA::default().build()])?;
                    provider_used = "CUDA".to_string();
                } else {
                    return Err(InferError::UnsupportedProvider(
                        "NVIDIA CUDA EP unavailable (install CUDA ONNX Runtime pack)".to_string(),
                    ));
                }
            }
            #[cfg(not(feature = "cuda"))]
            {
                return Err(InferError::UnsupportedProvider(
                    "CUDA feature not compiled in this build".to_string(),
                ));
            }
        }
        ExecutionProviderKind::DirectMl => {
            #[cfg(feature = "directml")]
            {
                if ort::ep::DirectML::is_available().unwrap_or(false) {
                    builder = builder
                        .with_memory_pattern(false)?
                        .with_parallel_execution(false)?
                        .with_execution_providers([ort::ep::DirectML::default().build()])?;
                    provider_used = "DirectML".to_string();
                } else {
                    return Err(InferError::UnsupportedProvider(
                        "DirectML unavailable".to_string(),
                    ));
                }
            }
            #[cfg(not(feature = "directml"))]
            {
                return Err(InferError::UnsupportedProvider(
                    "DirectML feature not compiled in this build".to_string(),
                ));
            }
        }
        ExecutionProviderKind::Cpu => {}
        other => {
            return Err(InferError::UnsupportedProvider(format!("{other:?}")));
        }
    }

    Ok((builder, provider_used))
}

/// Probes ONNX Runtime dynamic library and all compiled execution providers.
pub fn probe_ort_runtime() -> OrtProbeReport {
    let (dylib, runtime_loaded, load_error) = match init_ort_env() {
        Ok((path, _env)) => (Some(path), true, None),
        Err(err) => (resolve_ort_dylib(), false, Some(err.to_string())),
    };

    let mut providers = Vec::new();

    let vk_status = probe_vulkan_ncnn();
    providers.push(ProviderStatus {
        name: "Vulkan (ncnn)".to_string(),
        compiled: true,
        available: vk_status.available,
        detail: vk_status.detail,
    });

    #[cfg(feature = "tensorrt")]
    {
        let avail = runtime_loaded && ort::ep::TensorRT::is_available().unwrap_or(false);
        providers.push(ProviderStatus {
            name: "TensorRT".to_string(),
            compiled: true,
            available: avail,
            detail: "NVIDIA TensorRT (FP16 + Engine Cache)".to_string(),
        });
    }
    #[cfg(not(feature = "tensorrt"))]
    {
        providers.push(ProviderStatus {
            name: "TensorRT".to_string(),
            compiled: false,
            available: false,
            detail: "Disabled via Cargo feature flags".to_string(),
        });
    }

    #[cfg(feature = "cuda")]
    {
        let avail = runtime_loaded && ort::ep::CUDA::is_available().unwrap_or(false);
        providers.push(ProviderStatus {
            name: "CUDA".to_string(),
            compiled: true,
            available: avail,
            detail: "NVIDIA CUDA".to_string(),
        });
    }
    #[cfg(not(feature = "cuda"))]
    {
        providers.push(ProviderStatus {
            name: "CUDA".to_string(),
            compiled: false,
            available: false,
            detail: "Disabled via Cargo feature flags".to_string(),
        });
    }

    #[cfg(feature = "directml")]
    {
        let avail = runtime_loaded && ort::ep::DirectML::is_available().unwrap_or(false);
        providers.push(ProviderStatus {
            name: "DirectML".to_string(),
            compiled: true,
            available: avail,
            detail: "Windows DirectX 12 GPU acceleration (AMD / Intel / NVIDIA)".to_string(),
        });
    }
    #[cfg(not(feature = "directml"))]
    {
        providers.push(ProviderStatus {
            name: "DirectML".to_string(),
            compiled: false,
            available: false,
            detail: "Disabled via Cargo feature flags".to_string(),
        });
    }

    providers.push(ProviderStatus {
        name: "CPU".to_string(),
        compiled: true,
        available: runtime_loaded,
        detail: "Always-available fallback execution provider".to_string(),
    });

    OrtProbeReport {
        dylib_path: dylib.map(|p| p.to_string_lossy().to_string()),
        runtime_loaded,
        load_error,
        providers,
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchReport {
    pub model_path: String,
    pub dylib_path: String,
    pub provider_used: String,
    pub width: usize,
    pub height: usize,
    pub iterations: usize,
    pub avg_ms_per_frame: f64,
    pub throughput_fps: f64,
    pub input_names: Vec<String>,
    pub output_names: Vec<String>,
}

/// Benchmarks either a Vulkan ncnn model directory (containing `flownet.param` & `flownet.bin`)
/// or an ONNX VFI model file on the selected provider.
pub fn benchmark_vfi_onnx(
    model_path: &Path,
    provider: ExecutionProviderKind,
    width: usize,
    height: usize,
    iterations: usize,
) -> Result<BenchReport, InferError> {
    let ncnn_candidate = if model_path.is_dir() {
        Some(model_path.to_path_buf())
    } else if model_path
        .file_name()
        .and_then(|f| f.to_str())
        .map(|f| f.eq_ignore_ascii_case("flownet.bin") || f.eq_ignore_ascii_case("flownet.param"))
        .unwrap_or(false)
    {
        model_path.parent().map(|p| p.to_path_buf())
    } else {
        None
    };

    if let Some(dir) = ncnn_candidate {
        let vk = probe_vulkan_ncnn();
        if matches!(
            provider,
            ExecutionProviderKind::Auto | ExecutionProviderKind::Vulkan
        ) && vk.available
        {
            let desc = motiq_core::FrameDescriptor {
                width: width as u32,
                height: height as u32,
                format: motiq_core::PixelFormat::Rgb8,
            };
            let pool = motiq_core::FramePool::new(desc, 256 * 1024 * 1024)
                .map_err(|e| InferError::VulkanNcnn(e.to_string()))?;
            let engine = RifeVulkanEngine::load(&dir, desc, 64, 0.5, true, false, 4)?;
            let fa = pool.acquire(0, 0);
            let fb = pool.acquire(1, 0);
            let sa = engine.prepare_scaled_rgb8(&fa);
            let sb = engine.prepare_scaled_rgb8(&fb);
            let mut out = pool.acquire(2, 0);

            let total_runs = iterations.max(1) + 1;
            let mut elapsed_ms = 0.0_f64;
            for run_idx in 0..total_runs {
                let start = Instant::now();
                engine.interpolate_with_scaled(&fa, Some(&sa), &fb, Some(&sb), 0.5, &mut out)?;
                if run_idx > 0 {
                    elapsed_ms += start.elapsed().as_secs_f64() * 1000.0;
                }
            }
            let avg_ms = elapsed_ms / iterations.max(1) as f64;
            return Ok(BenchReport {
                model_path: dir.to_string_lossy().to_string(),
                dylib_path: vk.dll_path.unwrap_or_else(|| "runtime/motiq_ncnn_rife.dll".to_string()),
                provider_used: engine.provider_name().to_string(),
                width,
                height,
                iterations: iterations.max(1),
                avg_ms_per_frame: avg_ms,
                throughput_fps: if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 },
                input_names: vec!["in0".to_string(), "in1".to_string(), "in2".to_string()],
                output_names: vec!["out0".to_string()],
            });
        }
    }

    if !model_path.exists() {
        return Err(InferError::ModelNotFound(model_path.to_path_buf()));
    }
    let is_onnx = model_path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("onnx"))
        .unwrap_or(false);
    if !is_onnx {
        return Err(InferError::UnsupportedProvider(
            "Selected model only provides Vulkan (ncnn) weights. Switch backend to Vulkan FP16 or select RIFE v4.26 (ONNX).".to_string(),
        ));
    }

    let (dylib, env) = init_ort_env()?;
    let builder = Session::builder(&env)?
        .with_optimization_level(GraphOptimizationLevel::Level3)?;
    let (mut builder, provider_used) = configure_ort_provider(builder, provider)?;

    let mut session = builder.commit_from_file(model_path)?;
    let input_names: Vec<String> = session
        .inputs()
        .iter()
        .map(|i| i.name().to_string())
        .collect();
    let output_names: Vec<String> = session
        .outputs()
        .iter()
        .map(|o| o.name().to_string())
        .collect();

    let pad_h = height.div_ceil(64) * 64;
    let pad_w = width.div_ceil(64) * 64;

    let img0 = Array4::<f32>::zeros((1, 3, pad_h, pad_w));
    let img1 = Array4::<f32>::from_elem((1, 3, pad_h, pad_w), 0.5);
    let t_scalar = ndarray::Array1::<f32>::from_elem(1, 0.5);

    let total_runs = iterations.max(1) + 1;
    let mut elapsed_ms = 0.0_f64;

    for run_idx in 0..total_runs {
        let start = Instant::now();
        if input_names.len() == 3 {
            let t0 = Tensor::from_array(img0.clone())?;
            let t1 = Tensor::from_array(img1.clone())?;
            let tt = Tensor::from_array(t_scalar.clone())?;
            let _out = session.run(ort::inputs![
                input_names[0].as_str() => t0,
                input_names[1].as_str() => t1,
                input_names[2].as_str() => tt,
            ])?;
        } else if input_names.len() == 2 {
            let t0 = Tensor::from_array(img0.clone())?;
            let t1 = Tensor::from_array(img1.clone())?;
            let _out = session.run(ort::inputs![
                input_names[0].as_str() => t0,
                input_names[1].as_str() => t1,
            ])?;
        } else {
            let stacked = Array4::<f32>::zeros((1, 6, pad_h, pad_w));
            let t_in = Tensor::from_array(stacked)?;
            let _out = session.run(ort::inputs![input_names[0].as_str() => t_in])?;
        }

        if run_idx > 0 {
            elapsed_ms += start.elapsed().as_secs_f64() * 1000.0;
        }
    }

    let avg_ms = elapsed_ms / iterations.max(1) as f64;
    Ok(BenchReport {
        model_path: model_path.to_string_lossy().to_string(),
        dylib_path: dylib.to_string_lossy().to_string(),
        provider_used,
        width: pad_w,
        height: pad_h,
        iterations: iterations.max(1),
        avg_ms_per_frame: avg_ms,
        throughput_fps: if avg_ms > 0.0 { 1000.0 / avg_ms } else { 0.0 },
        input_names,
        output_names,
    })
}
