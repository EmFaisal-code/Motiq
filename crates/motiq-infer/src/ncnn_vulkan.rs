use std::ffi::{CStr, c_char, c_float, c_int};
use std::os::windows::ffi::OsStrExt;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use libloading::Library;
use motiq_core::{FrameDescriptor, PixelFormat, PooledFrame};
use rayon::prelude::*;

use crate::InferError;

#[repr(C)]
struct MotiqNcnnRifeOpaque {
    _private: [u8; 0],
}

type FnGpuCount = unsafe extern "C" fn() -> c_int;
type FnDefaultGpu = unsafe extern "C" fn() -> c_int;
type FnGpuName = unsafe extern "C" fn(c_int, *mut c_char, c_int) -> c_int;
type FnRifeCreate = unsafe extern "C" fn(
    *const u16,
    c_int,
    c_int,
    c_int,
    c_int,
    *mut c_char,
    c_int,
) -> *mut MotiqNcnnRifeOpaque;
type FnRifeDestroy = unsafe extern "C" fn(*mut MotiqNcnnRifeOpaque);
type FnSupportsFlowHead = unsafe extern "C" fn(*const MotiqNcnnRifeOpaque) -> c_int;
type FnInterpolateRgb8 = unsafe extern "C" fn(
    *const MotiqNcnnRifeOpaque,
    *const u8,
    *const u8,
    *mut u8,
    c_int,
    c_int,
    c_float,
) -> c_int;
type FnEstimateFlowRgb8 = unsafe extern "C" fn(
    *const MotiqNcnnRifeOpaque,
    *const u8,
    *const u8,
    c_int,
    c_int,
    c_float,
    *mut c_float,
    *mut c_float,
    *mut c_float,
) -> c_int;

type FnShutdown = unsafe extern "C" fn();

struct NcnnApi {
    _crt_libs: Vec<Library>,
    _ncnn_lib: Library,
    _bridge_lib: Library,
    dll_path: PathBuf,
    gpu_count: FnGpuCount,
    default_gpu: FnDefaultGpu,
    gpu_name: FnGpuName,
    rife_create: FnRifeCreate,
    rife_destroy: FnRifeDestroy,
    supports_flow_head: FnSupportsFlowHead,
    interpolate_rgb8: FnInterpolateRgb8,
    estimate_flow_rgb8: FnEstimateFlowRgb8,
    shutdown: FnShutdown,
}

// Safety: Function pointers loaded from motiq_ncnn_rife.dll are process-lifetime immutable symbols,
// and ncnn VulkanDevice / Net::create_extractor() are thread-safe.
unsafe impl Send for NcnnApi {}
unsafe impl Sync for NcnnApi {}

static SHARED_NCNN_API: OnceLock<Result<NcnnApi, String>> = OnceLock::new();

pub fn resolve_ncnn_runtime_dir() -> Option<PathBuf> {
    if let Ok(env_dir) = std::env::var("MOTIQ_RUNTIME_DIR") {
        let p = PathBuf::from(env_dir);
        if p.join("motiq_ncnn_rife.dll").is_file() && p.join("ncnn.dll").is_file() {
            return Some(p);
        }
    }

    if let Ok(ort_path) = std::env::var("ORT_DYLIB_PATH") {
        if let Some(dir) = Path::new(&ort_path).parent() {
            if dir.join("motiq_ncnn_rife.dll").is_file() && dir.join("ncnn.dll").is_file() {
                return Some(dir.to_path_buf());
            }
        }
    }

    if let Ok(exe) = std::env::current_exe() {
        let mut cur = exe.as_path();
        while let Some(dir) = cur.parent() {
            if dir.join("motiq_ncnn_rife.dll").is_file() && dir.join("ncnn.dll").is_file() {
                return Some(dir.to_path_buf());
            }
            let rt = dir.join("runtime");
            if rt.join("motiq_ncnn_rife.dll").is_file() && rt.join("ncnn.dll").is_file() {
                return Some(rt);
            }
            cur = dir;
        }
    }

    let cwd_rt = PathBuf::from("runtime");
    if cwd_rt.join("motiq_ncnn_rife.dll").is_file() && cwd_rt.join("ncnn.dll").is_file() {
        return Some(cwd_rt);
    }

    None
}

fn load_ncnn_api() -> Result<&'static NcnnApi, InferError> {
    let entry = SHARED_NCNN_API.get_or_init(|| {
        let dir = resolve_ncnn_runtime_dir().ok_or_else(|| {
            "runtime/motiq_ncnn_rife.dll or runtime/ncnn.dll not found".to_string()
        })?;
        let ncnn_path = dir.join("ncnn.dll");
        let bridge_path = dir.join("motiq_ncnn_rife.dll");

        unsafe {
            // Preload app-local MSVC runtime / OpenMP DLLs if shipped alongside ncnn.dll
            // so clean Windows PCs without VC++ Redistributable work out of the box.
            let mut crt_libs = Vec::new();
            for dep in [
                "vcruntime140.dll",
                "vcruntime140_1.dll",
                "msvcp140.dll",
                "msvcp140_1.dll",
                "vcomp140.dll",
            ] {
                let p = dir.join(dep);
                if p.is_file() {
                    if let Ok(lib) = Library::new(&p) {
                        crt_libs.push(lib);
                    }
                }
            }
            let ncnn_lib = Library::new(&ncnn_path)
                .map_err(|e| format!("failed to load {}: {e}", ncnn_path.display()))?;
            let bridge_lib = Library::new(&bridge_path)
                .map_err(|e| format!("failed to load {}: {e}", bridge_path.display()))?;

            let gpu_count = *bridge_lib
                .get::<FnGpuCount>(b"motiq_ncnn_gpu_count\0")
                .map_err(|e| e.to_string())?;
            let default_gpu = *bridge_lib
                .get::<FnDefaultGpu>(b"motiq_ncnn_default_gpu\0")
                .map_err(|e| e.to_string())?;
            let gpu_name = *bridge_lib
                .get::<FnGpuName>(b"motiq_ncnn_gpu_name\0")
                .map_err(|e| e.to_string())?;
            let rife_create = *bridge_lib
                .get::<FnRifeCreate>(b"motiq_ncnn_rife_create\0")
                .map_err(|e| e.to_string())?;
            let rife_destroy = *bridge_lib
                .get::<FnRifeDestroy>(b"motiq_ncnn_rife_destroy\0")
                .map_err(|e| e.to_string())?;
            let supports_flow_head = *bridge_lib
                .get::<FnSupportsFlowHead>(b"motiq_ncnn_rife_supports_flow_head\0")
                .map_err(|e| e.to_string())?;
            let interpolate_rgb8 = *bridge_lib
                .get::<FnInterpolateRgb8>(b"motiq_ncnn_rife_interpolate_rgb8\0")
                .map_err(|e| e.to_string())?;
            let estimate_flow_rgb8 = *bridge_lib
                .get::<FnEstimateFlowRgb8>(b"motiq_ncnn_rife_estimate_flow_rgb8\0")
                .map_err(|e| e.to_string())?;
            let shutdown = *bridge_lib
                .get::<FnShutdown>(b"motiq_ncnn_shutdown\0")
                .map_err(|e| e.to_string())?;

            Ok(NcnnApi {
                _crt_libs: crt_libs,
                _ncnn_lib: ncnn_lib,
                _bridge_lib: bridge_lib,
                dll_path: bridge_path,
                gpu_count,
                default_gpu,
                gpu_name,
                rife_create,
                rife_destroy,
                supports_flow_head,
                interpolate_rgb8,
                estimate_flow_rgb8,
                shutdown,
            })
        }
    });

    match entry {
        Ok(api) => Ok(api),
        Err(msg) => Err(InferError::VulkanNcnn(msg.clone())),
    }
}

#[derive(Debug, Clone)]
pub struct VulkanNcnnStatus {
    pub available: bool,
    pub dll_path: Option<String>,
    pub device_name: Option<String>,
    pub detail: String,
}

pub fn shutdown_vulkan_ncnn() {
    if let Some(Ok(api)) = SHARED_NCNN_API.get() {
        unsafe {
            (api.shutdown)();
        }
    }
}

pub fn probe_vulkan_ncnn() -> VulkanNcnnStatus {
    match load_ncnn_api() {
        Ok(api) => unsafe {
            let count = (api.gpu_count)();
            if count <= 0 {
                return VulkanNcnnStatus {
                    available: false,
                    dll_path: Some(api.dll_path.to_string_lossy().to_string()),
                    device_name: None,
                    detail: "ncnn loaded, no Vulkan GPU found".to_string(),
                };
            }
            let def_idx = (api.default_gpu)().max(0);
            let mut name_buf = [0 as c_char; 256];
            let name = if (api.gpu_name)(def_idx, name_buf.as_mut_ptr(), 256) == 0 {
                CStr::from_ptr(name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                "Vulkan GPU".to_string()
            };
            VulkanNcnnStatus {
                available: true,
                dll_path: Some(api.dll_path.to_string_lossy().to_string()),
                device_name: Some(name.clone()),
                detail: format!("Vulkan FP16 GPU compute ({name})"),
            }
        },
        Err(err) => VulkanNcnnStatus {
            available: false,
            dll_path: None,
            device_name: None,
            detail: err.to_string(),
        },
    }
}

/// Cached bilateral-smoothed optical flow and occlusion mask estimated once at `t = 0.5`
/// for a source frame pair `(frame_a, frame_b)`. Reusing and advecting this midpoint field
/// across arbitrary intermediate timesteps eliminates RIFE per-`t` mask/flow wobbling while
/// avoiding redundant GPU passes on 3x..16x renders.
#[derive(Debug, Clone)]
pub struct MidpointFlow {
    pub sw: usize,
    pub sh: usize,
    pub fx0: Vec<f32>,
    pub fy0: Vec<f32>,
    pub fx1: Vec<f32>,
    pub fy1: Vec<f32>,
    pub mask: Vec<f32>,
}

/// Thread-safe (`Send + Sync`) Vulkan FP16 RIFE engine backed by Tencent `ncnn`.
/// Multiple pipeline worker threads can call `interpolate_concurrent` simultaneously
/// to saturate hardware Vulkan compute queues while `rayon` warps full-resolution frames.
pub struct RifeVulkanEngine {
    api: &'static NcnnApi,
    ctx: *mut MotiqNcnnRifeOpaque,
    provider_label: String,
    descriptor: FrameDescriptor,
    flow_scale: f32,
    scaled_w: usize,
    scaled_h: usize,
    use_flow_head: bool,
    tta_ensemble: bool,
}

unsafe impl Send for RifeVulkanEngine {}
unsafe impl Sync for RifeVulkanEngine {}

impl Drop for RifeVulkanEngine {
    fn drop(&mut self) {
        if !self.ctx.is_null() {
            unsafe {
                (self.api.rife_destroy)(self.ctx);
            }
            self.ctx = std::ptr::null_mut();
        }
    }
}

pub fn compute_scaled_dims(width: u32, height: u32, flow_scale: f32) -> (usize, usize, f32) {
    let clamped = flow_scale.clamp(0.25, 1.0);
    if clamped >= 0.99 {
        return (width as usize, height as usize, 1.0);
    }
    let sw = (((width as f32) * clamped).round() as usize).max(64) & !1;
    let sh = (((height as f32) * clamped).round() as usize).max(64) & !1;
    (sw, sh, clamped)
}

impl RifeVulkanEngine {
    pub fn load(
        model_dir: &Path,
        descriptor: FrameDescriptor,
        padding_multiple: usize,
        flow_scale: f32,
        fp16_arithmetic: bool,
        tta_ensemble: bool,
        cpu_threads: usize,
    ) -> Result<Self, InferError> {
        if !model_dir.join("flownet.param").is_file() || !model_dir.join("flownet.bin").is_file() {
            return Err(InferError::ModelNotFound(model_dir.to_path_buf()));
        }

        let api = load_ncnn_api()?;
        let mut wide_dir: Vec<u16> = model_dir.as_os_str().encode_wide().collect();
        wide_dir.push(0);

        let mut err_buf = [0 as c_char; 512];
        let gpuid = unsafe { (api.default_gpu)() };
        if gpuid < 0 {
            return Err(InferError::VulkanNcnn(
                "no Vulkan GPU device available".to_string(),
            ));
        }

        let ctx = unsafe {
            (api.rife_create)(
                wide_dir.as_ptr(),
                gpuid,
                cpu_threads as c_int,
                padding_multiple.max(32) as c_int,
                i32::from(fp16_arithmetic),
                err_buf.as_mut_ptr(),
                err_buf.len() as c_int,
            )
        };

        if ctx.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned() };
            return Err(InferError::VulkanNcnn(if msg.is_empty() {
                format!("failed to initialize Vulkan RIFE model at {}", model_dir.display())
            } else {
                msg
            }));
        }

        let mut gpu_name_buf = [0 as c_char; 256];
        let gpu_name = unsafe {
            if (api.gpu_name)(gpuid, gpu_name_buf.as_mut_ptr(), 256) == 0 {
                CStr::from_ptr(gpu_name_buf.as_ptr())
                    .to_string_lossy()
                    .into_owned()
            } else {
                "Vulkan GPU".to_string()
            }
        };

        let supports_flow = unsafe { (api.supports_flow_head)(ctx) != 0 };
        let (scaled_w, scaled_h, eff_scale) =
            compute_scaled_dims(descriptor.width, descriptor.height, flow_scale);
        // Always route flow-head-capable models through midpoint flow caching + advected
        // linear-t warping (including 100% High mode) so high multipliers stay smooth and fast.
        let use_flow_head = supports_flow;

        let provider_label = if use_flow_head && eff_scale < 0.99 {
            format!("Vulkan FP16 ({gpu_name}, flow {:.2}x)", eff_scale)
        } else {
            format!("Vulkan FP16 ({gpu_name})")
        };

        Ok(Self {
            api,
            ctx,
            provider_label,
            descriptor,
            flow_scale: eff_scale,
            scaled_w,
            scaled_h,
            use_flow_head,
            tta_ensemble,
        })
    }

    pub fn provider_name(&self) -> &str {
        &self.provider_label
    }

    pub fn uses_scaled_flow(&self) -> bool {
        self.use_flow_head
    }

    pub fn scaled_dimensions(&self) -> (usize, usize) {
        (self.scaled_w, self.scaled_h)
    }

    pub fn flow_scale(&self) -> f32 {
        self.flow_scale
    }

    /// Pre-downsamples an input frame to `(scaled_w, scaled_h)` RGB8 once so multiple
    /// intermediate timesteps (e.g. 2x..16x) reuse the exact same downsampled buffer.
    pub fn prepare_scaled_rgb8(&self, frame: &PooledFrame) -> Vec<u8> {
        let mut out = vec![0u8; self.scaled_w * self.scaled_h * 3];
        downsample_frame_to_rgb8(frame, self.scaled_w, self.scaled_h, &mut out);
        out
    }

    /// Estimates the symmetric midpoint (`t = 0.5`) optical flow and occlusion mask once per
    /// source pair `(frame_a, frame_b)` and applies edge-preserving bilateral smoothing.
    pub fn estimate_midpoint_flow(
        &self,
        frame_a: &PooledFrame,
        scaled_a: Option<&[u8]>,
        frame_b: &PooledFrame,
        scaled_b: Option<&[u8]>,
    ) -> Result<MidpointFlow, InferError> {
        let sw = self.scaled_w;
        let sh = self.scaled_h;
        let owned_a;
        let owned_b;
        let s_a: &[u8] = match scaled_a {
            Some(buf) if buf.len() == sw * sh * 3 => buf,
            _ => {
                owned_a = self.prepare_scaled_rgb8(frame_a);
                &owned_a
            }
        };
        let s_b: &[u8] = match scaled_b {
            Some(buf) if buf.len() == sw * sh * 3 => buf,
            _ => {
                owned_b = self.prepare_scaled_rgb8(frame_b);
                &owned_b
            }
        };

        let plane = sw * sh;
        let mut flow0 = vec![0.0f32; plane * 2];
        let mut flow1 = vec![0.0f32; plane * 2];
        let mut mask = vec![0.0f32; plane];

        let rc = unsafe {
            (self.api.estimate_flow_rgb8)(
                self.ctx,
                s_a.as_ptr(),
                s_b.as_ptr(),
                sw as c_int,
                sh as c_int,
                0.5,
                flow0.as_mut_ptr(),
                flow1.as_mut_ptr(),
                mask.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(InferError::VulkanNcnn(format!(
                "Vulkan RIFE midpoint flow estimation failed with code {rc}"
            )));
        }

        if self.tta_ensemble {
            let flip_sa = flip_rgb8_horizontal(s_a, sw, sh);
            let flip_sb = flip_rgb8_horizontal(s_b, sw, sh);
            let mut f0_flip = vec![0.0f32; plane * 2];
            let mut f1_flip = vec![0.0f32; plane * 2];
            let mut m_flip = vec![0.0f32; plane];

            let rc2 = unsafe {
                (self.api.estimate_flow_rgb8)(
                    self.ctx,
                    flip_sa.as_ptr(),
                    flip_sb.as_ptr(),
                    sw as c_int,
                    sh as c_int,
                    0.5,
                    f0_flip.as_mut_ptr(),
                    f1_flip.as_mut_ptr(),
                    m_flip.as_mut_ptr(),
                )
            };
            if rc2 == 0 {
                for y in 0..sh {
                    let row = y * sw;
                    for x in 0..sw {
                        let mx = sw - 1 - x;
                        flow0[row + x] = 0.5 * (flow0[row + x] - f0_flip[row + mx]);
                        flow0[plane + row + x] =
                            0.5 * (flow0[plane + row + x] + f0_flip[plane + row + mx]);
                        flow1[row + x] = 0.5 * (flow1[row + x] - f1_flip[row + mx]);
                        flow1[plane + row + x] =
                            0.5 * (flow1[plane + row + x] + f1_flip[plane + row + mx]);
                        mask[row + x] = 0.5 * (mask[row + x] + m_flip[row + mx]);
                    }
                }
            }
        }

        // Smooth midpoint flow once per pair with a tighter range sigma so hard motion
        // boundaries stay sharp without flattening subtle motion at small timesteps.
        let fx0 = bilateral_smooth_plane(&flow0[0..plane], sw, sh, 1.0);
        let fy0 = bilateral_smooth_plane(&flow0[plane..plane * 2], sw, sh, 1.0);
        let fx1 = bilateral_smooth_plane(&flow1[0..plane], sw, sh, 1.0);
        let fy1 = bilateral_smooth_plane(&flow1[plane..plane * 2], sw, sh, 1.0);

        Ok(MidpointFlow {
            sw,
            sh,
            fx0,
            fy0,
            fx1,
            fy1,
            mask,
        })
    }

    /// Warps a full-resolution frame at `timestep` using a cached `MidpointFlow`,
    /// advecting the midpoint flow and occlusion mask along velocity `(b1 - b0)` so
    /// motion speed stays linear and silhouettes stay locked across `t in (0, 1)`.
    pub fn warp_from_midpoint_flow(
        &self,
        frame_a: &PooledFrame,
        frame_b: &PooledFrame,
        flow: &MidpointFlow,
        timestep: f32,
        output: &mut PooledFrame,
    ) {
        let t = timestep.clamp(0.0, 1.0);
        let w = self.descriptor.width as usize;
        let h = self.descriptor.height as usize;

        if (t - 0.5).abs() <= 1e-4 {
            warp_full_res_with_scaled_flow(
                frame_a.as_slice(),
                frame_b.as_slice(),
                w,
                h,
                self.descriptor.format,
                &flow.fx0,
                &flow.fy0,
                &flow.fx1,
                &flow.fy1,
                &flow.mask,
                flow.sw,
                flow.sh,
                t,
                output.as_mut_slice(),
            );
            return;
        }

        let adv = advect_midpoint_flow(flow, t);
        warp_full_res_with_scaled_flow(
            frame_a.as_slice(),
            frame_b.as_slice(),
            w,
            h,
            self.descriptor.format,
            &adv.fx0,
            &adv.fy0,
            &adv.fx1,
            &adv.fy1,
            &adv.mask,
            adv.sw,
            adv.sh,
            t,
            output.as_mut_slice(),
        );
    }

    /// Thread-safe concurrent interpolation entry point (`&self`).
    pub fn interpolate_with_scaled(
        &self,
        frame_a: &PooledFrame,
        scaled_a: Option<&[u8]>,
        frame_b: &PooledFrame,
        scaled_b: Option<&[u8]>,
        timestep: f32,
        output: &mut PooledFrame,
    ) -> Result<(), InferError> {
        let t = timestep.clamp(0.0, 1.0);
        let w = self.descriptor.width as usize;
        let h = self.descriptor.height as usize;

        if !self.use_flow_head && self.descriptor.format == PixelFormat::Rgb8 {
            if !self.tta_ensemble {
                let rc = unsafe {
                    (self.api.interpolate_rgb8)(
                        self.ctx,
                        frame_a.as_slice().as_ptr(),
                        frame_b.as_slice().as_ptr(),
                        output.as_mut_slice().as_mut_ptr(),
                        w as c_int,
                        h as c_int,
                        t,
                    )
                };
                if rc != 0 {
                    return Err(InferError::VulkanNcnn(format!(
                        "Vulkan RIFE full-res pass failed with code {rc}"
                    )));
                }
                return Ok(());
            }

            // TTA horizontal flip ensemble pass at full resolution
            let mut pass1 = vec![0u8; w * h * 3];
            let rc1 = unsafe {
                (self.api.interpolate_rgb8)(
                    self.ctx,
                    frame_a.as_slice().as_ptr(),
                    frame_b.as_slice().as_ptr(),
                    pass1.as_mut_ptr(),
                    w as c_int,
                    h as c_int,
                    t,
                )
            };
            if rc1 != 0 {
                return Err(InferError::VulkanNcnn(format!(
                    "Vulkan RIFE TTA pass 1 failed with code {rc1}"
                )));
            }

            let flip_a = flip_rgb8_horizontal(frame_a.as_slice(), w, h);
            let flip_b = flip_rgb8_horizontal(frame_b.as_slice(), w, h);
            let mut pass2_flip = vec![0u8; w * h * 3];
            let rc2 = unsafe {
                (self.api.interpolate_rgb8)(
                    self.ctx,
                    flip_a.as_ptr(),
                    flip_b.as_ptr(),
                    pass2_flip.as_mut_ptr(),
                    w as c_int,
                    h as c_int,
                    t,
                )
            };
            if rc2 != 0 {
                return Err(InferError::VulkanNcnn(format!(
                    "Vulkan RIFE TTA pass 2 failed with code {rc2}"
                )));
            }

            let dst = output.as_mut_slice();
            dst.par_chunks_mut(w * 3)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let row1 = &pass1[y * w * 3..(y + 1) * w * 3];
                    let row2 = &pass2_flip[y * w * 3..(y + 1) * w * 3];
                    for x in 0..w {
                        let mx = w - 1 - x;
                        dst_row[x * 3] =
                            ((u16::from(row1[x * 3]) + u16::from(row2[mx * 3]) + 1) >> 1) as u8;
                        dst_row[x * 3 + 1] = ((u16::from(row1[x * 3 + 1])
                            + u16::from(row2[mx * 3 + 1])
                            + 1)
                            >> 1) as u8;
                        dst_row[x * 3 + 2] = ((u16::from(row1[x * 3 + 2])
                            + u16::from(row2[mx * 3 + 2])
                            + 1)
                            >> 1) as u8;
                    }
                });
            return Ok(());
        }

        let flow = self.estimate_midpoint_flow(frame_a, scaled_a, frame_b, scaled_b)?;
        self.warp_from_midpoint_flow(frame_a, frame_b, &flow, t, output);
        Ok(())
    }
}

#[inline(always)]
fn sample_plane_bilinear(plane: &[f32], sw: usize, sh: usize, qx: f32, qy: f32) -> f32 {
    let cx = qx.clamp(0.0, (sw - 1) as f32);
    let cy = qy.clamp(0.0, (sh - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let x1 = (x0 + 1).min(sw - 1);
    let y1 = (y0 + 1).min(sh - 1);
    let wx = cx - x0 as f32;
    let wy = cy - y0 as f32;
    let r0 = y0 * sw;
    let r1 = y1 * sw;
    let top = plane[r0 + x0] + (plane[r0 + x1] - plane[r0 + x0]) * wx;
    let bot = plane[r1 + x0] + (plane[r1 + x1] - plane[r1 + x0]) * wx;
    top + (bot - top) * wy
}

/// Advects a `t = 0.5` flow field to arbitrary `timestep` with smooth occlusion-aware blending.
pub fn advect_midpoint_flow(mid: &MidpointFlow, timestep: f32) -> MidpointFlow {
    let sw = mid.sw;
    let sh = mid.sh;
    let plane = sw * sh;
    let t = timestep.clamp(0.0, 1.0);
    let s0 = t * 2.0;
    let s1 = (1.0 - t) * 2.0;
    let shift = 0.5 - t;
    let max_x = (sw - 1) as f32;
    let max_y = (sh - 1) as f32;
    let blend_left = t <= 0.5;
    let u_left = t * 2.0;
    let u_right = (1.0 - t) * 2.0;

    let mut fx0 = vec![0.0f32; plane];
    let mut fy0 = vec![0.0f32; plane];
    let mut fx1 = vec![0.0f32; plane];
    let mut fy1 = vec![0.0f32; plane];
    let mut mask = vec![0.0f32; plane];

    fx0.par_chunks_mut(sw)
        .zip(fy0.par_chunks_mut(sw))
        .zip(fx1.par_chunks_mut(sw))
        .zip(fy1.par_chunks_mut(sw))
        .zip(mask.par_chunks_mut(sw))
        .enumerate()
        .for_each(|(y, ((((ox0, oy0), ox1), oy1), om))| {
            let row = y * sw;
            let yf = y as f32;
            for x in 0..sw {
                let idx = row + x;
                let vx = (mid.fx1[idx] - mid.fx0[idx]).clamp(-256.0, 256.0);
                let vy = (mid.fy1[idx] - mid.fy0[idx]).clamp(-256.0, 256.0);
                let qx = (x as f32 + shift * vx).clamp(0.0, max_x);
                let qy = (yf + shift * vy).clamp(0.0, max_y);

                ox0[x] = sample_plane_bilinear(&mid.fx0, sw, sh, qx, qy) * s0;
                oy0[x] = sample_plane_bilinear(&mid.fy0, sw, sh, qx, qy) * s0;
                ox1[x] = sample_plane_bilinear(&mid.fx1, sw, sh, qx, qy) * s1;
                oy1[x] = sample_plane_bilinear(&mid.fy1, sw, sh, qx, qy) * s1;
                let bm = sample_plane_bilinear(&mid.mask, sw, sh, qx, qy).clamp(0.0, 1.0);
                om[x] = if blend_left {
                    1.0 - u_left * (1.0 - bm)
                } else {
                    u_right * bm
                };
            }
        });

    MidpointFlow {
        sw,
        sh,
        fx0,
        fy0,
        fx1,
        fy1,
        mask,
    }
}

fn flip_rgb8_horizontal(src: &[u8], w: usize, h: usize) -> Vec<u8> {
    let mut dst = vec![0u8; w * h * 3];
    for y in 0..h {
        let srow = &src[y * w * 3..(y + 1) * w * 3];
        let drow = &mut dst[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let mx = w - 1 - x;
            drow[x * 3] = srow[mx * 3];
            drow[x * 3 + 1] = srow[mx * 3 + 1];
            drow[x * 3 + 2] = srow[mx * 3 + 2];
        }
    }
    dst
}

/// Parallel anti-aliased area-averaging downsampler from any `PixelFormat` to packed `RGB8`.
/// Avoids high-frequency aliasing on thin lines/particles before optical flow estimation.
pub fn downsample_frame_to_rgb8(frame: &PooledFrame, sw: usize, sh: usize, dst_rgb8: &mut [u8]) {
    let w = frame.descriptor.width as usize;
    let h = frame.descriptor.height as usize;
    let src = frame.as_slice();
    let fmt = frame.descriptor.format;

    if sw == w && sh == h && fmt == PixelFormat::Rgb8 {
        dst_rgb8.copy_from_slice(src);
        return;
    }

    let scale_x = w as f32 / sw as f32;
    let scale_y = h as f32 / sh as f32;

    if scale_x > 1.25 || scale_y > 1.25 {
        dst_rgb8
            .par_chunks_mut(sw * 3)
            .enumerate()
            .for_each(|(sy, dst_row)| {
                let y0_f = sy as f32 * scale_y;
                let y1_f = ((sy + 1) as f32 * scale_y).min(h as f32);
                let iy0 = (y0_f.floor() as usize).min(h - 1);
                let iy1 = (y1_f.ceil() as usize).clamp(iy0 + 1, h);

                for sx in 0..sw {
                    let x0_f = sx as f32 * scale_x;
                    let x1_f = ((sx + 1) as f32 * scale_x).min(w as f32);
                    let ix0 = (x0_f.floor() as usize).min(w - 1);
                    let ix1 = (x1_f.ceil() as usize).clamp(ix0 + 1, w);

                    let mut acc = [0.0f32; 3];
                    let mut wsum = 0.0f32;
                    for y in iy0..iy1 {
                        let wy = ((y + 1) as f32).min(y1_f) - (y as f32).max(y0_f);
                        if wy <= 0.0 {
                            continue;
                        }
                        for x in ix0..ix1 {
                            let wx = ((x + 1) as f32).min(x1_f) - (x as f32).max(x0_f);
                            if wx <= 0.0 {
                                continue;
                            }
                            let wt = wx * wy;
                            let rgb = read_rgb_norm_255(src, fmt, w, x, y);
                            acc[0] += rgb[0] * wt;
                            acc[1] += rgb[1] * wt;
                            acc[2] += rgb[2] * wt;
                            wsum += wt;
                        }
                    }
                    let inv = if wsum > 0.0 { 1.0 / wsum } else { 1.0 };
                    dst_row[sx * 3] = (acc[0] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[sx * 3 + 1] = (acc[1] * inv + 0.5).clamp(0.0, 255.0) as u8;
                    dst_row[sx * 3 + 2] = (acc[2] * inv + 0.5).clamp(0.0, 255.0) as u8;
                }
            });
        return;
    }

    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;

    dst_rgb8
        .par_chunks_mut(sw * 3)
        .enumerate()
        .for_each(|(sy, dst_row)| {
            let fy = ((sy as f32 + 0.5) * scale_y - 0.5).max(0.0);
            let y0 = (fy.floor() as isize).clamp(0, max_y) as usize;
            let y1 = (y0 + 1).min(h - 1);
            let wy = fy - y0 as f32;

            for sx in 0..sw {
                let fx = ((sx as f32 + 0.5) * scale_x - 0.5).max(0.0);
                let x0 = (fx.floor() as isize).clamp(0, max_x) as usize;
                let x1 = (x0 + 1).min(w - 1);
                let wx = fx - x0 as f32;

                let c00 = read_rgb_norm_255(src, fmt, w, x0, y0);
                let c10 = read_rgb_norm_255(src, fmt, w, x1, y0);
                let c01 = read_rgb_norm_255(src, fmt, w, x0, y1);
                let c11 = read_rgb_norm_255(src, fmt, w, x1, y1);

                for ch in 0..3 {
                    let top = c00[ch] + (c10[ch] - c00[ch]) * wx;
                    let bot = c01[ch] + (c11[ch] - c01[ch]) * wx;
                    let val = top + (bot - top) * wy;
                    dst_row[sx * 3 + ch] = (val + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        });
}

/// Edge-preserving 3x3 bilateral smoother for low-resolution optical flow planes.
/// Dampens small high-frequency flow jitter while preserving hard motion boundaries.
fn bilateral_smooth_plane(src: &[f32], sw: usize, sh: usize, sigma_range: f32) -> Vec<f32> {
    if sw < 3 || sh < 3 {
        return src.to_vec();
    }
    let inv_two_sigma2 = 1.0 / (2.0 * sigma_range * sigma_range);
    let mut dst = vec![0.0f32; sw * sh];

    const K: [f32; 3] = [0.25, 0.5, 0.25];
    dst.par_chunks_mut(sw).enumerate().for_each(|(y, out_row)| {
        let y_prev = y.saturating_sub(1);
        let y_next = (y + 1).min(sh - 1);
        let rows = [
            &src[y_prev * sw..(y_prev + 1) * sw],
            &src[y * sw..(y + 1) * sw],
            &src[y_next * sw..(y_next + 1) * sw],
        ];
        let curr = rows[1];

        for x in 0..sw {
            let x_prev = x.saturating_sub(1);
            let x_next = (x + 1).min(sw - 1);
            let center = curr[x];

            // Center tap has diff == 0 and range weight == 1.0.
            let mut sum = center * 0.25;
            let mut wsum = 0.25f32;

            for (ky, row) in rows.iter().enumerate() {
                let wy = K[ky];
                let xs = [x_prev, x, x_next];
                for (kx, &xx) in xs.iter().enumerate() {
                    if ky == 1 && kx == 1 {
                        continue;
                    }
                    let val = row[xx];
                    let diff = val - center;
                    let u = diff * diff * inv_two_sigma2;
                    if u < 9.0 {
                        let w = wy * K[kx] * (-u).exp();
                        sum += val * w;
                        wsum += w;
                    }
                }
            }

            out_row[x] = sum / wsum;
        }
    });

    dst
}

#[inline(always)]
fn read_rgb_norm_255(src: &[u8], fmt: PixelFormat, w: usize, x: usize, y: usize) -> [f32; 3] {
    match fmt {
        PixelFormat::Rgb8 => {
            let i = (y * w + x) * 3;
            [
                f32::from(src[i]),
                f32::from(src[i + 1]),
                f32::from(src[i + 2]),
            ]
        }
        PixelFormat::Rgba8 => {
            let i = (y * w + x) * 4;
            [
                f32::from(src[i]),
                f32::from(src[i + 1]),
                f32::from(src[i + 2]),
            ]
        }
        PixelFormat::Rgb16 => {
            let i = (y * w + x) * 6;
            const S: f32 = 255.0 / 65535.0;
            [
                f32::from(u16::from_le_bytes([src[i], src[i + 1]])) * S,
                f32::from(u16::from_le_bytes([src[i + 2], src[i + 3]])) * S,
                f32::from(u16::from_le_bytes([src[i + 4], src[i + 5]])) * S,
            ]
        }
        PixelFormat::Rgba16 => {
            let i = (y * w + x) * 8;
            const S: f32 = 255.0 / 65535.0;
            [
                f32::from(u16::from_le_bytes([src[i], src[i + 1]])) * S,
                f32::from(u16::from_le_bytes([src[i + 2], src[i + 3]])) * S,
                f32::from(u16::from_le_bytes([src[i + 4], src[i + 5]])) * S,
            ]
        }
    }
}

/// Cubic B-spline weights for C2-smooth, zero-ringing upsampling of optical flow & masks.
#[inline(always)]
fn bspline_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let w0 = (1.0 - t) * (1.0 - t) * (1.0 - t) * (1.0 / 6.0);
    let w1 = (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0);
    let w2 = (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0);
    let w3 = t3 * (1.0 / 6.0);
    [w0, w1, w2, w3]
}

#[inline(always)]
fn fill_bspline_row_blend(
    plane: &[f32],
    y_off: [usize; 4],
    wy: [f32; 4],
    scale: f32,
    dst: &mut [f32],
) {
    let n = dst.len();
    let r0 = &plane[y_off[0]..y_off[0] + n];
    let r1 = &plane[y_off[1]..y_off[1] + n];
    let r2 = &plane[y_off[2]..y_off[2] + n];
    let r3 = &plane[y_off[3]..y_off[3] + n];
    let w0 = wy[0] * scale;
    let w1 = wy[1] * scale;
    let w2 = wy[2] * scale;
    let w3 = wy[3] * scale;
    for i in 0..n {
        dst[i] = r0[i] * w0 + r1[i] * w1 + r2[i] * w2 + r3[i] * w3;
    }
}

#[inline(always)]
fn eval_bspline_1d(row: &[f32], xi: [usize; 4], wx: [f32; 4]) -> f32 {
    row[xi[0]] * wx[0] + row[xi[1]] * wx[1] + row[xi[2]] * wx[2] + row[xi[3]] * wx[3]
}

struct FlowRowScratch {
    fx0: Vec<f32>,
    fy0: Vec<f32>,
    fx1: Vec<f32>,
    fy1: Vec<f32>,
    mask: Vec<f32>,
}

impl FlowRowScratch {
    fn new(sw: usize) -> Self {
        Self {
            fx0: vec![0.0; sw],
            fy0: vec![0.0; sw],
            fx1: vec![0.0; sw],
            fy1: vec![0.0; sw],
            mask: vec![0.0; sw],
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline(always)]
    fn blend_row(
        &mut self,
        fx0_plane: &[f32],
        fy0_plane: &[f32],
        fx1_plane: &[f32],
        fy1_plane: &[f32],
        mask_plane: &[f32],
        y_off: [usize; 4],
        wy: [f32; 4],
        to_full_x: f32,
        to_full_y: f32,
    ) {
        fill_bspline_row_blend(fx0_plane, y_off, wy, to_full_x, &mut self.fx0);
        fill_bspline_row_blend(fy0_plane, y_off, wy, to_full_y, &mut self.fy0);
        fill_bspline_row_blend(fx1_plane, y_off, wy, to_full_x, &mut self.fx1);
        fill_bspline_row_blend(fy1_plane, y_off, wy, to_full_y, &mut self.fy1);
        fill_bspline_row_blend(mask_plane, y_off, wy, 1.0, &mut self.mask);
    }
}

#[inline(always)]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    ]
}

/// Clamped Catmull-Rom RGB8 sampler: preserves full native sharpness without bright-line halos.
#[inline(always)]
fn sample_rgb8_bicubic_clamped(src: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 3] {
    let max_x_f = (w - 1) as f32;
    let max_y_f = (h - 1) as f32;
    let cx = sx.clamp(0.0, max_x_f);
    let cy = sy.clamp(0.0, max_y_f);
    let ix = cx as isize;
    let iy = cy as isize;
    let wx = catmull_rom_weights(cx - ix as f32);
    let wy = catmull_rom_weights(cy - iy as f32);
    let stride = w * 3;

    // Fast branchless interior path (covers >99% of pixels).
    if ix >= 1 && ix + 2 < w as isize && iy >= 1 && iy + 2 < h as isize {
        let base_x = (ix as usize - 1) * 3;
        let y0 = (iy as usize - 1) * stride + base_x;
        let r0 = &src[y0..y0 + 12];
        let r1 = &src[y0 + stride..y0 + stride + 12];
        let r2 = &src[y0 + stride * 2..y0 + stride * 2 + 12];
        let r3 = &src[y0 + stride * 3..y0 + stride * 3 + 12];

        let mut out = [0.0f32; 3];
        for c in 0..3 {
            let s0 = f32::from(r0[c]) * wx[0]
                + f32::from(r0[c + 3]) * wx[1]
                + f32::from(r0[c + 6]) * wx[2]
                + f32::from(r0[c + 9]) * wx[3];
            let s1 = f32::from(r1[c]) * wx[0]
                + f32::from(r1[c + 3]) * wx[1]
                + f32::from(r1[c + 6]) * wx[2]
                + f32::from(r1[c + 9]) * wx[3];
            let s2 = f32::from(r2[c]) * wx[0]
                + f32::from(r2[c + 3]) * wx[1]
                + f32::from(r2[c + 6]) * wx[2]
                + f32::from(r2[c + 9]) * wx[3];
            let s3 = f32::from(r3[c]) * wx[0]
                + f32::from(r3[c + 3]) * wx[1]
                + f32::from(r3[c + 6]) * wx[2]
                + f32::from(r3[c + 9]) * wx[3];
            let val = s0 * wy[0] + s1 * wy[1] + s2 * wy[2] + s3 * wy[3];

            let p00 = f32::from(r1[c + 3]);
            let p10 = f32::from(r1[c + 6]);
            let p01 = f32::from(r2[c + 3]);
            let p11 = f32::from(r2[c + 6]);
            let lo = p00.min(p10).min(p01).min(p11);
            let hi = p00.max(p10).max(p01).max(p11);
            out[c] = val.clamp(lo, hi);
        }
        return out;
    }

    let max_x = (w - 1) as isize;
    let max_y = (h - 1) as isize;
    let xs = [
        (ix - 1).clamp(0, max_x) as usize * 3,
        ix.clamp(0, max_x) as usize * 3,
        (ix + 1).clamp(0, max_x) as usize * 3,
        (ix + 2).clamp(0, max_x) as usize * 3,
    ];
    let r0 = &src[(iy - 1).clamp(0, max_y) as usize * stride..];
    let r1 = &src[iy.clamp(0, max_y) as usize * stride..];
    let r2 = &src[(iy + 1).clamp(0, max_y) as usize * stride..];
    let r3 = &src[(iy + 2).clamp(0, max_y) as usize * stride..];

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let s0 = f32::from(r0[xs[0] + c]) * wx[0]
            + f32::from(r0[xs[1] + c]) * wx[1]
            + f32::from(r0[xs[2] + c]) * wx[2]
            + f32::from(r0[xs[3] + c]) * wx[3];
        let s1 = f32::from(r1[xs[0] + c]) * wx[0]
            + f32::from(r1[xs[1] + c]) * wx[1]
            + f32::from(r1[xs[2] + c]) * wx[2]
            + f32::from(r1[xs[3] + c]) * wx[3];
        let s2 = f32::from(r2[xs[0] + c]) * wx[0]
            + f32::from(r2[xs[1] + c]) * wx[1]
            + f32::from(r2[xs[2] + c]) * wx[2]
            + f32::from(r2[xs[3] + c]) * wx[3];
        let s3 = f32::from(r3[xs[0] + c]) * wx[0]
            + f32::from(r3[xs[1] + c]) * wx[1]
            + f32::from(r3[xs[2] + c]) * wx[2]
            + f32::from(r3[xs[3] + c]) * wx[3];
        let val = s0 * wy[0] + s1 * wy[1] + s2 * wy[2] + s3 * wy[3];

        // Anti-ringing clamp against the 2x2 inner support neighborhood
        let p00 = f32::from(r1[xs[1] + c]);
        let p10 = f32::from(r1[xs[2] + c]);
        let p01 = f32::from(r2[xs[1] + c]);
        let p11 = f32::from(r2[xs[2] + c]);
        let lo = p00.min(p10).min(p01).min(p11);
        let hi = p00.max(p10).max(p01).max(p11);
        out[c] = val.clamp(lo, hi);
    }
    out
}

/// Parallel full-resolution backward warper using scaled optical flow + occlusion mask.
/// Uses C2-smooth cubic B-spline flow upsampling and clamped Catmull-Rom image warping
/// for silky-smooth motion without jagged edges or ringing.
#[allow(clippy::too_many_arguments)]
pub fn warp_full_res_with_scaled_flow(
    src_a: &[u8],
    src_b: &[u8],
    w: usize,
    h: usize,
    format: PixelFormat,
    fx0_plane: &[f32],
    fy0_plane: &[f32],
    fx1_plane: &[f32],
    fy1_plane: &[f32],
    mask_plane: &[f32],
    sw: usize,
    sh: usize,
    timestep: f32,
    dst: &mut [u8],
) {
    let to_flow_x = sw as f32 / w as f32;
    let to_flow_y = sh as f32 / h as f32;
    let to_full_x = w as f32 / sw as f32;
    let to_full_y = h as f32 / sh as f32;
    let flow_max_x = (sw - 1) as isize;
    let flow_max_y = (sh - 1) as isize;

    // Precompute horizontal cubic B-spline flow indices and weights once per frame.
    let mut fx_idx = Vec::with_capacity(w);
    let mut fx_w = Vec::with_capacity(w);
    for x in 0..w {
        let u = ((x as f32 + 0.5) * to_flow_x - 0.5).clamp(0.0, (sw - 1) as f32);
        let iu = u as isize;
        let fu = u - iu as f32;
        fx_idx.push([
            (iu - 1).clamp(0, flow_max_x) as usize,
            iu.clamp(0, flow_max_x) as usize,
            (iu + 1).clamp(0, flow_max_x) as usize,
            (iu + 2).clamp(0, flow_max_x) as usize,
        ]);
        fx_w.push(bspline_weights(fu));
    }

    match format {
        PixelFormat::Rgb8 => {
            dst.par_chunks_mut(w * 3)
                .enumerate()
                .for_each_init(
                    || FlowRowScratch::new(sw),
                    |row, (y, dst_row)| {
                        let v = ((y as f32 + 0.5) * to_flow_y - 0.5).clamp(0.0, (sh - 1) as f32);
                        let iv = v as isize;
                        let y_off = [
                            (iv - 1).clamp(0, flow_max_y) as usize * sw,
                            iv.clamp(0, flow_max_y) as usize * sw,
                            (iv + 1).clamp(0, flow_max_y) as usize * sw,
                            (iv + 2).clamp(0, flow_max_y) as usize * sw,
                        ];
                        let wy = bspline_weights(v - iv as f32);
                        row.blend_row(
                            fx0_plane, fy0_plane, fx1_plane, fy1_plane, mask_plane, y_off, wy,
                            to_full_x, to_full_y,
                        );
                        let yf = y as f32;

                        let row_base = y * w * 3;
                        for x in 0..w {
                            let xi = fx_idx[x];
                            let wx = fx_w[x];
                            let dx0 = eval_bspline_1d(&row.fx0, xi, wx);
                            let dy0 = eval_bspline_1d(&row.fy0, xi, wx);
                            let dx1 = eval_bspline_1d(&row.fx1, xi, wx);
                            let dy1 = eval_bspline_1d(&row.fy1, xi, wx);
                            let m = eval_bspline_1d(&row.mask, xi, wx).clamp(0.0, 1.0);

                            let p = x * 3;
                            let sp = row_base + p;
                            // Fast path for stationary pixels (zero Catmull-Rom taps needed).
                            if dx0.abs() < 0.01
                                && dy0.abs() < 0.01
                                && dx1.abs() < 0.01
                                && dy1.abs() < 0.01
                            {
                                let inv_m = 1.0 - m;
                                dst_row[p] = (f32::from(src_a[sp]) * m
                                    + f32::from(src_b[sp]) * inv_m
                                    + 0.5)
                                    .clamp(0.0, 255.0)
                                    as u8;
                                dst_row[p + 1] = (f32::from(src_a[sp + 1]) * m
                                    + f32::from(src_b[sp + 1]) * inv_m
                                    + 0.5)
                                    .clamp(0.0, 255.0)
                                    as u8;
                                dst_row[p + 2] = (f32::from(src_a[sp + 2]) * m
                                    + f32::from(src_b[sp + 2]) * inv_m
                                    + 0.5)
                                    .clamp(0.0, 255.0)
                                    as u8;
                                continue;
                            }

                            let xf = x as f32;
                            if m >= 0.996 {
                                let c0 = sample_rgb8_bicubic_clamped(src_a, w, h, xf + dx0, yf + dy0);
                                dst_row[p] = (c0[0] + 0.5).clamp(0.0, 255.0) as u8;
                                dst_row[p + 1] = (c0[1] + 0.5).clamp(0.0, 255.0) as u8;
                                dst_row[p + 2] = (c0[2] + 0.5).clamp(0.0, 255.0) as u8;
                            } else if m <= 0.004 {
                                let c1 = sample_rgb8_bicubic_clamped(src_b, w, h, xf + dx1, yf + dy1);
                                dst_row[p] = (c1[0] + 0.5).clamp(0.0, 255.0) as u8;
                                dst_row[p + 1] = (c1[1] + 0.5).clamp(0.0, 255.0) as u8;
                                dst_row[p + 2] = (c1[2] + 0.5).clamp(0.0, 255.0) as u8;
                            } else {
                                let c0 = sample_rgb8_bicubic_clamped(src_a, w, h, xf + dx0, yf + dy0);
                                let c1 = sample_rgb8_bicubic_clamped(src_b, w, h, xf + dx1, yf + dy1);
                                let inv_m = 1.0 - m;
                                dst_row[p] =
                                    (c0[0] * m + c1[0] * inv_m + 0.5).clamp(0.0, 255.0) as u8;
                                dst_row[p + 1] =
                                    (c0[1] * m + c1[1] * inv_m + 0.5).clamp(0.0, 255.0) as u8;
                                dst_row[p + 2] =
                                    (c0[2] * m + c1[2] * inv_m + 0.5).clamp(0.0, 255.0) as u8;
                            }
                        }
                    },
                );
        }
        PixelFormat::Rgba8 => {
            let t = timestep.clamp(0.0, 1.0);
            dst.par_chunks_mut(w * 4)
                .enumerate()
                .for_each_init(
                    || FlowRowScratch::new(sw),
                    |row, (y, dst_row)| {
                        let v = ((y as f32 + 0.5) * to_flow_y - 0.5).clamp(0.0, (sh - 1) as f32);
                        let iv = v as isize;
                        let y_off = [
                            (iv - 1).clamp(0, flow_max_y) as usize * sw,
                            iv.clamp(0, flow_max_y) as usize * sw,
                            (iv + 1).clamp(0, flow_max_y) as usize * sw,
                            (iv + 2).clamp(0, flow_max_y) as usize * sw,
                        ];
                        let wy = bspline_weights(v - iv as f32);
                        row.blend_row(
                            fx0_plane, fy0_plane, fx1_plane, fy1_plane, mask_plane, y_off, wy,
                            to_full_x, to_full_y,
                        );
                        let yf = y as f32;

                        for x in 0..w {
                            let xi = fx_idx[x];
                            let wx = fx_w[x];
                            let dx0 = eval_bspline_1d(&row.fx0, xi, wx);
                            let dy0 = eval_bspline_1d(&row.fy0, xi, wx);
                            let dx1 = eval_bspline_1d(&row.fx1, xi, wx);
                            let dy1 = eval_bspline_1d(&row.fy1, xi, wx);
                            let m = eval_bspline_1d(&row.mask, xi, wx).clamp(0.0, 1.0);
                            let inv_m = 1.0 - m;

                            let xf = x as f32;
                            let c0 = sample_rgba8_bilinear(src_a, w, h, xf + dx0, yf + dy0);
                            let c1 = sample_rgba8_bilinear(src_b, w, h, xf + dx1, yf + dy1);
                            let p = x * 4;
                            for ch in 0..3 {
                                dst_row[p + ch] =
                                    (c0[ch] * m + c1[ch] * inv_m + 0.5).clamp(0.0, 255.0) as u8;
                            }
                            dst_row[p + 3] =
                                (c0[3] * (1.0 - t) + c1[3] * t + 0.5).clamp(0.0, 255.0) as u8;
                        }
                    },
                );
        }
        PixelFormat::Rgb16 => {
            dst.par_chunks_mut(w * 6)
                .enumerate()
                .for_each_init(
                    || FlowRowScratch::new(sw),
                    |row, (y, dst_row)| {
                        let v = ((y as f32 + 0.5) * to_flow_y - 0.5).clamp(0.0, (sh - 1) as f32);
                        let iv = v as isize;
                        let y_off = [
                            (iv - 1).clamp(0, flow_max_y) as usize * sw,
                            iv.clamp(0, flow_max_y) as usize * sw,
                            (iv + 1).clamp(0, flow_max_y) as usize * sw,
                            (iv + 2).clamp(0, flow_max_y) as usize * sw,
                        ];
                        let wy = bspline_weights(v - iv as f32);
                        row.blend_row(
                            fx0_plane, fy0_plane, fx1_plane, fy1_plane, mask_plane, y_off, wy,
                            to_full_x, to_full_y,
                        );
                        let yf = y as f32;

                        for x in 0..w {
                            let xi = fx_idx[x];
                            let wx = fx_w[x];
                            let dx0 = eval_bspline_1d(&row.fx0, xi, wx);
                            let dy0 = eval_bspline_1d(&row.fy0, xi, wx);
                            let dx1 = eval_bspline_1d(&row.fx1, xi, wx);
                            let dy1 = eval_bspline_1d(&row.fy1, xi, wx);
                            let m = eval_bspline_1d(&row.mask, xi, wx).clamp(0.0, 1.0);
                            let inv_m = 1.0 - m;

                            let xf = x as f32;
                            let c0 = sample_rgb16_bilinear(src_a, w, h, xf + dx0, yf + dy0);
                            let c1 = sample_rgb16_bilinear(src_b, w, h, xf + dx1, yf + dy1);
                            let p = x * 6;
                            for ch in 0..3 {
                                let val =
                                    (c0[ch] * m + c1[ch] * inv_m + 0.5).clamp(0.0, 65535.0) as u16;
                                dst_row[p + ch * 2..p + ch * 2 + 2]
                                    .copy_from_slice(&val.to_le_bytes());
                            }
                        }
                    },
                );
        }
        PixelFormat::Rgba16 => {
            let t = timestep.clamp(0.0, 1.0);
            dst.par_chunks_mut(w * 8)
                .enumerate()
                .for_each_init(
                    || FlowRowScratch::new(sw),
                    |row, (y, dst_row)| {
                        let v = ((y as f32 + 0.5) * to_flow_y - 0.5).clamp(0.0, (sh - 1) as f32);
                        let iv = v as isize;
                        let y_off = [
                            (iv - 1).clamp(0, flow_max_y) as usize * sw,
                            iv.clamp(0, flow_max_y) as usize * sw,
                            (iv + 1).clamp(0, flow_max_y) as usize * sw,
                            (iv + 2).clamp(0, flow_max_y) as usize * sw,
                        ];
                        let wy = bspline_weights(v - iv as f32);
                        row.blend_row(
                            fx0_plane, fy0_plane, fx1_plane, fy1_plane, mask_plane, y_off, wy,
                            to_full_x, to_full_y,
                        );
                        let yf = y as f32;

                        for x in 0..w {
                            let xi = fx_idx[x];
                            let wx = fx_w[x];
                            let dx0 = eval_bspline_1d(&row.fx0, xi, wx);
                            let dy0 = eval_bspline_1d(&row.fy0, xi, wx);
                            let dx1 = eval_bspline_1d(&row.fx1, xi, wx);
                            let dy1 = eval_bspline_1d(&row.fy1, xi, wx);
                            let m = eval_bspline_1d(&row.mask, xi, wx).clamp(0.0, 1.0);
                            let inv_m = 1.0 - m;

                            let xf = x as f32;
                            let c0 = sample_rgba16_bilinear(src_a, w, h, xf + dx0, yf + dy0);
                            let c1 = sample_rgba16_bilinear(src_b, w, h, xf + dx1, yf + dy1);
                            let p = x * 8;
                            for ch in 0..3 {
                                let val =
                                    (c0[ch] * m + c1[ch] * inv_m + 0.5).clamp(0.0, 65535.0) as u16;
                                dst_row[p + ch * 2..p + ch * 2 + 2]
                                    .copy_from_slice(&val.to_le_bytes());
                            }
                            let a = (c0[3] * (1.0 - t) + c1[3] * t + 0.5).clamp(0.0, 65535.0) as u16;
                            dst_row[p + 6..p + 8].copy_from_slice(&a.to_le_bytes());
                        }
                    },
                );
        }
    }
}

#[inline(always)]
fn sample_rgba8_bilinear(src: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 4] {
    let cx = sx.clamp(0.0, (w - 1) as f32);
    let cy = sy.clamp(0.0, (h - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = cx - x0 as f32;
    let wy = cy - y0 as f32;

    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let v00 = f32::from(src[i00 + c]);
        let v10 = f32::from(src[i10 + c]);
        let v01 = f32::from(src[i01 + c]);
        let v11 = f32::from(src[i11 + c]);
        let top = v00 + (v10 - v00) * wx;
        let bot = v01 + (v11 - v01) * wx;
        out[c] = top + (bot - top) * wy;
    }
    out
}

#[inline(always)]
fn sample_rgb16_bilinear(src: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 3] {
    let cx = sx.clamp(0.0, (w - 1) as f32);
    let cy = sy.clamp(0.0, (h - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = cx - x0 as f32;
    let wy = cy - y0 as f32;

    let i00 = (y0 * w + x0) * 6;
    let i10 = (y0 * w + x1) * 6;
    let i01 = (y1 * w + x0) * 6;
    let i11 = (y1 * w + x1) * 6;

    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let o = c * 2;
        let v00 = f32::from(u16::from_le_bytes([src[i00 + o], src[i00 + o + 1]]));
        let v10 = f32::from(u16::from_le_bytes([src[i10 + o], src[i10 + o + 1]]));
        let v01 = f32::from(u16::from_le_bytes([src[i01 + o], src[i01 + o + 1]]));
        let v11 = f32::from(u16::from_le_bytes([src[i11 + o], src[i11 + o + 1]]));
        let top = v00 + (v10 - v00) * wx;
        let bot = v01 + (v11 - v01) * wx;
        out[c] = top + (bot - top) * wy;
    }
    out
}

#[inline(always)]
fn sample_rgba16_bilinear(src: &[u8], w: usize, h: usize, sx: f32, sy: f32) -> [f32; 4] {
    let cx = sx.clamp(0.0, (w - 1) as f32);
    let cy = sy.clamp(0.0, (h - 1) as f32);
    let x0 = cx as usize;
    let y0 = cy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let wx = cx - x0 as f32;
    let wy = cy - y0 as f32;

    let i00 = (y0 * w + x0) * 8;
    let i10 = (y0 * w + x1) * 8;
    let i01 = (y1 * w + x0) * 8;
    let i11 = (y1 * w + x1) * 8;

    let mut out = [0.0f32; 4];
    for c in 0..4 {
        let o = c * 2;
        let v00 = f32::from(u16::from_le_bytes([src[i00 + o], src[i00 + o + 1]]));
        let v10 = f32::from(u16::from_le_bytes([src[i10 + o], src[i10 + o + 1]]));
        let v01 = f32::from(u16::from_le_bytes([src[i01 + o], src[i01 + o + 1]]));
        let v11 = f32::from(u16::from_le_bytes([src[i11 + o], src[i11 + o + 1]]));
        let top = v00 + (v10 - v00) * wx;
        let bot = v01 + (v11 - v01) * wx;
        out[c] = top + (bot - top) * wy;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_flow_full_res_warp_is_lossless() {
        let w = 16;
        let h = 12;
        let sw = 8;
        let sh = 6;
        let mut a = vec![0u8; w * h * 3];
        let b = vec![200u8; w * h * 3];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i * 31) % 256) as u8;
        }
        let zero = vec![0.0f32; sw * sh];
        let mask_one = vec![1.0f32; sw * sh];
        let mut out = vec![0u8; w * h * 3];

        warp_full_res_with_scaled_flow(
            &a,
            &b,
            w,
            h,
            PixelFormat::Rgb8,
            &zero,
            &zero,
            &zero,
            &zero,
            &mask_one,
            sw,
            sh,
            0.5,
            &mut out,
        );

        assert_eq!(a, out);
    }

    #[test]
    fn advect_midpoint_flow_scales_uniform_motion_linearly() {
        let sw = 8;
        let sh = 6;
        let n = sw * sh;
        let mid = MidpointFlow {
            sw,
            sh,
            fx0: vec![-5.0; n],
            fy0: vec![0.0; n],
            fx1: vec![5.0; n],
            fy1: vec![0.0; n],
            mask: vec![0.5; n],
        };

        let left = advect_midpoint_flow(&mid, 0.25);
        assert!((left.fx0[0] + 2.5).abs() < 1e-4);
        assert!((left.fx1[0] - 7.5).abs() < 1e-4);
        assert!((left.mask[0] - 0.75).abs() < 1e-4);

        let right = advect_midpoint_flow(&mid, 0.75);
        assert!((right.fx0[0] + 7.5).abs() < 1e-4);
        assert!((right.fx1[0] - 2.5).abs() < 1e-4);
        assert!((right.mask[0] - 0.25).abs() < 1e-4);
    }
}
