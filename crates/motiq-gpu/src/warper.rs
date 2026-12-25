use std::borrow::Cow;
use std::sync::mpsc;

use motiq_core::{FrameDescriptor, PixelFormat};
use wgpu::{
    Backends, BindGroupDescriptor, BindGroupEntry, BindGroupLayoutDescriptor,
    BindGroupLayoutEntry, BindingType, Buffer, BufferBindingType, BufferDescriptor, BufferUsages,
    CommandEncoderDescriptor, ComputePassDescriptor, ComputePipeline, ComputePipelineDescriptor,
    Device, DeviceDescriptor, Features, Instance, InstanceDescriptor, Limits, MapMode,
    PipelineLayoutDescriptor, PollType, PowerPreference, Queue, RequestAdapterOptions,
    ShaderModuleDescriptor, ShaderSource, ShaderStages,
};

#[repr(C)]
#[derive(Clone, Copy)]
struct AdvectParams {
    sw: u32,
    sh: u32,
    t: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WarpParams {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    to_flow_x: f32,
    to_flow_y: f32,
    to_full_x: f32,
    to_full_y: f32,
    num_groups4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
}

fn as_bytes<T: Copy>(val: &T) -> &[u8] {
    unsafe { std::slice::from_raw_parts((val as *const T) as *const u8, std::mem::size_of::<T>()) }
}

fn f32_slice_as_bytes(slice: &[f32]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(slice.as_ptr() as *const u8, std::mem::size_of_val(slice)) }
}

const ADVECT_WGSL: &str = r#"
struct Params {
    sw: u32,
    sh: u32,
    t: f32,
    _pad: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> mid_flow: array<f32>;
@group(0) @binding(2) var<storage, read_write> out_flow: array<f32>;

fn sample_plane(plane_off: u32, sw: u32, sh: u32, qx: f32, qy: f32) -> f32 {
    let max_x = f32(sw - 1u);
    let max_y = f32(sh - 1u);
    let cx = clamp(qx, 0.0, max_x);
    let cy = clamp(qy, 0.0, max_y);
    let x0 = u32(cx);
    let y0 = u32(cy);
    let x1 = min(x0 + 1u, sw - 1u);
    let y1 = min(y0 + 1u, sh - 1u);
    let wx = cx - f32(x0);
    let wy = cy - f32(y0);
    let r0 = plane_off + y0 * sw;
    let r1 = plane_off + y1 * sw;
    let v00 = mid_flow[r0 + x0];
    let v10 = mid_flow[r0 + x1];
    let v01 = mid_flow[r1 + x0];
    let v11 = mid_flow[r1 + x1];
    let top = v00 + (v10 - v00) * wx;
    let bot = v01 + (v11 - v01) * wx;
    return top + (bot - top) * wy;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let x = gid.x;
    let y = gid.y;
    let sw = params.sw;
    let sh = params.sh;
    if (x >= sw || y >= sh) {
        return;
    }

    let plane = sw * sh;
    let idx = y * sw + x;
    let t = clamp(params.t, 0.0, 1.0);
    let s0 = t * 2.0;
    let s1 = (1.0 - t) * 2.0;
    let shift = 0.5 - t;

    let vx = clamp(mid_flow[plane * 2u + idx] - mid_flow[idx], -256.0, 256.0);
    let vy = clamp(mid_flow[plane * 3u + idx] - mid_flow[plane + idx], -256.0, 256.0);
    let qx = clamp(f32(x) + shift * vx, 0.0, f32(sw - 1u));
    let qy = clamp(f32(y) + shift * vy, 0.0, f32(sh - 1u));

    out_flow[idx] = sample_plane(0u, sw, sh, qx, qy) * s0;
    out_flow[plane + idx] = sample_plane(plane, sw, sh, qx, qy) * s0;
    out_flow[plane * 2u + idx] = sample_plane(plane * 2u, sw, sh, qx, qy) * s1;
    out_flow[plane * 3u + idx] = sample_plane(plane * 3u, sw, sh, qx, qy) * s1;
    let bm = clamp(sample_plane(plane * 4u, sw, sh, qx, qy), 0.0, 1.0);
    if (t <= 0.5) {
        out_flow[plane * 4u + idx] = 1.0 - (t * 2.0) * (1.0 - bm);
    } else {
        out_flow[plane * 4u + idx] = ((1.0 - t) * 2.0) * bm;
    }
}
"#;

const WARP_RGB8_WGSL: &str = r#"
struct Params {
    w: u32,
    h: u32,
    sw: u32,
    sh: u32,
    to_flow_x: f32,
    to_flow_y: f32,
    to_full_x: f32,
    to_full_y: f32,
    num_groups4: u32,
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> src_a: array<u32>;
@group(0) @binding(2) var<storage, read> src_b: array<u32>;
@group(0) @binding(3) var<storage, read> flow: array<f32>;
@group(0) @binding(4) var<storage, read_write> dst: array<u32>;

fn read_byte_a(byte_idx: u32) -> f32 {
    let word = src_a[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

fn read_byte_b(byte_idx: u32) -> f32 {
    let word = src_b[byte_idx >> 2u];
    let shift = (byte_idx & 3u) * 8u;
    return f32((word >> shift) & 0xFFu);
}

fn read_rgb_a(x: u32, y: u32) -> vec3<f32> {
    let base = (y * params.w + x) * 3u;
    return vec3<f32>(read_byte_a(base), read_byte_a(base + 1u), read_byte_a(base + 2u));
}

fn read_rgb_b(x: u32, y: u32) -> vec3<f32> {
    let base = (y * params.w + x) * 3u;
    return vec3<f32>(read_byte_b(base), read_byte_b(base + 1u), read_byte_b(base + 2u));
}

fn bspline_w(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    let omt = 1.0 - t;
    return vec4<f32>(
        omt * omt * omt * (1.0 / 6.0),
        (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0),
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0),
        t3 * (1.0 / 6.0),
    );
}

fn sample_flow_bspline(plane_off: u32, xi: vec4<u32>, yi: vec4<u32>, wx: vec4<f32>, wy: vec4<f32>) -> f32 {
    let sw = params.sw;
    let r0 = plane_off + yi.x * sw;
    let r1 = plane_off + yi.y * sw;
    let r2 = plane_off + yi.z * sw;
    let r3 = plane_off + yi.w * sw;
    let s0 = flow[r0 + xi.x] * wx.x + flow[r0 + xi.y] * wx.y + flow[r0 + xi.z] * wx.z + flow[r0 + xi.w] * wx.w;
    let s1 = flow[r1 + xi.x] * wx.x + flow[r1 + xi.y] * wx.y + flow[r1 + xi.z] * wx.z + flow[r1 + xi.w] * wx.w;
    let s2 = flow[r2 + xi.x] * wx.x + flow[r2 + xi.y] * wx.y + flow[r2 + xi.z] * wx.z + flow[r2 + xi.w] * wx.w;
    let s3 = flow[r3 + xi.x] * wx.x + flow[r3 + xi.y] * wx.y + flow[r3 + xi.z] * wx.z + flow[r3 + xi.w] * wx.w;
    return s0 * wy.x + s1 * wy.y + s2 * wy.z + s3 * wy.w;
}

fn catmull_w(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
        1.0 - 2.5 * t2 + 1.5 * t3,
        0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3,
    );
}

fn sample_catmull_a(sx: f32, sy: f32) -> vec3<f32> {
    let max_xi = i32(params.w) - 1;
    let max_yi = i32(params.h) - 1;
    let cx = clamp(sx, 0.0, f32(max_xi));
    let cy = clamp(sy, 0.0, f32(max_yi));
    let ix = i32(cx);
    let iy = i32(cy);
    let wx = catmull_w(cx - f32(ix));
    let wy = catmull_w(cy - f32(iy));

    let x0 = u32(clamp(ix - 1, 0, max_xi));
    let x1 = u32(clamp(ix, 0, max_xi));
    let x2 = u32(clamp(ix + 1, 0, max_xi));
    let x3 = u32(clamp(ix + 2, 0, max_xi));

    let y0 = u32(clamp(iy - 1, 0, max_yi));
    let y1 = u32(clamp(iy, 0, max_yi));
    let y2 = u32(clamp(iy + 1, 0, max_yi));
    let y3 = u32(clamp(iy + 2, 0, max_yi));

    let s0 = read_rgb_a(x0, y0) * wx.x + read_rgb_a(x1, y0) * wx.y + read_rgb_a(x2, y0) * wx.z + read_rgb_a(x3, y0) * wx.w;
    let p11 = read_rgb_a(x1, y1);
    let p21 = read_rgb_a(x2, y1);
    let s1 = read_rgb_a(x0, y1) * wx.x + p11 * wx.y + p21 * wx.z + read_rgb_a(x3, y1) * wx.w;
    let p12 = read_rgb_a(x1, y2);
    let p22 = read_rgb_a(x2, y2);
    let s2 = read_rgb_a(x0, y2) * wx.x + p12 * wx.y + p22 * wx.z + read_rgb_a(x3, y2) * wx.w;
    let s3 = read_rgb_a(x0, y3) * wx.x + read_rgb_a(x1, y3) * wx.y + read_rgb_a(x2, y3) * wx.z + read_rgb_a(x3, y3) * wx.w;

    let val = s0 * wy.x + s1 * wy.y + s2 * wy.z + s3 * wy.w;
    let lo = min(min(p11, p21), min(p12, p22));
    let hi = max(max(p11, p21), max(p12, p22));
    return clamp(val, lo, hi);
}

fn sample_catmull_b(sx: f32, sy: f32) -> vec3<f32> {
    let max_xi = i32(params.w) - 1;
    let max_yi = i32(params.h) - 1;
    let cx = clamp(sx, 0.0, f32(max_xi));
    let cy = clamp(sy, 0.0, f32(max_yi));
    let ix = i32(cx);
    let iy = i32(cy);
    let wx = catmull_w(cx - f32(ix));
    let wy = catmull_w(cy - f32(iy));

    let x0 = u32(clamp(ix - 1, 0, max_xi));
    let x1 = u32(clamp(ix, 0, max_xi));
    let x2 = u32(clamp(ix + 1, 0, max_xi));
    let x3 = u32(clamp(ix + 2, 0, max_xi));

    let y0 = u32(clamp(iy - 1, 0, max_yi));
    let y1 = u32(clamp(iy, 0, max_yi));
    let y2 = u32(clamp(iy + 1, 0, max_yi));
    let y3 = u32(clamp(iy + 2, 0, max_yi));

    let s0 = read_rgb_b(x0, y0) * wx.x + read_rgb_b(x1, y0) * wx.y + read_rgb_b(x2, y0) * wx.z + read_rgb_b(x3, y0) * wx.w;
    let p11 = read_rgb_b(x1, y1);
    let p21 = read_rgb_b(x2, y1);
    let s1 = read_rgb_b(x0, y1) * wx.x + p11 * wx.y + p21 * wx.z + read_rgb_b(x3, y1) * wx.w;
    let p12 = read_rgb_b(x1, y2);
    let p22 = read_rgb_b(x2, y2);
    let s2 = read_rgb_b(x0, y2) * wx.x + p12 * wx.y + p22 * wx.z + read_rgb_b(x3, y2) * wx.w;
    let s3 = read_rgb_b(x0, y3) * wx.x + read_rgb_b(x1, y3) * wx.y + read_rgb_b(x2, y3) * wx.z + read_rgb_b(x3, y3) * wx.w;

    let val = s0 * wy.x + s1 * wy.y + s2 * wy.z + s3 * wy.w;
    let lo = min(min(p11, p21), min(p12, p22));
    let hi = max(max(p11, p21), max(p12, p22));
    return clamp(val, lo, hi);
}

fn eval_pixel(px: u32) -> vec3<u32> {
    let w = params.w;
    let sw = params.sw;
    let sh = params.sh;
    let x = px % w;
    let y = px / w;
    let xf = f32(x);
    let yf = f32(y);

    let max_ui = i32(sw) - 1;
    let max_vi = i32(sh) - 1;
    let u = clamp((xf + 0.5) * params.to_flow_x - 0.5, 0.0, f32(max_ui));
    let v = clamp((yf + 0.5) * params.to_flow_y - 0.5, 0.0, f32(max_vi));
    let iu = i32(u);
    let iv = i32(v);
    let xi = vec4<u32>(
        u32(clamp(iu - 1, 0, max_ui)),
        u32(clamp(iu, 0, max_ui)),
        u32(clamp(iu + 1, 0, max_ui)),
        u32(clamp(iu + 2, 0, max_ui)),
    );
    let yi = vec4<u32>(
        u32(clamp(iv - 1, 0, max_vi)),
        u32(clamp(iv, 0, max_vi)),
        u32(clamp(iv + 1, 0, max_vi)),
        u32(clamp(iv + 2, 0, max_vi)),
    );
    let wx = bspline_w(u - f32(iu));
    let wy = bspline_w(v - f32(iv));

    let plane = sw * sh;
    let dx0 = sample_flow_bspline(0u, xi, yi, wx, wy) * params.to_full_x;
    let dy0 = sample_flow_bspline(plane, xi, yi, wx, wy) * params.to_full_y;
    let dx1 = sample_flow_bspline(plane * 2u, xi, yi, wx, wy) * params.to_full_x;
    let dy1 = sample_flow_bspline(plane * 3u, xi, yi, wx, wy) * params.to_full_y;
    let m = clamp(sample_flow_bspline(plane * 4u, xi, yi, wx, wy), 0.0, 1.0);
    let inv_m = 1.0 - m;

    var rgb: vec3<f32>;
    if (abs(dx0) < 0.01 && abs(dy0) < 0.01 && abs(dx1) < 0.01 && abs(dy1) < 0.01) {
        rgb = read_rgb_a(x, y) * m + read_rgb_b(x, y) * inv_m;
    } else if (m >= 0.996) {
        rgb = sample_catmull_a(xf + dx0, yf + dy0);
    } else if (m <= 0.004) {
        rgb = sample_catmull_b(xf + dx1, yf + dy1);
    } else {
        let c0 = sample_catmull_a(xf + dx0, yf + dy0);
        let c1 = sample_catmull_b(xf + dx1, yf + dy1);
        rgb = c0 * m + c1 * inv_m;
    }

    let q = clamp(rgb + vec3<f32>(0.5), vec3<f32>(0.0), vec3<f32>(255.0));
    return vec3<u32>(u32(q.x), u32(q.y), u32(q.z));
}

@compute @workgroup_size(256, 1, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let g = gid.x;
    if (g >= params.num_groups4) {
        return;
    }
    let p_base = g * 4u;
    let c0 = eval_pixel(p_base);
    let c1 = eval_pixel(p_base + 1u);
    let c2 = eval_pixel(p_base + 2u);
    let c3 = eval_pixel(p_base + 3u);

    let out_base = g * 3u;
    dst[out_base]      = c0.x | (c0.y << 8u) | (c0.z << 16u) | (c1.x << 24u);
    dst[out_base + 1u] = c1.y | (c1.z << 8u) | (c2.x << 16u) | (c2.y << 24u);
    dst[out_base + 2u] = c2.z | (c3.x << 8u) | (c3.y << 16u) | (c3.z << 24u);
}
"#;

/// GPU compute warper built on `wgpu` (Vulkan / DX12) that executes midpoint flow
/// advection, C2 cubic B-spline upsampling, and clamped Catmull-Rom RGB8 backward warping
/// directly in GPU memory.
pub struct GpuWarper {
    device: Device,
    queue: Queue,
    adapter_label: String,
    descriptor: FrameDescriptor,
    sw: usize,
    sh: usize,
    advect_pipeline: ComputePipeline,
    warp_pipeline: ComputePipeline,
    advect_params_buf: Buffer,
    warp_params_buf: Buffer,
    src_a_buf: Buffer,
    src_b_buf: Buffer,
    mid_flow_buf: Buffer,
    adv_flow_buf: Buffer,
    dst_buf: Buffer,
    readback_buf: Buffer,
    frame_bytes: u64,
}

impl GpuWarper {
    /// Initializes a `GpuWarper` for `RGB8` frames whose pixel count is divisible by 4.
    /// Returns `Err` cleanly when unavailable so the pipeline can fall back to CPU warping.
    pub fn try_new(descriptor: FrameDescriptor, sw: usize, sh: usize) -> Result<Self, String> {
        if descriptor.format != PixelFormat::Rgb8 {
            return Err("GPU warper currently accelerates RGB8 SDR frames only".to_string());
        }
        let pixels = (descriptor.width as usize).saturating_mul(descriptor.height as usize);
        if pixels == 0 || pixels % 4 != 0 || sw == 0 || sh == 0 {
            return Err(format!(
                "Frame pixel count ({}x{}) is not divisible by 4",
                descriptor.width, descriptor.height
            ));
        }

        let mut desc = InstanceDescriptor::new_without_display_handle();
        desc.backends = Backends::VULKAN | Backends::DX12;
        let instance = Instance::new(desc);

        // Prefer Vulkan to match ncnn Vulkan RIFE, falling back to DX12.
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
            apply_limit_buckets: false,
        }))
        .map_err(|e| format!("wgpu adapter request failed: {e}"))?;

        let info = adapter.get_info();
        let adapter_label = format!("{} ({:?})", info.name, info.backend);

        let frame_bytes = (pixels * 3) as u64;
        let flow_bytes = ((sw * sh * 5) * std::mem::size_of::<f32>()) as u64;
        let max_needed = frame_bytes.max(flow_bytes);
        if max_needed > adapter.limits().max_storage_buffer_binding_size {
            return Err(format!(
                "Required GPU buffer ({} MB) exceeds adapter storage binding limit ({} MB)",
                max_needed / (1024 * 1024),
                adapter.limits().max_storage_buffer_binding_size / (1024 * 1024)
            ));
        }

        let mut limits = Limits::default();
        limits.max_storage_buffer_binding_size = adapter.limits().max_storage_buffer_binding_size;
        limits.max_buffer_size = adapter.limits().max_buffer_size;

        let (device, queue) = pollster::block_on(adapter.request_device(&DeviceDescriptor {
            label: Some("motiq-gpu-warper"),
            required_features: Features::empty(),
            required_limits: limits,
            experimental_features: Default::default(),
            memory_hints: Default::default(),
            trace: Default::default(),
            default_queue: Default::default(),
        }))
        .map_err(|e| format!("wgpu device request failed: {e}"))?;

        let advect_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("motiq-advect-flow"),
            source: ShaderSource::Wgsl(Cow::Borrowed(ADVECT_WGSL)),
        });
        let warp_shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("motiq-warp-rgb8"),
            source: ShaderSource::Wgsl(Cow::Borrowed(WARP_RGB8_WGSL)),
        });

        let advect_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("motiq-advect-bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let warp_bgl = device.create_bind_group_layout(&BindGroupLayoutDescriptor {
            label: Some("motiq-warp-bgl"),
            entries: &[
                BindGroupLayoutEntry {
                    binding: 0,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 1,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 2,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 3,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                BindGroupLayoutEntry {
                    binding: 4,
                    visibility: ShaderStages::COMPUTE,
                    ty: BindingType::Buffer {
                        ty: BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let advect_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("motiq-advect-pl"),
            bind_group_layouts: &[Some(&advect_bgl)],
            immediate_size: 0,
        });
        let warp_layout = device.create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("motiq-warp-pl"),
            bind_group_layouts: &[Some(&warp_bgl)],
            immediate_size: 0,
        });

        let advect_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("motiq-advect-pipe"),
            layout: Some(&advect_layout),
            module: &advect_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        let warp_pipeline = device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some("motiq-warp-pipe"),
            layout: Some(&warp_layout),
            module: &warp_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        let advect_params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-advect-params"),
            size: std::mem::size_of::<AdvectParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let warp_params_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-warp-params"),
            size: std::mem::size_of::<WarpParams>() as u64,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let src_a_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-src-a"),
            size: frame_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let src_b_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-src-b"),
            size: frame_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let mid_flow_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-mid-flow"),
            size: flow_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let adv_flow_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-adv-flow"),
            size: flow_bytes,
            usage: BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let dst_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-dst"),
            size: frame_bytes,
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC,
            mapped_at_creation: false,
        });
        let readback_buf = device.create_buffer(&BufferDescriptor {
            label: Some("motiq-readback"),
            size: frame_bytes,
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });

        Ok(Self {
            device,
            queue,
            adapter_label,
            descriptor,
            sw,
            sh,
            advect_pipeline,
            warp_pipeline,
            advect_params_buf,
            warp_params_buf,
            src_a_buf,
            src_b_buf,
            mid_flow_buf,
            adv_flow_buf,
            dst_buf,
            readback_buf,
            frame_bytes,
        })
    }

    pub fn adapter_label(&self) -> &str {
        &self.adapter_label
    }

    /// Uploads a source frame pair and its cached `t = 0.5` flow/mask planes once per pair
    /// so all intermediate timesteps execute strictly inside GPU memory.
    pub fn upload_pair(
        &self,
        src_a: &[u8],
        src_b: &[u8],
        fx0: &[f32],
        fy0: &[f32],
        fx1: &[f32],
        fy1: &[f32],
        mask: &[f32],
    ) {
        self.queue.write_buffer(&self.src_a_buf, 0, src_a);
        self.queue.write_buffer(&self.src_b_buf, 0, src_b);

        let plane_bytes = (self.sw * self.sh * std::mem::size_of::<f32>()) as u64;
        self.queue
            .write_buffer(&self.mid_flow_buf, 0, f32_slice_as_bytes(fx0));
        self.queue
            .write_buffer(&self.mid_flow_buf, plane_bytes, f32_slice_as_bytes(fy0));
        self.queue.write_buffer(
            &self.mid_flow_buf,
            plane_bytes * 2,
            f32_slice_as_bytes(fx1),
        );
        self.queue.write_buffer(
            &self.mid_flow_buf,
            plane_bytes * 3,
            f32_slice_as_bytes(fy1),
        );
        self.queue.write_buffer(
            &self.mid_flow_buf,
            plane_bytes * 4,
            f32_slice_as_bytes(mask),
        );
    }

    /// Executes advection (skipped at `t = 0.5`) and full-resolution Catmull-Rom RGB8 warp
    /// on the GPU, copying the resulting packed RGB24 bytes directly into `dst`.
    pub fn warp_timestep(&self, timestep: f32, dst: &mut [u8]) -> Result<(), String> {
        let t = timestep.clamp(0.0, 1.0);
        let use_advect = (t - 0.5).abs() > 1e-4;
        let w = self.descriptor.width;
        let h = self.descriptor.height;
        let num_groups4 = (w * h) / 4;

        let warp_params = WarpParams {
            w,
            h,
            sw: self.sw as u32,
            sh: self.sh as u32,
            to_flow_x: self.sw as f32 / w as f32,
            to_flow_y: self.sh as f32 / h as f32,
            to_full_x: w as f32 / self.sw as f32,
            to_full_y: h as f32 / self.sh as f32,
            num_groups4,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        };
        self.queue
            .write_buffer(&self.warp_params_buf, 0, as_bytes(&warp_params));

        let mut encoder = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor {
                label: Some("motiq-warp-cmd"),
            });

        if use_advect {
            let adv_params = AdvectParams {
                sw: self.sw as u32,
                sh: self.sh as u32,
                t,
                _pad: 0,
            };
            self.queue
                .write_buffer(&self.advect_params_buf, 0, as_bytes(&adv_params));
            let adv_bg = self.device.create_bind_group(&BindGroupDescriptor {
                label: Some("motiq-advect-bg"),
                layout: &self.advect_pipeline.get_bind_group_layout(0),
                entries: &[
                    BindGroupEntry {
                        binding: 0,
                        resource: self.advect_params_buf.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: self.mid_flow_buf.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: self.adv_flow_buf.as_entire_binding(),
                    },
                ],
            });
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("motiq-advect-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.advect_pipeline);
            cpass.set_bind_group(0, &adv_bg, &[]);
            cpass.dispatch_workgroups(
                (self.sw as u32).div_ceil(16),
                (self.sh as u32).div_ceil(16),
                1,
            );
        }

        let flow_res = if use_advect {
            &self.adv_flow_buf
        } else {
            &self.mid_flow_buf
        };
        let warp_bg = self.device.create_bind_group(&BindGroupDescriptor {
            label: Some("motiq-warp-bg"),
            layout: &self.warp_pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.warp_params_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: self.src_a_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: self.src_b_buf.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: flow_res.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 4,
                    resource: self.dst_buf.as_entire_binding(),
                },
            ],
        });
        {
            let mut cpass = encoder.begin_compute_pass(&ComputePassDescriptor {
                label: Some("motiq-warp-pass"),
                timestamp_writes: None,
            });
            cpass.set_pipeline(&self.warp_pipeline);
            cpass.set_bind_group(0, &warp_bg, &[]);
            cpass.dispatch_workgroups(num_groups4.div_ceil(256), 1, 1);
        }

        encoder.copy_buffer_to_buffer(&self.dst_buf, 0, &self.readback_buf, 0, self.frame_bytes);
        self.queue.submit(Some(encoder.finish()));

        let slice = self.readback_buf.slice(..);
        let (tx, rx) = mpsc::channel();
        slice.map_async(MapMode::Read, move |res| {
            let _ = tx.send(res);
        });
        self.device
            .poll(PollType::wait_indefinitely())
            .map_err(|e| format!("wgpu poll failed: {e}"))?;
        rx.recv()
            .map_err(|e| format!("wgpu readback channel failed: {e}"))?
            .map_err(|e| format!("wgpu map_async failed: {e}"))?;

        {
            let data = slice
                .get_mapped_range()
                .map_err(|e| format!("wgpu get_mapped_range failed: {e}"))?;
            dst.copy_from_slice(&data[..dst.len()]);
        }
        self.readback_buf.unmap();
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gpu_warper_zero_flow_is_lossless_when_adapter_exists() {
        let desc = FrameDescriptor {
            width: 16,
            height: 12,
            format: PixelFormat::Rgb8,
        };
        let sw = 8;
        let sh = 6;
        let Ok(warper) = GpuWarper::try_new(desc, sw, sh) else {
            return;
        };
        let mut a = vec![0u8; desc.byte_len()];
        let b = vec![200u8; desc.byte_len()];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i * 31) % 256) as u8;
        }
        let zero = vec![0.0f32; sw * sh];
        let mask_one = vec![1.0f32; sw * sh];
        let mut out = vec![0u8; desc.byte_len()];

        warper.upload_pair(&a, &b, &zero, &zero, &zero, &zero, &mask_one);
        warper.warp_timestep(0.5, &mut out).unwrap();
        assert_eq!(a, out);

        // Also test advected path t = 0.25 with uniform flow=0 and mask=0.5 -> 0.75*a + 0.25*b
        let mask_half = vec![0.5f32; sw * sh];
        warper.upload_pair(&a, &b, &zero, &zero, &zero, &zero, &mask_half);
        warper.warp_timestep(0.25, &mut out).unwrap();
        for i in 0..a.len() {
            let expected = (f32::from(a[i]) * 0.75 + f32::from(b[i]) * 0.25 + 0.5) as u8;
            assert!(
                out[i].abs_diff(expected) <= 1,
                "mismatch at {i}: got {} expected {expected}",
                out[i]
            );
        }
    }
}
