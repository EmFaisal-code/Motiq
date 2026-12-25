use std::path::Path;

use motiq_core::{FrameDescriptor, PixelFormat, PooledFrame};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;
use rayon::prelude::*;

use crate::{ExecutionProviderKind, InferError, configure_ort_provider, init_ort_env};

/// Computes a safe CPU thread cap for ONNX Runtime SR sessions so CPU inference
/// (or CPU-fallback ops inside DirectML) never starves Windows DWM / mouse cursor.
pub fn recommended_sr_cpu_threads(requested: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    if requested > 0 {
        return requested.clamp(1, cores.max(1));
    }
    // Leave at least half the logical cores free for desktop responsiveness,
    // encoder threads, and OS scheduling.
    (cores / 2).clamp(2, 4)
}

#[cfg(windows)]
fn lower_current_thread_priority() {
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    unsafe extern "system" {
        fn GetCurrentThread() -> *mut core::ffi::c_void;
        fn SetThreadPriority(h_thread: *mut core::ffi::c_void, n_priority: i32) -> i32;
    }
    unsafe {
        let _ = SetThreadPriority(GetCurrentThread(), THREAD_PRIORITY_BELOW_NORMAL);
    }
}

#[cfg(not(windows))]
fn lower_current_thread_priority() {}

/// Tiled ONNX Runtime Super-Resolution engine.
/// Supports both float32 outputs (e.g. Real-ESRGAN AnimeVideo v3 on DirectML/CUDA/CPU)
/// and uint8 outputs with optional scalar `alpha` input (e.g. Real-CUGAN v3 on CPU/CUDA).
/// Reuses tile and accumulator buffers across frames and caps CPU thread usage to keep
/// the Windows desktop and cursor responsive during upscaling.
pub struct SrOnnxEngine {
    session: Session,
    provider_used: String,
    cpu_threads: usize,
    image_input_name: String,
    alpha_input_name: Option<String>,
    output_name: String,
    scale: usize,
    tile_size: usize,
    tile_overlap: usize,
    output_is_u8: bool,
    // Reusable scratch buffers to avoid ~180-720 MB/frame heap churn.
    tile_in: Vec<f32>,
    tile_out: Vec<f32>,
    acc: Vec<f32>,
    wsum: Vec<f32>,
    thread_priority_lowered: bool,
}

impl SrOnnxEngine {
    pub fn load(
        model_path: &Path,
        provider: ExecutionProviderKind,
        scale: u32,
        tile_size: u32,
        tile_overlap: u32,
        intra_threads: usize,
    ) -> Result<Self, InferError> {
        if !model_path.exists() {
            return Err(InferError::ModelNotFound(model_path.to_path_buf()));
        }
        let is_onnx = model_path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.eq_ignore_ascii_case("onnx"))
            .unwrap_or(false);
        if !is_onnx {
            return Err(InferError::UnsupportedProvider(format!(
                "Super-resolution model must be an .onnx file: {}",
                model_path.display()
            )));
        }

        let cpu_threads = recommended_sr_cpu_threads(intra_threads);
        let (_dylib, env) = init_ort_env()?;
        let builder = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?
            .with_intra_threads(cpu_threads)?
            .with_inter_threads(1)?;

        let ort_provider = match provider {
            ExecutionProviderKind::Vulkan => ExecutionProviderKind::Auto,
            other => other,
        };
        let (mut configured, mut provider_used) = configure_ort_provider(builder, ort_provider)?;
        let mut session = configured.commit_from_file(model_path)?;

        // DirectML corrupts uint8-output / dynamic-shape Cast graphs (e.g. Real-CUGAN v3).
        // Keep CUDA/TensorRT enabled for NVIDIA, and fall back to capped CPU safely on DirectML.
        let output_is_u8 = session
            .outputs()
            .first()
            .map(|o| {
                let dbg = format!("{:?}", o.dtype()).to_ascii_lowercase();
                dbg.contains("uint8") || dbg.contains("u8")
            })
            .unwrap_or(false);
        if provider_used == "DirectML" && output_is_u8 {
            tracing::warn!(
                "SR model {} outputs uint8 tensors, which DirectML corrupts; using CPU EP capped to {} threads",
                model_path.display(),
                cpu_threads
            );
            let mut cpu_builder = Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(cpu_threads)?
                .with_inter_threads(1)?;
            session = cpu_builder.commit_from_file(model_path)?;
            provider_used = "CPU".to_string();
        }

        let mut image_input_name = None;
        let mut alpha_input_name = None;
        for inp in session.inputs() {
            let name = inp.name().to_string();
            if name.eq_ignore_ascii_case("alpha") {
                alpha_input_name = Some(name);
            } else if image_input_name.is_none() {
                image_input_name = Some(name);
            }
        }
        let image_input_name = image_input_name
            .ok_or_else(|| InferError::Ort("SR model declares no image input tensor".to_string()))?;
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| InferError::Ort("SR model declares no output tensor".to_string()))?;

        let scale = (scale.max(1)) as usize;
        let tile_size = (tile_size.max(64)) as usize;
        let tile_overlap = (tile_overlap as usize).min(tile_size / 4);

        Ok(Self {
            session,
            provider_used,
            cpu_threads,
            image_input_name,
            alpha_input_name,
            output_name,
            scale,
            tile_size,
            tile_overlap,
            output_is_u8,
            tile_in: Vec::new(),
            tile_out: Vec::new(),
            acc: Vec::new(),
            wsum: Vec::new(),
            thread_priority_lowered: false,
        })
    }

    pub fn provider_name(&self) -> &str {
        &self.provider_used
    }

    pub fn cpu_thread_cap(&self) -> usize {
        self.cpu_threads
    }

    pub fn output_is_uint8(&self) -> bool {
        self.output_is_u8
    }

    pub fn is_cpu_fallback(&self) -> bool {
        self.provider_used == "CPU"
    }

    pub fn scale(&self) -> usize {
        self.scale
    }

    pub fn tile_size(&self) -> usize {
        self.tile_size
    }

    pub fn tile_overlap(&self) -> usize {
        self.tile_overlap
    }

    pub fn estimate_tile_count(&self, w: usize, h: usize) -> (usize, usize) {
        let step = (self.tile_size.saturating_sub(self.tile_overlap * 2)).max(32);
        let nx = if w <= self.tile_size {
            1
        } else {
            ((w - self.tile_size) + step - 1) / step + 1
        };
        let ny = if h <= self.tile_size {
            1
        } else {
            ((h - self.tile_size) + step - 1) / step + 1
        };
        (nx, ny)
    }

    pub fn output_descriptor(&self, input: FrameDescriptor) -> FrameDescriptor {
        FrameDescriptor {
            width: input.width.saturating_mul(self.scale as u32),
            height: input.height.saturating_mul(self.scale as u32),
            format: input.format,
        }
    }

    /// Runs tiled super-resolution on `input`, writing the upscaled image into `output`.
    pub fn upscale_frame(
        &mut self,
        input: &PooledFrame,
        output: &mut PooledFrame,
    ) -> Result<(), InferError> {
        if self.provider_used == "CPU" && !self.thread_priority_lowered {
            lower_current_thread_priority();
            self.thread_priority_lowered = true;
        }

        let w = input.descriptor.width as usize;
        let h = input.descriptor.height as usize;
        let out_w = w * self.scale;
        let out_h = h * self.scale;
        let fmt = input.descriptor.format;
        let src = input.as_slice();
        let dst = output.as_mut_slice();

        // Fast single-tile path: skip accumulator buffers and feathering completely.
        if w <= self.tile_size && h <= self.tile_size {
            let need_in = 3 * h * w;
            self.tile_in.resize(need_in, 0.0);
            pack_tile_nchw(src, fmt, w, 0, 0, w, h, &mut self.tile_in);
            let (oh, ow) = self.run_tile_into_buf(h, w)?;
            write_single_tile_frame(&self.tile_out, oh, ow, src, fmt, w, h, out_w, out_h, dst);
            return Ok(());
        }

        let step = (self.tile_size - self.tile_overlap * 2).max(32);
        let acc_len = out_w * out_h * 3;
        let wsum_len = out_w * out_h;
        if self.acc.len() != acc_len {
            self.acc.resize(acc_len, 0.0);
        }
        self.acc.fill(0.0);
        if self.wsum.len() != wsum_len {
            self.wsum.resize(wsum_len, 0.0);
        }
        self.wsum.fill(0.0);

        let ov_out = self.tile_overlap * self.scale;
        let mut y0 = 0usize;
        loop {
            let y1 = (y0 + self.tile_size).min(h);
            let ty_start = if y1 == h && h > self.tile_size {
                h - self.tile_size
            } else {
                y0
            };
            let th = y1 - ty_start;

            let mut x0 = 0usize;
            loop {
                let x1 = (x0 + self.tile_size).min(w);
                let tx_start = if x1 == w && w > self.tile_size {
                    w - self.tile_size
                } else {
                    x0
                };
                let tw = x1 - tx_start;

                let need_in = 3 * th * tw;
                if self.tile_in.len() != need_in {
                    self.tile_in.resize(need_in, 0.0);
                }
                pack_tile_nchw(src, fmt, w, tx_start, ty_start, tw, th, &mut self.tile_in);

                let (oh, ow) = self.run_tile_into_buf(th, tw)?;
                let ox_base = tx_start * self.scale;
                let oy_base = ty_start * self.scale;
                accumulate_tile(
                    &self.tile_out,
                    oh,
                    ow,
                    ox_base,
                    oy_base,
                    out_w,
                    out_h,
                    ov_out,
                    ty_start == 0,
                    ty_start + th == h,
                    tx_start == 0,
                    tx_start + tw == w,
                    &mut self.acc,
                    &mut self.wsum,
                );

                // Let OS UI / cursor / audio threads run smoothly between CPU tiles.
                if self.provider_used == "CPU" {
                    std::thread::yield_now();
                }

                if x1 == w {
                    break;
                }
                x0 = x0.saturating_add(step);
            }

            if y1 == h {
                break;
            }
            y0 = y0.saturating_add(step);
        }

        write_upscaled_frame(&self.acc, &self.wsum, src, fmt, w, h, out_w, out_h, dst);
        Ok(())
    }

    fn run_tile_into_buf(&mut self, th: usize, tw: usize) -> Result<(usize, usize), InferError> {
        let shape = [1usize, 3, th, tw];
        let img_tensor = TensorRef::from_array_view((shape, self.tile_in.as_slice()))?;
        let alpha_val = [1.0f32];

        let outputs = if let Some(alpha_name) = self.alpha_input_name.as_deref() {
            let alpha_tensor =
                TensorRef::from_array_view(([] as [usize; 0], alpha_val.as_slice()))?;
            self.session.run(ort::inputs![
                self.image_input_name.as_str() => img_tensor,
                alpha_name => alpha_tensor,
            ])?
        } else {
            self.session.run(ort::inputs![
                self.image_input_name.as_str() => img_tensor,
            ])?
        };

        let out_val = outputs.get(self.output_name.as_str()).ok_or_else(|| {
            InferError::Ort(format!("SR model missing output tensor {}", self.output_name))
        })?;

        if let Ok((out_shape, data_u8)) = out_val.try_extract_tensor::<u8>() {
            let oh = out_shape.get(2).copied().unwrap_or((th * self.scale) as i64) as usize;
            let ow = out_shape.get(3).copied().unwrap_or((tw * self.scale) as i64) as usize;
            const INV_255: f32 = 1.0 / 255.0;
            self.tile_out.resize(data_u8.len(), 0.0);
            for (dst, &v) in self.tile_out.iter_mut().zip(data_u8.iter()) {
                *dst = f32::from(v) * INV_255;
            }
            return Ok((oh, ow));
        }

        let (out_shape, data_f32) = out_val.try_extract_tensor::<f32>()?;
        let oh = out_shape.get(2).copied().unwrap_or((th * self.scale) as i64) as usize;
        let ow = out_shape.get(3).copied().unwrap_or((tw * self.scale) as i64) as usize;
        self.tile_out.resize(data_f32.len(), 0.0);
        for (dst, &v) in self.tile_out.iter_mut().zip(data_f32.iter()) {
            *dst = v.clamp(0.0, 1.0);
        }
        Ok((oh, ow))
    }
}

#[allow(clippy::too_many_arguments)]
fn pack_tile_nchw(
    src: &[u8],
    fmt: PixelFormat,
    src_w: usize,
    tx_start: usize,
    ty_start: usize,
    tw: usize,
    th: usize,
    tile_in: &mut [f32],
) {
    let plane = th * tw;
    const INV_255: f32 = 1.0 / 255.0;
    let (r_plane, rest) = tile_in.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    match fmt {
        PixelFormat::Rgb8 => {
            r_plane
                .par_chunks_mut(tw)
                .zip(g_plane.par_chunks_mut(tw))
                .zip(b_plane.par_chunks_mut(tw))
                .enumerate()
                .for_each(|(y, ((rr, gg), bb))| {
                    let row_base = ((ty_start + y) * src_w + tx_start) * 3;
                    for x in 0..tw {
                        let i = row_base + x * 3;
                        rr[x] = f32::from(src[i]) * INV_255;
                        gg[x] = f32::from(src[i + 1]) * INV_255;
                        bb[x] = f32::from(src[i + 2]) * INV_255;
                    }
                });
        }
        _ => {
            r_plane
                .par_chunks_mut(tw)
                .zip(g_plane.par_chunks_mut(tw))
                .zip(b_plane.par_chunks_mut(tw))
                .enumerate()
                .for_each(|(y, ((rr, gg), bb))| {
                    for x in 0..tw {
                        let rgb = read_rgb_unit(src, fmt, src_w, tx_start + x, ty_start + y);
                        rr[x] = rgb[0];
                        gg[x] = rgb[1];
                        bb[x] = rgb[2];
                    }
                });
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_tile(
    tile_out: &[f32],
    oh: usize,
    ow: usize,
    ox_base: usize,
    oy_base: usize,
    out_w: usize,
    out_h: usize,
    ov_out: usize,
    at_top: bool,
    at_bottom: bool,
    at_left: bool,
    at_right: bool,
    acc: &mut [f32],
    wsum: &mut [f32],
) {
    let o_plane = oh * ow;
    let rows = oh.min(out_h.saturating_sub(oy_base));
    let cols = ow.min(out_w.saturating_sub(ox_base));
    let row_stride_acc = out_w * 3;
    let r_src = &tile_out[..o_plane];
    let g_src = &tile_out[o_plane..o_plane * 2];
    let b_src = &tile_out[o_plane * 2..o_plane * 3];

    // Precompute horizontal feather weights once per tile instead of per pixel.
    let mut wx_table = Vec::with_capacity(cols);
    for ox in 0..cols {
        wx_table.push(feather_weight(ox, ow, ov_out, at_left, at_right));
    }

    let acc_slice = &mut acc[oy_base * row_stride_acc..(oy_base + rows) * row_stride_acc];
    let wsum_slice = &mut wsum[oy_base * out_w..(oy_base + rows) * out_w];

    acc_slice
        .par_chunks_mut(row_stride_acc)
        .zip(wsum_slice.par_chunks_mut(out_w))
        .enumerate()
        .for_each(|(oy, (acc_row, w_row))| {
            let wy = feather_weight(oy, oh, ov_out, at_top, at_bottom);
            let sr = oy * ow;
            for ox in 0..cols {
                let wt = wx_table[ox] * wy;
                let sp = sr + ox;
                let gx = ox_base + ox;
                let di = gx * 3;
                acc_row[di] += r_src[sp] * wt;
                acc_row[di + 1] += g_src[sp] * wt;
                acc_row[di + 2] += b_src[sp] * wt;
                w_row[gx] += wt;
            }
        });
}

#[inline(always)]
fn feather_weight(pos: usize, len: usize, overlap: usize, at_start: bool, at_end: bool) -> f32 {
    if overlap == 0 {
        return 1.0;
    }
    let mut w = 1.0f32;
    if !at_start && pos < overlap {
        w = w.min((pos as f32 + 1.0) / (overlap as f32 + 1.0));
    }
    let from_end = len.saturating_sub(1).saturating_sub(pos);
    if !at_end && from_end < overlap {
        w = w.min((from_end as f32 + 1.0) / (overlap as f32 + 1.0));
    }
    w.max(1e-4)
}

#[inline(always)]
fn read_rgb_unit(src: &[u8], fmt: PixelFormat, w: usize, x: usize, y: usize) -> [f32; 3] {
    match fmt {
        PixelFormat::Rgb8 => {
            let i = (y * w + x) * 3;
            [
                f32::from(src[i]) / 255.0,
                f32::from(src[i + 1]) / 255.0,
                f32::from(src[i + 2]) / 255.0,
            ]
        }
        PixelFormat::Rgba8 => {
            let i = (y * w + x) * 4;
            [
                f32::from(src[i]) / 255.0,
                f32::from(src[i + 1]) / 255.0,
                f32::from(src[i + 2]) / 255.0,
            ]
        }
        PixelFormat::Rgb16 => {
            let i = (y * w + x) * 6;
            const S: f32 = 1.0 / 65535.0;
            [
                f32::from(u16::from_le_bytes([src[i], src[i + 1]])) * S,
                f32::from(u16::from_le_bytes([src[i + 2], src[i + 3]])) * S,
                f32::from(u16::from_le_bytes([src[i + 4], src[i + 5]])) * S,
            ]
        }
        PixelFormat::Rgba16 => {
            let i = (y * w + x) * 8;
            const S: f32 = 1.0 / 65535.0;
            [
                f32::from(u16::from_le_bytes([src[i], src[i + 1]])) * S,
                f32::from(u16::from_le_bytes([src[i + 2], src[i + 3]])) * S,
                f32::from(u16::from_le_bytes([src[i + 4], src[i + 5]])) * S,
            ]
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn write_single_tile_frame(
    tile_out: &[f32],
    oh: usize,
    ow: usize,
    src: &[u8],
    fmt: PixelFormat,
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    dst: &mut [u8],
) {
    let o_plane = oh * ow;
    let r_src = &tile_out[..o_plane];
    let g_src = &tile_out[o_plane..o_plane * 2];
    let b_src = &tile_out[o_plane * 2..o_plane * 3];
    let bpp = fmt.bytes_per_pixel();
    let row_bytes = out_w * bpp;
    let sx_ratio = in_w as f32 / out_w as f32;
    let sy_ratio = in_h as f32 / out_h as f32;

    dst.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let ty = y.min(oh.saturating_sub(1));
            let sy = ((y as f32 + 0.5) * sy_ratio - 0.5).clamp(0.0, (in_h - 1) as f32) as usize;
            let sr = ty * ow;
            for x in 0..out_w {
                let tx = x.min(ow.saturating_sub(1));
                let sp = sr + tx;
                let r = r_src[sp];
                let g = g_src[sp];
                let b = b_src[sp];
                write_pixel(dst_row, x, r, g, b, src, fmt, in_w, sy, x, sx_ratio);
            }
        });
}

#[allow(clippy::too_many_arguments)]
fn write_upscaled_frame(
    acc: &[f32],
    wsum: &[f32],
    src: &[u8],
    fmt: PixelFormat,
    in_w: usize,
    in_h: usize,
    out_w: usize,
    out_h: usize,
    dst: &mut [u8],
) {
    let bpp = fmt.bytes_per_pixel();
    let row_bytes = out_w * bpp;
    let acc_row_len = out_w * 3;
    let sx_ratio = in_w as f32 / out_w as f32;
    let sy_ratio = in_h as f32 / out_h as f32;

    dst.par_chunks_mut(row_bytes)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let acc_row = &acc[y * acc_row_len..(y + 1) * acc_row_len];
            let w_row = &wsum[y * out_w..(y + 1) * out_w];
            let sy = ((y as f32 + 0.5) * sy_ratio - 0.5).clamp(0.0, (in_h - 1) as f32) as usize;
            for x in 0..out_w {
                let wv = w_row[x];
                let inv = if wv > 0.0 { 1.0 / wv } else { 1.0 };
                let di3 = x * 3;
                let r = (acc_row[di3] * inv).clamp(0.0, 1.0);
                let g = (acc_row[di3 + 1] * inv).clamp(0.0, 1.0);
                let b = (acc_row[di3 + 2] * inv).clamp(0.0, 1.0);
                write_pixel(dst_row, x, r, g, b, src, fmt, in_w, sy, x, sx_ratio);
            }
        });
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn write_pixel(
    dst_row: &mut [u8],
    dst_x: usize,
    r: f32,
    g: f32,
    b: f32,
    src: &[u8],
    fmt: PixelFormat,
    in_w: usize,
    sy: usize,
    out_x: usize,
    sx_ratio: f32,
) {
    match fmt {
        PixelFormat::Rgb8 => {
            let di = dst_x * 3;
            dst_row[di] = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            dst_row[di + 1] = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            dst_row[di + 2] = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
        }
        PixelFormat::Rgba8 => {
            let sx =
                ((out_x as f32 + 0.5) * sx_ratio - 0.5).clamp(0.0, (in_w - 1) as f32) as usize;
            let di = dst_x * 4;
            dst_row[di] = (r * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            dst_row[di + 1] = (g * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            dst_row[di + 2] = (b * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            dst_row[di + 3] = src[(sy * in_w + sx) * 4 + 3];
        }
        PixelFormat::Rgb16 => {
            let di = dst_x * 6;
            let rv = (r * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let gv = (g * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let bv = (b * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            dst_row[di..di + 2].copy_from_slice(&rv.to_le_bytes());
            dst_row[di + 2..di + 4].copy_from_slice(&gv.to_le_bytes());
            dst_row[di + 4..di + 6].copy_from_slice(&bv.to_le_bytes());
        }
        PixelFormat::Rgba16 => {
            let sx =
                ((out_x as f32 + 0.5) * sx_ratio - 0.5).clamp(0.0, (in_w - 1) as f32) as usize;
            let di = dst_x * 8;
            let rv = (r * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let gv = (g * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            let bv = (b * 65535.0 + 0.5).clamp(0.0, 65535.0) as u16;
            dst_row[di..di + 2].copy_from_slice(&rv.to_le_bytes());
            dst_row[di + 2..di + 4].copy_from_slice(&gv.to_le_bytes());
            dst_row[di + 4..di + 6].copy_from_slice(&bv.to_le_bytes());
            let sa = (sy * in_w + sx) * 8 + 6;
            dst_row[di + 6..di + 8].copy_from_slice(&src[sa..sa + 2]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recommended_sr_cpu_threads_leaves_headroom() {
        let auto = recommended_sr_cpu_threads(0);
        assert!(auto >= 2 && auto <= 4, "auto cap was {auto}");
        assert_eq!(recommended_sr_cpu_threads(1), 1);
    }

    #[test]
    fn single_tile_write_matches_rgb8_pixels() {
        let src = vec![0u8; 2 * 2 * 3];
        let tile = vec![
            // R plane (2x2)
            1.0, 0.0, 0.5, 0.25, // G plane
            0.0, 1.0, 0.5, 0.5, // B plane
            0.0, 0.0, 1.0, 0.75,
        ];
        let mut dst = vec![0u8; 2 * 2 * 3];
        write_single_tile_frame(&tile, 2, 2, &src, PixelFormat::Rgb8, 2, 2, 2, 2, &mut dst);
        assert_eq!(&dst[0..3], &[255, 0, 0]);
        assert_eq!(&dst[3..6], &[0, 255, 0]);
        assert_eq!(&dst[6..9], &[128, 128, 255]);
        assert_eq!(&dst[9..12], &[64, 128, 191]);
    }
}
