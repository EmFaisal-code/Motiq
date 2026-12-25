use rayon::prelude::*;
use std::path::Path;

use motiq_core::{FrameDescriptor, PixelFormat, PooledFrame};
use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::TensorRef;

use crate::{ExecutionProviderKind, InferError, configure_ort_provider, init_ort_env};

pub trait VfiEngine: Send {
    fn provider_name(&self) -> &str;
    fn interpolate(
        &mut self,
        frame_a: &PooledFrame,
        frame_b: &PooledFrame,
        timestep: f32,
        output: &mut PooledFrame,
    ) -> Result<(), InferError>;
}

/// ONNX Runtime RIFE engine supporting arbitrary timestep `t in (0, 1)`,
/// edge-replicated padding (multiple of 64 for RIFE v4.26), per-frame NCHW caching,
/// and horizontal-flip TTA/Ensemble averaging.
pub struct RifeOnnxEngine {
    session: Session,
    provider_used: String,
    input_names: Vec<String>,
    output_name: String,
    padding_multiple: usize,
    tta_ensemble: bool,
    width: usize,
    height: usize,
    pad_w: usize,
    pad_h: usize,
    buf0: Vec<f32>,
    buf1: Vec<f32>,
    buf0_flip: Vec<f32>,
    buf1_flip: Vec<f32>,
    ensemble_acc: Vec<f32>,
    cached_idx0: Option<u64>,
    cached_idx1: Option<u64>,
}

impl RifeOnnxEngine {
    pub fn load(
        model_path: &Path,
        descriptor: FrameDescriptor,
        provider: ExecutionProviderKind,
        padding_multiple: usize,
        tta_ensemble: bool,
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
                "Selected model only provides Vulkan (ncnn) weights ({}). Switch Inference Backend to Vulkan FP16 or select RIFE v4.26 (ONNX).",
                model_path.display()
            )));
        }

        let (_dylib, env) = init_ort_env()?;
        let mut builder = Session::builder(&env)?
            .with_optimization_level(GraphOptimizationLevel::Level3)?;

        if intra_threads > 0 {
            builder = builder.with_intra_threads(intra_threads)?;
        }

        let (mut builder, provider_used) = configure_ort_provider(builder, provider)?;

        let session = builder.commit_from_file(model_path)?;
        let input_names: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| i.name().to_string())
            .collect();
        let output_name = session
            .outputs()
            .first()
            .map(|o| o.name().to_string())
            .ok_or_else(|| InferError::Ort("model declares no output tensor".to_string()))?;

        let mult = padding_multiple.max(1);
        let width = descriptor.width as usize;
        let height = descriptor.height as usize;
        let pad_w = width.div_ceil(mult) * mult;
        let pad_h = height.div_ceil(mult) * mult;
        let elem_count = 3 * pad_h * pad_w;

        Ok(Self {
            session,
            provider_used,
            input_names,
            output_name,
            padding_multiple: mult,
            tta_ensemble,
            width,
            height,
            pad_w,
            pad_h,
            buf0: vec![0.0; elem_count],
            buf1: vec![0.0; elem_count],
            buf0_flip: if tta_ensemble { vec![0.0; elem_count] } else { Vec::new() },
            buf1_flip: if tta_ensemble { vec![0.0; elem_count] } else { Vec::new() },
            ensemble_acc: if tta_ensemble { vec![0.0; elem_count] } else { Vec::new() },
            cached_idx0: None,
            cached_idx1: None,
        })
    }

    pub fn padding_multiple(&self) -> usize {
        self.padding_multiple
    }

    pub fn padded_dimensions(&self) -> (usize, usize) {
        (self.pad_w, self.pad_h)
    }

    fn ensure_inputs_loaded(&mut self, frame_a: &PooledFrame, frame_b: &PooledFrame) {
        if self.cached_idx0 == Some(frame_b.frame_index) {
            std::mem::swap(&mut self.buf0, &mut self.buf1);
            std::mem::swap(&mut self.cached_idx0, &mut self.cached_idx1);
        }

        if self.cached_idx0 != Some(frame_a.frame_index) {
            if self.cached_idx1 == Some(frame_a.frame_index) {
                std::mem::swap(&mut self.buf0, &mut self.buf1);
                std::mem::swap(&mut self.cached_idx0, &mut self.cached_idx1);
            } else {
                pack_frame_to_nchw_edge_pad(
                    frame_a.as_slice(),
                    frame_a.descriptor.format,
                    self.width,
                    self.height,
                    self.pad_w,
                    self.pad_h,
                    &mut self.buf0,
                );
                self.cached_idx0 = Some(frame_a.frame_index);
            }
        }

        if self.cached_idx1 != Some(frame_b.frame_index) {
            pack_frame_to_nchw_edge_pad(
                frame_b.as_slice(),
                frame_b.descriptor.format,
                self.width,
                self.height,
                self.pad_w,
                self.pad_h,
                &mut self.buf1,
            );
            self.cached_idx1 = Some(frame_b.frame_index);
        }
    }
}

fn flip_nchw_horizontal(src: &[f32], pad_w: usize, pad_h: usize, dst: &mut [f32]) {
    let plane = pad_w * pad_h;
    for c in 0..3 {
        let base = c * plane;
        for y in 0..pad_h {
            let row = base + y * pad_w;
            for x in 0..pad_w {
                dst[row + x] = src[row + (pad_w - 1 - x)];
            }
        }
    }
}

impl VfiEngine for RifeOnnxEngine {
    fn provider_name(&self) -> &str {
        &self.provider_used
    }

    fn interpolate(
        &mut self,
        frame_a: &PooledFrame,
        frame_b: &PooledFrame,
        timestep: f32,
        output: &mut PooledFrame,
    ) -> Result<(), InferError> {
        self.ensure_inputs_loaded(frame_a, frame_b);

        let shape_4d = [1usize, 3, self.pad_h, self.pad_w];
        let t_val = [timestep.clamp(0.0, 1.0)];

        if !self.tta_ensemble {
            let t0 = TensorRef::from_array_view((shape_4d, self.buf0.as_slice()))?;
            let t1 = TensorRef::from_array_view((shape_4d, self.buf1.as_slice()))?;

            let outputs = if self.input_names.len() == 3 {
                let tt = TensorRef::from_array_view(([1usize], t_val.as_slice()))?;
                self.session.run(ort::inputs![
                    self.input_names[0].as_str() => t0,
                    self.input_names[1].as_str() => t1,
                    self.input_names[2].as_str() => tt,
                ])?
            } else if self.input_names.len() == 2 {
                self.session.run(ort::inputs![
                    self.input_names[0].as_str() => t0,
                    self.input_names[1].as_str() => t1,
                ])?
            } else {
                return Err(InferError::Ort(format!(
                    "unsupported RIFE ONNX input count: {}",
                    self.input_names.len()
                )));
            };

            let out_val = outputs.get(self.output_name.as_str()).ok_or_else(|| {
                InferError::Ort(format!("missing output tensor {}", self.output_name))
            })?;
            let (_out_shape, out_data) = out_val.try_extract_tensor::<f32>()?;

            unpack_nchw_to_frame(
                out_data,
                self.pad_w,
                self.pad_h,
                self.width,
                self.height,
                output.descriptor.format,
                frame_a.as_slice(),
                frame_b.as_slice(),
                timestep,
                output.as_mut_slice(),
            );
            return Ok(());
        }

        // Pass 1: standard orientation
        {
            let t0 = TensorRef::from_array_view((shape_4d, self.buf0.as_slice()))?;
            let t1 = TensorRef::from_array_view((shape_4d, self.buf1.as_slice()))?;
            let outputs = if self.input_names.len() == 3 {
                let tt = TensorRef::from_array_view(([1usize], t_val.as_slice()))?;
                self.session.run(ort::inputs![
                    self.input_names[0].as_str() => t0,
                    self.input_names[1].as_str() => t1,
                    self.input_names[2].as_str() => tt,
                ])?
            } else {
                self.session.run(ort::inputs![
                    self.input_names[0].as_str() => t0,
                    self.input_names[1].as_str() => t1,
                ])?
            };
            let out_val = outputs.get(self.output_name.as_str()).ok_or_else(|| {
                InferError::Ort(format!("missing output tensor {}", self.output_name))
            })?;
            let (_s, data) = out_val.try_extract_tensor::<f32>()?;
            self.ensemble_acc.copy_from_slice(data);
        }

        // Pass 2: horizontal flip TTA pass, then un-flip and average 50/50
        flip_nchw_horizontal(&self.buf0, self.pad_w, self.pad_h, &mut self.buf0_flip);
        flip_nchw_horizontal(&self.buf1, self.pad_w, self.pad_h, &mut self.buf1_flip);
        {
            let t0 = TensorRef::from_array_view((shape_4d, self.buf0_flip.as_slice()))?;
            let t1 = TensorRef::from_array_view((shape_4d, self.buf1_flip.as_slice()))?;
            let outputs = if self.input_names.len() == 3 {
                let tt = TensorRef::from_array_view(([1usize], t_val.as_slice()))?;
                self.session.run(ort::inputs![
                    self.input_names[0].as_str() => t0,
                    self.input_names[1].as_str() => t1,
                    self.input_names[2].as_str() => tt,
                ])?
            } else {
                self.session.run(ort::inputs![
                    self.input_names[0].as_str() => t0,
                    self.input_names[1].as_str() => t1,
                ])?
            };
            let out_val = outputs.get(self.output_name.as_str()).ok_or_else(|| {
                InferError::Ort(format!("missing output tensor {}", self.output_name))
            })?;
            let (_s, flipped_out) = out_val.try_extract_tensor::<f32>()?;
            let plane = self.pad_w * self.pad_h;
            for c in 0..3 {
                let base = c * plane;
                for y in 0..self.pad_h {
                    let row = base + y * self.pad_w;
                    for x in 0..self.pad_w {
                        let mirrored = flipped_out[row + (self.pad_w - 1 - x)];
                        self.ensemble_acc[row + x] = 0.5 * (self.ensemble_acc[row + x] + mirrored);
                    }
                }
            }
        }

        unpack_nchw_to_frame(
            &self.ensemble_acc,
            self.pad_w,
            self.pad_h,
            self.width,
            self.height,
            output.descriptor.format,
            frame_a.as_slice(),
            frame_b.as_slice(),
            timestep,
            output.as_mut_slice(),
        );

        Ok(())
    }
}

/// Converts interleaved RGB/RGBA (8-bit or 16-bit) to planar NCHW f32 [0.0, 1.0]
/// using edge-replication padding to avoid dark borders along the right and bottom edges.
pub fn pack_frame_to_nchw_edge_pad(
    src: &[u8],
    format: PixelFormat,
    width: usize,
    height: usize,
    pad_w: usize,
    pad_h: usize,
    dst: &mut [f32],
) {
    let plane = pad_w * pad_h;
    let (r_plane, rest) = dst.split_at_mut(plane);
    let (g_plane, b_plane) = rest.split_at_mut(plane);

    match format {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
            let stride = format.channels();
            const INV_255: f32 = 1.0 / 255.0;
            for y in 0..height {
                let src_row = &src[y * width * stride..(y + 1) * width * stride];
                let dst_off = y * pad_w;
                for x in 0..width {
                    let p = x * stride;
                    r_plane[dst_off + x] = f32::from(src_row[p]) * INV_255;
                    g_plane[dst_off + x] = f32::from(src_row[p + 1]) * INV_255;
                    b_plane[dst_off + x] = f32::from(src_row[p + 2]) * INV_255;
                }
                if pad_w > width {
                    let lr = r_plane[dst_off + width - 1];
                    let lg = g_plane[dst_off + width - 1];
                    let lb = b_plane[dst_off + width - 1];
                    r_plane[dst_off + width..dst_off + pad_w].fill(lr);
                    g_plane[dst_off + width..dst_off + pad_w].fill(lg);
                    b_plane[dst_off + width..dst_off + pad_w].fill(lb);
                }
            }
        }
        PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
            let stride = format.channels() * 2;
            const INV_65535: f32 = 1.0 / 65535.0;
            for y in 0..height {
                let src_row = &src[y * width * stride..(y + 1) * width * stride];
                let dst_off = y * pad_w;
                for x in 0..width {
                    let p = x * stride;
                    let r = u16::from_le_bytes([src_row[p], src_row[p + 1]]);
                    let g = u16::from_le_bytes([src_row[p + 2], src_row[p + 3]]);
                    let b = u16::from_le_bytes([src_row[p + 4], src_row[p + 5]]);
                    r_plane[dst_off + x] = f32::from(r) * INV_65535;
                    g_plane[dst_off + x] = f32::from(g) * INV_65535;
                    b_plane[dst_off + x] = f32::from(b) * INV_65535;
                }
                if pad_w > width {
                    let lr = r_plane[dst_off + width - 1];
                    let lg = g_plane[dst_off + width - 1];
                    let lb = b_plane[dst_off + width - 1];
                    r_plane[dst_off + width..dst_off + pad_w].fill(lr);
                    g_plane[dst_off + width..dst_off + pad_w].fill(lg);
                    b_plane[dst_off + width..dst_off + pad_w].fill(lb);
                }
            }
        }
    }

    if pad_h > height {
        let last_off = (height - 1) * pad_w;
        for y in height..pad_h {
            let dst_off = y * pad_w;
            r_plane.copy_within(last_off..last_off + pad_w, dst_off);
            g_plane.copy_within(last_off..last_off + pad_w, dst_off);
            b_plane.copy_within(last_off..last_off + pad_w, dst_off);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn unpack_nchw_to_frame(
    nchw: &[f32],
    pad_w: usize,
    pad_h: usize,
    width: usize,
    height: usize,
    format: PixelFormat,
    src_a: &[u8],
    src_b: &[u8],
    timestep: f32,
    dst: &mut [u8],
) {
    let plane = pad_w * pad_h;
    let r_plane = &nchw[0..plane];
    let g_plane = &nchw[plane..plane * 2];
    let b_plane = &nchw[plane * 2..plane * 3];
    let t = timestep.clamp(0.0, 1.0);

    match format {
        PixelFormat::Rgb8 => {
            dst.par_chunks_mut(width * 3)
                .enumerate()
                .for_each(|(y, dst_row)| {
                    let src_off = y * pad_w;
                    for x in 0..width {
                        let p = x * 3;
                        dst_row[p] = (r_plane[src_off + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst_row[p + 1] =
                            (g_plane[src_off + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                        dst_row[p + 2] =
                            (b_plane[src_off + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    }
                });
        }
        PixelFormat::Rgba8 => {
            for y in 0..height {
                let src_off = y * pad_w;
                let row_start = y * width * 4;
                let dst_row = &mut dst[row_start..row_start + width * 4];
                for x in 0..width {
                    let p = x * 4;
                    dst_row[p] = (r_plane[src_off + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[p + 1] = (g_plane[src_off + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    dst_row[p + 2] = (b_plane[src_off + x].clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    let a0 = f32::from(src_a[row_start + p + 3]);
                    let a1 = f32::from(src_b[row_start + p + 3]);
                    dst_row[p + 3] = (a0 * (1.0 - t) + a1 * t + 0.5).clamp(0.0, 255.0) as u8;
                }
            }
        }
        PixelFormat::Rgb16 => {
            for y in 0..height {
                let src_off = y * pad_w;
                let dst_row = &mut dst[y * width * 6..(y + 1) * width * 6];
                for x in 0..width {
                    let p = x * 6;
                    let r = (r_plane[src_off + x].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    let g = (g_plane[src_off + x].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    let b = (b_plane[src_off + x].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    dst_row[p..p + 2].copy_from_slice(&r.to_le_bytes());
                    dst_row[p + 2..p + 4].copy_from_slice(&g.to_le_bytes());
                    dst_row[p + 4..p + 6].copy_from_slice(&b.to_le_bytes());
                }
            }
        }
        PixelFormat::Rgba16 => {
            for y in 0..height {
                let src_off = y * pad_w;
                let row_start = y * width * 8;
                let dst_row = &mut dst[row_start..row_start + width * 8];
                for x in 0..width {
                    let p = x * 8;
                    let r = (r_plane[src_off + x].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    let g = (g_plane[src_off + x].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    let b = (b_plane[src_off + x].clamp(0.0, 1.0) * 65535.0 + 0.5) as u16;
                    let a0 = u16::from_le_bytes([src_a[row_start + p + 6], src_a[row_start + p + 7]]);
                    let a1 = u16::from_le_bytes([src_b[row_start + p + 6], src_b[row_start + p + 7]]);
                    let a = (f32::from(a0) * (1.0 - t) + f32::from(a1) * t + 0.5)
                        .clamp(0.0, 65535.0) as u16;
                    dst_row[p..p + 2].copy_from_slice(&r.to_le_bytes());
                    dst_row[p + 2..p + 4].copy_from_slice(&g.to_le_bytes());
                    dst_row[p + 4..p + 6].copy_from_slice(&b.to_le_bytes());
                    dst_row[p + 6..p + 8].copy_from_slice(&a.to_le_bytes());
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb8_nchw_edge_pad_roundtrip_is_exact() {
        let w = 5;
        let h = 3;
        let pad_w = 8;
        let pad_h = 8;
        let mut src = vec![0u8; w * h * 3];
        for (idx, byte) in src.iter_mut().enumerate() {
            *byte = ((idx * 17) % 256) as u8;
        }
        let mut nchw = vec![0.0f32; 3 * pad_w * pad_h];
        pack_frame_to_nchw_edge_pad(&src, PixelFormat::Rgb8, w, h, pad_w, pad_h, &mut nchw);

        // Verify right-edge replication on row 0
        let plane = pad_w * pad_h;
        assert_eq!(nchw[4], nchw[7]);
        assert_eq!(nchw[plane + 4], nchw[plane + 7]);

        // Verify bottom-edge replication
        assert_eq!(nchw[2 * pad_w + 1], nchw[7 * pad_w + 1]);

        let mut dst = vec![0u8; w * h * 3];
        unpack_nchw_to_frame(
            &nchw,
            pad_w,
            pad_h,
            w,
            h,
            PixelFormat::Rgb8,
            &src,
            &src,
            0.5,
            &mut dst,
        );
        assert_eq!(src, dst);
    }
}
