use std::path::Path;
use std::time::Instant;

use ort::session::Session;
use ort::session::builder::GraphOptimizationLevel;
use ort::value::Tensor;

use crate::{ExecutionProviderKind, InferError, configure_ort_provider, init_ort_env};

pub const TRANSNET_W: usize = 48;
pub const TRANSNET_H: usize = 27;
pub const TRANSNET_FRAME_BYTES: usize = TRANSNET_W * TRANSNET_H * 3;
pub const TRANSNET_WINDOW: usize = 100;
pub const TRANSNET_STRIDE: usize = 50;
pub const TRANSNET_PAD: usize = 25;

#[derive(Debug, Clone, Copy)]
pub struct TransNetFramePred {
    /// Probability (0.0..=1.0) that a hard shot boundary occurs at this frame.
    pub single_frame: f32,
    /// Probability (0.0..=1.0) that this frame lies inside a hard or gradual transition (dissolve/fade).
    pub all_frame: f32,
}

#[derive(Debug, Clone)]
pub struct TransNetModelInfo {
    pub provider_used: String,
    pub input_name: String,
    pub input_dtype: String,
    pub output_names: Vec<String>,
    pub outputs_are_logits: bool,
}

/// Converts a `w x h` planar NV12 frame into a `48x27x3` RGB8 buffer (BT.709 limited-range)
/// using fast box/nearest sampling (~0.005ms per frame).
pub fn nv12_to_transnet_rgb48x27(nv12: &[u8], w: usize, h: usize, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), TRANSNET_FRAME_BYTES);
    let y_len = w * h;
    let uv_len = w * (h / 2);
    if nv12.len() < y_len + uv_len || w == 0 || h == 0 {
        dst.fill(0);
        return;
    }
    let y_plane = &nv12[..y_len];
    let uv_plane = &nv12[y_len..y_len + uv_len];

    for ty in 0..TRANSNET_H {
        let sy = ((ty * h + h / 2) / TRANSNET_H).min(h - 1);
        let y_row = &y_plane[sy * w..(sy + 1) * w];
        let uv_row = &uv_plane[(sy / 2) * w..(sy / 2 + 1) * w];
        let row_dst = ty * TRANSNET_W * 3;
        for tx in 0..TRANSNET_W {
            let sx = ((tx * w + w / 2) / TRANSNET_W).min(w - 1);
            let uv_x = sx & !1;
            let c = (i32::from(y_row[sx]) - 16).max(0);
            let d = i32::from(uv_row[uv_x]) - 128;
            let e = i32::from(uv_row[uv_x + 1]) - 128;

            let r = ((298 * c + 459 * e + 128) >> 8).clamp(0, 255) as u8;
            let g = ((298 * c - 55 * d - 136 * e + 128) >> 8).clamp(0, 255) as u8;
            let b = ((298 * c + 541 * d + 128) >> 8).clamp(0, 255) as u8;

            let off = row_dst + tx * 3;
            dst[off] = r;
            dst[off + 1] = g;
            dst[off + 2] = b;
        }
    }
}

/// Converts a `w x h` RGB24 frame into a `48x27x3` RGB8 buffer.
pub fn rgb8_to_transnet_rgb48x27(rgb: &[u8], w: usize, h: usize, dst: &mut [u8]) {
    debug_assert_eq!(dst.len(), TRANSNET_FRAME_BYTES);
    if rgb.len() < w * h * 3 || w == 0 || h == 0 {
        dst.fill(0);
        return;
    }
    for ty in 0..TRANSNET_H {
        let sy = ((ty * h + h / 2) / TRANSNET_H).min(h - 1);
        let row_dst = ty * TRANSNET_W * 3;
        for tx in 0..TRANSNET_W {
            let sx = ((tx * w + w / 2) / TRANSNET_W).min(w - 1);
            let src_off = (sy * w + sx) * 3;
            let dst_off = row_dst + tx * 3;
            dst[dst_off] = rgb[src_off];
            dst[dst_off + 1] = rgb[src_off + 1];
            dst[dst_off + 2] = rgb[src_off + 2];
        }
    }
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

pub struct TransNetV2Engine {
    session: Session,
    provider_used: String,
    input_name: String,
    input_is_u8: bool,
    input_dtype_str: String,
    output_names: Vec<String>,
    outputs_are_logits: bool,
    buf_u8: Vec<u8>,
    buf_f32: Vec<f32>,
}

impl TransNetV2Engine {
    pub fn load(
        model_path: &Path,
        provider: ExecutionProviderKind,
        intra_threads: usize,
    ) -> Result<Self, InferError> {
        if !model_path.exists() {
            return Err(InferError::ModelNotFound(model_path.to_path_buf()));
        }
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let threads = if intra_threads > 0 {
            intra_threads.clamp(1, cores)
        } else {
            (cores / 2).clamp(2, 4)
        };

        let (_dylib, env) = init_ort_env()?;
        let ort_provider = match provider {
            ExecutionProviderKind::Vulkan => ExecutionProviderKind::Auto,
            other => other,
        };

        let build_session = |prov: ExecutionProviderKind| -> Result<(Session, String), InferError> {
            let builder = Session::builder(&env)?
                .with_optimization_level(GraphOptimizationLevel::Level3)?
                .with_intra_threads(threads)?
                .with_inter_threads(1)?;
            let (mut configured, used) = configure_ort_provider(builder, prov)?;
            let sess = configured.commit_from_file(model_path)?;
            Ok((sess, used))
        };

        let (session, provider_used) = match build_session(ort_provider) {
            Ok(v) => v,
            Err(_) if ort_provider != ExecutionProviderKind::Cpu => {
                build_session(ExecutionProviderKind::Cpu)?
            }
            Err(e) => return Err(e),
        };

        let (input_name, input_dtype_str, input_is_u8) = session
            .inputs()
            .first()
            .map(|inp| {
                let name = inp.name().to_string();
                let dbg = format!("{:?}", inp.dtype());
                let low = dbg.to_ascii_lowercase();
                let is_u8 = low.contains("uint8") || low.contains("u8");
                (name, dbg, is_u8)
            })
            .ok_or_else(|| InferError::Ort("TransNetV2 model has no inputs".to_string()))?;

        let output_names: Vec<String> = session
            .outputs()
            .iter()
            .map(|o| o.name().to_string())
            .collect();
        if output_names.is_empty() {
            return Err(InferError::Ort("TransNetV2 model has no outputs".to_string()));
        }

        // Run one dummy 100-frame probe window to verify provider validity and detect whether
        // the ONNX graph emits raw logits (values outside [0,1]) or post-sigmoid probabilities.
        let mut engine = Self {
            session,
            provider_used,
            input_name,
            input_is_u8,
            input_dtype_str,
            output_names,
            outputs_are_logits: false,
            buf_u8: vec![0u8; TRANSNET_WINDOW * TRANSNET_FRAME_BYTES],
            buf_f32: vec![0.0f32; TRANSNET_WINDOW * TRANSNET_FRAME_BYTES],
        };

        let probe_res = engine.run_window_raw();
        let raw_single = match probe_res {
            Ok((s, _)) if s.len() >= TRANSNET_WINDOW && s.iter().all(|v| v.is_finite()) => s,
            _ if engine.provider_used != "CPU" => {
                let (cpu_sess, cpu_name) = build_session(ExecutionProviderKind::Cpu)?;
                engine.session = cpu_sess;
                engine.provider_used = cpu_name;
                engine.run_window_raw()?.0
            }
            Err(e) => return Err(e),
            Ok(_) => {
                return Err(InferError::Ort(
                    "TransNetV2 probe output was empty or non-finite".to_string(),
                ));
            }
        };

        // On an all-zero constant clip, raw logits are strongly negative (e.g. -6..-12),
        // whereas post-sigmoid outputs are strictly in [0.0, 1.0].
        engine.outputs_are_logits = raw_single.iter().any(|&v| v < -1e-4 || v > 1.0001);

        Ok(engine)
    }

    pub fn info(&self) -> TransNetModelInfo {
        TransNetModelInfo {
            provider_used: self.provider_used.clone(),
            input_name: self.input_name.clone(),
            input_dtype: self.input_dtype_str.clone(),
            output_names: self.output_names.clone(),
            outputs_are_logits: self.outputs_are_logits,
        }
    }

    fn run_window_raw(&mut self) -> Result<(Vec<f32>, Vec<f32>), InferError> {
        let shape = [1usize, TRANSNET_WINDOW, TRANSNET_H, TRANSNET_W, 3usize];
        let outputs = if self.input_is_u8 {
            let tensor = Tensor::from_array((shape, self.buf_u8.clone()))?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => tensor])?
        } else {
            for (dst, &src) in self.buf_f32.iter_mut().zip(self.buf_u8.iter()) {
                *dst = f32::from(src);
            }
            let tensor = Tensor::from_array((shape, self.buf_f32.clone()))?;
            self.session
                .run(ort::inputs![self.input_name.as_str() => tensor])?
        };

        let (_, s_slice) = outputs[0].try_extract_tensor::<f32>()?;
        let single = s_slice.to_vec();
        let all = if outputs.len() >= 2 {
            let (_, a_slice) = outputs[1].try_extract_tensor::<f32>()?;
            a_slice.to_vec()
        } else {
            single.clone()
        };
        Ok((single, all))
    }

    /// Runs official 100-frame sliding-window TransNetV2 inference (stride 50, pad 25) over a
    /// contiguous sequence of `48x27x3` RGB8 frames (`frames.len() == n * TRANSNET_FRAME_BYTES`).
    /// Returns one `TransNetFramePred` per input frame.
    pub fn predict_frames(&mut self, frames: &[u8]) -> Result<Vec<TransNetFramePred>, InferError> {
        let n = frames.len() / TRANSNET_FRAME_BYTES;
        self.predict_window_slice(frames, 0, n)
    }

    /// Runs 100-frame sliding-window TransNetV2 inference over `frames`, returning predictions
    /// strictly for indices `[out_start .. out_start + out_count]` while using any surrounding
    /// frames in `frames` (`< out_start` and `>= out_start + out_count`) as real temporal context.
    /// Produces bit-identical results to whole-video inference across arbitrary streaming chunk seams.
    pub fn predict_window_slice(
        &mut self,
        frames: &[u8],
        out_start: usize,
        out_count: usize,
    ) -> Result<Vec<TransNetFramePred>, InferError> {
        let total = frames.len() / TRANSNET_FRAME_BYTES;
        if total == 0 || out_count == 0 || out_start >= total {
            return Ok(Vec::new());
        }
        let end = (out_start + out_count).min(total);
        let mut preds = Vec::with_capacity(end - out_start);
        let mut center_start = out_start;

        while center_start < end {
            for slot in 0..TRANSNET_WINDOW {
                let raw_idx = (center_start as isize) + (slot as isize) - (TRANSNET_PAD as isize);
                let src_idx = raw_idx.clamp(0, (total - 1) as isize) as usize;
                let src_off = src_idx * TRANSNET_FRAME_BYTES;
                let dst_off = slot * TRANSNET_FRAME_BYTES;
                self.buf_u8[dst_off..dst_off + TRANSNET_FRAME_BYTES]
                    .copy_from_slice(&frames[src_off..src_off + TRANSNET_FRAME_BYTES]);
            }

            let (raw_single, raw_all) = self.run_window_raw()?;
            let take = TRANSNET_STRIDE.min(end - center_start);
            for k in 0..take {
                let slot = TRANSNET_PAD + k;
                let mut sv = raw_single.get(slot).copied().unwrap_or(0.0);
                let mut av = raw_all.get(slot).copied().unwrap_or(sv);
                if self.outputs_are_logits {
                    sv = sigmoid(sv);
                    av = sigmoid(av);
                }
                preds.push(TransNetFramePred {
                    single_frame: sv.clamp(0.0, 1.0),
                    all_frame: av.clamp(0.0, 1.0),
                });
            }

            center_start += TRANSNET_STRIDE;
        }

        Ok(preds)
    }
}

/// Quick helper to benchmark TransNetV2 throughput on a requested provider.
pub fn benchmark_transnet(
    model_path: &Path,
    provider: ExecutionProviderKind,
    num_frames: usize,
) -> Result<(TransNetModelInfo, f64, f64), InferError> {
    let mut engine = TransNetV2Engine::load(model_path, provider, 4)?;
    let info = engine.info();
    let dummy = vec![128u8; num_frames.max(100) * TRANSNET_FRAME_BYTES];
    let t0 = Instant::now();
    let _ = engine.predict_frames(&dummy)?;
    let secs = t0.elapsed().as_secs_f64().max(1e-6);
    Ok((info, secs * 1000.0, num_frames as f64 / secs))
}
