pub mod deadframe;
pub mod scene_split;

use std::collections::VecDeque;

use motiq_core::{DedupMode, PixelFormat, PooledFrame, RoiMask, SceneDetectConfig, SceneDetectMode};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameDiffMetrics {
    /// Mean absolute luma difference scaled to 0.0..100.0
    pub luma_mad_pct: f32,
    /// L1 histogram distance scaled to 0.0..100.0
    pub hist_delta_pct: f32,
    /// Combined scene cut score (0.0..100.0)
    pub cut_score: f32,
    /// Normalized Pearson correlation of luma structure (-1.0..1.0).
    /// High values (>= 0.58) indicate the same shot under a flash or fast camera whip.
    pub luma_corr: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameDecision {
    NormalMotion,
    StaticDuplicate,
    SceneCut,
}

/// Computes downsampled luma MAD (0..100%) and 32-bin histogram L1 delta (0..100%)
/// across RGB8/RGBA8/RGB16/RGBA16 frames in sub-millisecond time.
pub fn compute_frame_diff(a: &PooledFrame, b: &PooledFrame) -> FrameDiffMetrics {
    let w = a.descriptor.width as usize;
    let h = a.descriptor.height as usize;
    if w == 0 || h == 0 || a.descriptor != b.descriptor {
        return FrameDiffMetrics {
            luma_mad_pct: 100.0,
            hist_delta_pct: 100.0,
            cut_score: 100.0,
            luma_corr: 0.0,
        };
    }

    let sa = a.as_slice();
    let sb = b.as_slice();
    let stride_x = (w / 160).max(1);
    let stride_y = (h / 90).max(1);

    let mut hist_a = [0u32; 32];
    let mut hist_b = [0u32; 32];
    let mut mad_sum: f64 = 0.0;
    let mut sum_a: f64 = 0.0;
    let mut sum_b: f64 = 0.0;
    let mut sum_aa: f64 = 0.0;
    let mut sum_bb: f64 = 0.0;
    let mut sum_ab: f64 = 0.0;
    let mut samples: u64 = 0;

    let bpp = a.descriptor.format.bytes_per_pixel();
    let row_bytes = w * bpp;

    match a.descriptor.format {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
            for y in (0..h).step_by(stride_y) {
                let row_off = y * row_bytes;
                for x in (0..w).step_by(stride_x) {
                    let off = row_off + x * bpp;
                    let la = (77 * u32::from(sa[off])
                        + 150 * u32::from(sa[off + 1])
                        + 29 * u32::from(sa[off + 2]))
                        >> 8;
                    let lb = (77 * u32::from(sb[off])
                        + 150 * u32::from(sb[off + 1])
                        + 29 * u32::from(sb[off + 2]))
                        >> 8;
                    let fa = f64::from(la) / 255.0;
                    let fb = f64::from(lb) / 255.0;
                    mad_sum += (fa - fb).abs();
                    sum_a += fa;
                    sum_b += fb;
                    sum_aa += fa * fa;
                    sum_bb += fb * fb;
                    sum_ab += fa * fb;
                    hist_a[(la >> 3).min(31) as usize] += 1;
                    hist_b[(lb >> 3).min(31) as usize] += 1;
                    samples += 1;
                }
            }
        }
        PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
            for y in (0..h).step_by(stride_y) {
                let row_off = y * row_bytes;
                for x in (0..w).step_by(stride_x) {
                    let off = row_off + x * bpp;
                    let ra = u32::from(u16::from_le_bytes([sa[off], sa[off + 1]]));
                    let ga = u32::from(u16::from_le_bytes([sa[off + 2], sa[off + 3]]));
                    let ba = u32::from(u16::from_le_bytes([sa[off + 4], sa[off + 5]]));
                    let rb = u32::from(u16::from_le_bytes([sb[off], sb[off + 1]]));
                    let gb = u32::from(u16::from_le_bytes([sb[off + 2], sb[off + 3]]));
                    let bb = u32::from(u16::from_le_bytes([sb[off + 4], sb[off + 5]]));

                    let la = (77 * ra + 150 * ga + 29 * ba) >> 8;
                    let lb = (77 * rb + 150 * gb + 29 * bb) >> 8;
                    let fa = f64::from(la) / 65535.0;
                    let fb = f64::from(lb) / 65535.0;
                    mad_sum += (fa - fb).abs();
                    sum_a += fa;
                    sum_b += fb;
                    sum_aa += fa * fa;
                    sum_bb += fb * fb;
                    sum_ab += fa * fb;
                    hist_a[(la >> 11).min(31) as usize] += 1;
                    hist_b[(lb >> 11).min(31) as usize] += 1;
                    samples += 1;
                }
            }
        }
    }

    if samples == 0 {
        return FrameDiffMetrics {
            luma_mad_pct: 0.0,
            hist_delta_pct: 0.0,
            cut_score: 0.0,
            luma_corr: 1.0,
        };
    }

    let n = samples as f64;
    let luma_mad_pct = ((mad_sum / n) * 100.0) as f32;

    let mut hist_l1: u64 = 0;
    for i in 0..32 {
        hist_l1 += u64::from(hist_a[i].abs_diff(hist_b[i]));
    }
    // Max possible L1 distance between two normalized histograms is 2.0 * samples.
    let hist_delta_pct = ((hist_l1 as f64 / (2.0 * n)) * 100.0) as f32;
    let cut_score = (luma_mad_pct * 0.55 + hist_delta_pct * 0.45).clamp(0.0, 100.0);

    let cov = sum_ab - (sum_a * sum_b) / n;
    let var_a = (sum_aa - (sum_a * sum_a) / n).max(0.0);
    let var_b = (sum_bb - (sum_b * sum_b) / n).max(0.0);
    let denom = (var_a * var_b).sqrt();
    let luma_corr = if denom > 1e-6 {
        (cov / denom).clamp(-1.0, 1.0) as f32
    } else {
        0.0
    };

    FrameDiffMetrics {
        luma_mad_pct,
        hist_delta_pct,
        cut_score,
        luma_corr,
    }
}

/// Stateful scene cut detector supporting both Fixed and rolling Adaptive threshold modes.
pub struct SceneDetector {
    config: SceneDetectConfig,
    recent_scores: VecDeque<f32>,
}

impl SceneDetector {
    pub fn new(config: SceneDetectConfig) -> Self {
        Self {
            config,
            recent_scores: VecDeque::with_capacity(16),
        }
    }

    pub fn is_scene_cut(&mut self, metrics: FrameDiffMetrics) -> bool {
        let is_cut = match self.config.mode {
            SceneDetectMode::Disabled => false,
            SceneDetectMode::Fixed => metrics.cut_score >= self.config.fixed_threshold,
            SceneDetectMode::Adaptive => {
                if metrics.cut_score >= self.config.fixed_threshold {
                    true
                } else if metrics.luma_corr >= 0.58 && metrics.luma_mad_pct < 30.0 {
                    // Preserve continuous shots during bright VFX flashes or fast camera whips.
                    false
                } else {
                    let window_avg = if self.recent_scores.is_empty() {
                        metrics.cut_score
                    } else {
                        self.recent_scores.iter().sum::<f32>() / self.recent_scores.len() as f32
                    };
                    let min_floor = self.config.adaptive_threshold.max(4.0);
                    metrics.cut_score >= min_floor
                        && metrics.cut_score >= window_avg * 2.4 + min_floor * 0.45
                }
            }
        };

        if !is_cut {
            if self.recent_scores.len() >= 12 {
                self.recent_scores.pop_front();
            }
            self.recent_scores.push_back(metrics.cut_score);
        } else {
            self.recent_scores.clear();
        }

        is_cut
    }
}

pub fn is_duplicate_frame(mode: DedupMode, metrics: FrameDiffMetrics) -> bool {
    match mode {
        DedupMode::Off => false,
        DedupMode::StaticSkip { threshold }
        | DedupMode::SingleThreshold { threshold }
        | DedupMode::AnimeCadence { threshold, .. } => metrics.luma_mad_pct <= threshold,
    }
}

/// Linear cross-fade blend between two frames (used when Scene Cut Action is set to `Blend`).
pub fn blend_frames(a: &PooledFrame, b: &PooledFrame, alpha: f32, dst: &mut PooledFrame) {
    let t = alpha.clamp(0.0, 1.0);
    let inv = 1.0 - t;
    let fmt = dst.descriptor.format;
    let sa = a.as_slice();
    let sb = b.as_slice();
    let out = dst.as_mut_slice();

    match fmt {
        PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
            for i in 0..out.len() {
                out[i] = (f32::from(sa[i]) * inv + f32::from(sb[i]) * t + 0.5)
                    .clamp(0.0, 255.0) as u8;
            }
        }
        PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
            for i in (0..out.len()).step_by(2) {
                let va = u16::from_le_bytes([sa[i], sa[i + 1]]);
                let vb = u16::from_le_bytes([sb[i], sb[i + 1]]);
                let v = (f32::from(va) * inv + f32::from(vb) * t + 0.5).clamp(0.0, 65535.0) as u16;
                out[i..i + 2].copy_from_slice(&v.to_le_bytes());
            }
        }
    }
}

/// Applies 3D Game HUD / ROI Exclusion Masking by restoring masked pixels directly from the
/// crisp source frame (`src`) over the interpolated output (`dst`), with optional edge feathering.
pub fn apply_roi_mask(src: &PooledFrame, dst: &mut PooledFrame, mask: &RoiMask) {
    if !mask.enabled || mask.regions.is_empty() || src.descriptor != dst.descriptor {
        return;
    }

    let w = dst.descriptor.width as usize;
    let h = dst.descriptor.height as usize;
    let fmt = dst.descriptor.format;
    let bpp = fmt.bytes_per_pixel();
    let row_bytes = w * bpp;
    let feather = mask.feather_px as usize;

    let sa = src.as_slice();
    let out = dst.as_mut_slice();

    for region in &mask.regions {
        let x0 = ((region.x.clamp(0.0, 1.0) * w as f32).floor() as usize).min(w);
        let y0 = ((region.y.clamp(0.0, 1.0) * h as f32).floor() as usize).min(h);
        let x1 = (((region.x + region.width).clamp(0.0, 1.0) * w as f32).ceil() as usize).min(w);
        let y1 = (((region.y + region.height).clamp(0.0, 1.0) * h as f32).ceil() as usize).min(h);

        if x1 <= x0 || y1 <= y0 {
            continue;
        }

        if feather == 0 {
            for y in y0..y1 {
                let start = y * row_bytes + x0 * bpp;
                let end = y * row_bytes + x1 * bpp;
                out[start..end].copy_from_slice(&sa[start..end]);
            }
        } else {
            for y in y0..y1 {
                let dy = (y - y0).min(y1 - 1 - y);
                for x in x0..x1 {
                    let dx = (x - x0).min(x1 - 1 - x);
                    let edge_dist = dx.min(dy);
                    let off = y * row_bytes + x * bpp;
                    if edge_dist >= feather {
                        out[off..off + bpp].copy_from_slice(&sa[off..off + bpp]);
                    } else {
                        let weight = (edge_dist + 1) as f32 / (feather + 1) as f32;
                        let inv = 1.0 - weight;
                        match fmt {
                            PixelFormat::Rgb8 | PixelFormat::Rgba8 => {
                                for c in 0..bpp {
                                    out[off + c] = (f32::from(sa[off + c]) * weight
                                        + f32::from(out[off + c]) * inv
                                        + 0.5)
                                        .clamp(0.0, 255.0)
                                        as u8;
                                }
                            }
                            PixelFormat::Rgb16 | PixelFormat::Rgba16 => {
                                for c in (0..bpp).step_by(2) {
                                    let vs = u16::from_le_bytes([sa[off + c], sa[off + c + 1]]);
                                    let vd = u16::from_le_bytes([out[off + c], out[off + c + 1]]);
                                    let v = (f32::from(vs) * weight + f32::from(vd) * inv + 0.5)
                                        .clamp(0.0, 65535.0)
                                        as u16;
                                    out[off + c..off + c + 2].copy_from_slice(&v.to_le_bytes());
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use motiq_core::{FrameDescriptor, FramePool, NormalizedRect};

    #[test]
    fn detects_hard_scene_cut_and_identical_duplicate() {
        let desc = FrameDescriptor {
            width: 64,
            height: 64,
            format: PixelFormat::Rgb8,
        };
        let pool = FramePool::new(desc, desc.byte_len() * 4).unwrap();
        let mut dark = pool.acquire(0, 0);
        dark.as_mut_slice().fill(10);
        let mut dark2 = pool.acquire(1, 1);
        dark2.as_mut_slice().fill(10);
        let mut bright = pool.acquire(2, 2);
        bright.as_mut_slice().fill(240);

        let dup_metrics = compute_frame_diff(&dark, &dark2);
        assert!(dup_metrics.luma_mad_pct < 0.01);
        assert!(is_duplicate_frame(
            DedupMode::AnimeCadence {
                threshold: 0.5,
                max_pass: 3
            },
            dup_metrics
        ));

        let cut_metrics = compute_frame_diff(&dark, &bright);
        assert!(cut_metrics.cut_score > 80.0);
        let mut det = SceneDetector::new(SceneDetectConfig::default());
        assert!(!det.is_scene_cut(dup_metrics));
        assert!(det.is_scene_cut(cut_metrics));
    }

    #[test]
    fn roi_mask_preserves_hud_region_pixels() {
        let desc = FrameDescriptor {
            width: 20,
            height: 20,
            format: PixelFormat::Rgb8,
        };
        let pool = FramePool::new(desc, desc.byte_len() * 4).unwrap();
        let mut src = pool.acquire(0, 0);
        src.as_mut_slice().fill(200);
        let mut dst = pool.acquire(1, 1);
        dst.as_mut_slice().fill(20);

        let mask = RoiMask {
            enabled: true,
            regions: vec![NormalizedRect::new(0.0, 0.0, 0.5, 0.5).unwrap()],
            feather_px: 0,
        };
        apply_roi_mask(&src, &mut dst, &mask);

        // Top-left pixel inside mask restored to 200; bottom-right stays 20.
        assert_eq!(dst.as_slice()[0], 200);
        let br = (19 * 20 + 19) * 3;
        assert_eq!(dst.as_slice()[br], 20);
    }

    #[test]
    fn adaptive_scene_detector_ignores_brightness_flash_on_same_shot() {
        let desc = FrameDescriptor {
            width: 64,
            height: 64,
            format: PixelFormat::Rgb8,
        };
        let pool = FramePool::new(desc, desc.byte_len() * 4).unwrap();
        let mut base = pool.acquire(0, 0);
        let mut flashed = pool.acquire(1, 1);

        for y in 0..64usize {
            for x in 0..64usize {
                let v = ((x * 2 + y * 2) % 160) as u8;
                let off = (y * 64 + x) * 3;
                base.as_mut_slice()[off] = v;
                base.as_mut_slice()[off + 1] = v;
                base.as_mut_slice()[off + 2] = v;

                // Simulate a bright global VFX flash (+60 luma) on the exact same scene layout.
                let fv = v.saturating_add(60);
                flashed.as_mut_slice()[off] = fv;
                flashed.as_mut_slice()[off + 1] = fv;
                flashed.as_mut_slice()[off + 2] = fv;
            }
        }

        let metrics = compute_frame_diff(&base, &flashed);
        assert!(metrics.cut_score > 15.0, "flash score={}", metrics.cut_score);
        assert!(metrics.luma_corr > 0.9, "flash corr={}", metrics.luma_corr);

        let mut det = SceneDetector::new(SceneDetectConfig::default());
        assert!(!det.is_scene_cut(metrics));
    }
}
