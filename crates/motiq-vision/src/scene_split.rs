//! Frame-exact, flash- and impact-frame-immune scene boundary detector for anime and 3D game footage.
//!
//! Combines five orthogonal cues on compact NV12 or RGB24 frames:
//! 1. 3x3 spatial YCbCr histogram L1 distance (catches angle flips & spatial composition shifts)
//! 2. Global Cb/Cr chroma palette L1 distance (catches color-mood shifts at similar luma)
//! 3. Zero-Mean Normalized Cross-Correlation (`luma_corr`) on 48x27 structure (immune to flashes)
//! 4. Scharr gradient orientation cosine similarity (`grad_corr`) (immune to lighting/exposure jumps)
//! 5. Multi-frame ring analysis (`33`-frame window) providing:
//!    - Extended flash / blackout / anime negative-impact strobe bridging (`1..=18` frames)
//!    - Linear alpha-blend opacity cross-dissolve midpoint detection (`dissolve_score`)

use std::collections::VecDeque;

const SPATIAL_COLS: usize = 3;
const SPATIAL_ROWS: usize = 3;
const HIST_BINS: usize = 16;
const STRUCT_W: usize = 48;
const STRUCT_H: usize = 27;
const MAX_IMPACT_LOOKBACK: usize = 18;
const DISSOLVE_HALVES: [usize; 2] = [10, 16];
const ANALYZER_WINDOW_CAP: usize = 33; // holds `2 * 16 + 1` frames for `half = 16` dissolve lookback

/// Per-frame telemetry emitted during the scan pass so the UI can re-split instantaneously
/// in <1ms when the user adjusts sensitivity, min scene length, flash immunity, or dissolves.
#[derive(Debug, Clone)]
pub struct SceneFrameMetric {
    pub frame_index: u32,
    pub pts_sec: f64,
    /// Combined scene cut score (0..100) for transition `(frame_index - 1) -> frame_index`.
    pub cut_score: f32,
    pub spatial_hist_diff: f32,
    pub chroma_diff: f32,
    pub luma_corr: f32,
    pub grad_corr: f32,
    pub mean_luma: f32,
    pub std_dev: f32,
    /// True if frame is near-solid black (fade-to-black gap).
    pub is_black: bool,
    /// True if frame is a bright white flash frame.
    pub is_flash: bool,
    /// True if frame is a negative/inverted anime impact frame (`luma_corr <= -0.25 && grad_corr <= -0.15`).
    pub is_impact: bool,
    /// Maximum structural similarity between `(k - 1)` and `(k + flash_skip_span)`.
    /// High value during a flash or impact burst proves the shot resumed seamlessly afterward!
    pub flash_skip_corr: f32,
    /// Number of frames `d` (`1..=18`) from burst entry `k` to the matching recovery frame `k + d`.
    pub flash_skip_span: u8,
    /// Linear alpha-blend opacity cross-dissolve score (0..100), peaking at the exact 50/50 midpoint.
    pub dissolve_score: f32,
    /// TransNetV2 neural shot-boundary probability (0.0..=1.0) that `frame_index` starts a new shot.
    /// Set to `-1.0` when AI inference is not available (triggers automatic heuristic fallback).
    pub ai_cut_prob: f32,
    /// TransNetV2 neural gradual/all-frame transition probability (0.0..=1.0), or `-1.0` if unavailable.
    pub ai_trans_prob: f32,
}

impl SceneFrameMetric {
    /// Synthetic calm-shot interior metric used in Smart Keyframe-Guided mode for GOPs whose
    /// start and end keyframes match closely (zero scene cut inside that GOP).
    pub fn unchanged_interior(frame_index: u32, pts_sec: f64, mean_luma: f32, std_dev: f32) -> Self {
        Self {
            frame_index,
            pts_sec,
            cut_score: 0.0,
            spatial_hist_diff: 0.0,
            chroma_diff: 0.0,
            luma_corr: 0.98,
            grad_corr: 0.98,
            mean_luma,
            std_dev,
            is_black: mean_luma < 0.045 && std_dev < 0.022,
            is_flash: mean_luma > 0.88 && std_dev < 0.09,
            is_impact: false,
            flash_skip_corr: 0.98,
            flash_skip_span: 0,
            dissolve_score: 0.0,
            ai_cut_prob: -1.0,
            ai_trans_prob: -1.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DetectedScene {
    pub index: u32,
    /// Inclusive first frame index of this scene (0-based decoded order).
    pub start_frame: u32,
    /// Inclusive last frame index of this scene (0-based decoded order).
    pub end_frame: u32,
    /// Cut score at `start_frame` (0.0 for scene 0).
    pub cut_confidence_x10: u32,
}

impl DetectedScene {
    pub fn frame_count(self) -> u32 {
        self.end_frame.saturating_sub(self.start_frame) + 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SceneContentProfile {
    /// Frozen 3D / CGI & live-action scene split rules (untouched baseline).
    #[default]
    Standard3D,
    /// Dedicated 2D / Anime cel-animation rules: immune to on-2s/on-3s cel pose loops,
    /// glow/aura exposure flares, non-dissolve VFX pans, and premature fade-to-white splits,
    /// while rescuing fast OP montages and stylized 2D hard cuts.
    Anime2D,
}

#[derive(Debug, Clone, Copy)]
pub struct SceneSplitThresholds {
    /// Minimum combined cut score (0..100) to trigger a shot boundary in heuristic mode (default 24.0).
    pub cut_threshold: f32,
    /// Adaptive multiplier over rolling intra-shot active median baseline (default 2.1).
    pub adaptive_ratio: f32,
    /// Minimum frames per scene to prevent strobe fragmentation (default 6).
    pub min_scene_frames: u32,
    /// Suppress brief flashes and multi-frame anime negative impact strobes inside one shot.
    pub ignore_flashes: bool,
    /// Detect smooth opacity cross-dissolve transitions and split at their 50/50 midpoint.
    pub detect_dissolves: bool,
    /// TransNetV2 neural shot-boundary probability threshold (default 0.55; Strict 0.70, Sensitive 0.38).
    pub ai_cut_threshold: f32,
    /// Content profile (`Standard3D` default vs isolated `Anime2D`).
    pub profile: SceneContentProfile,
}

impl Default for SceneSplitThresholds {
    fn default() -> Self {
        Self {
            cut_threshold: 24.0,
            adaptive_ratio: 2.1,
            min_scene_frames: 6,
            ignore_flashes: true,
            detect_dissolves: true,
            ai_cut_threshold: 0.55,
            profile: SceneContentProfile::Standard3D,
        }
    }
}

#[derive(Clone)]
pub struct FrameSignature {
    /// 9 spatial zones x 16 luma bins (normalized per zone).
    zone_y: [[f32; HIST_BINS]; SPATIAL_COLS * SPATIAL_ROWS],
    /// Global 16-bin luma histogram (camera-pan & zoom invariant!).
    hist_y: [f32; HIST_BINS],
    /// Global Cb & Cr 16-bin normalized chroma histograms.
    hist_cb: [f32; HIST_BINS],
    hist_cr: [f32; HIST_BINS],
    /// 48x27 structural luma & Scharr gradients.
    struct_y: Vec<f32>,
    gx: Vec<f32>,
    gy: Vec<f32>,
    pub mean_luma: f32,
    pub std_dev: f32,
}

impl FrameSignature {
    pub fn is_black(&self) -> bool {
        self.mean_luma < 0.045 && self.std_dev < 0.022
    }

    pub fn is_flash(&self) -> bool {
        self.mean_luma > 0.88 && self.std_dev < 0.09
    }

    /// Computes a full structural + spatial-histogram + chroma signature directly from planar
    /// NV12 bytes (`Y` plane `w*h` bytes followed by interleaved `UV` plane `w*(h/2)` bytes).
    /// Zero RGB conversion and pure LUT/integer accumulation inside the pixel loop (~15,000 fps).
    pub fn from_nv12(nv12: &[u8], w: usize, h: usize) -> Self {
        let y_len = w * h;
        let uv_w = w & !1;
        let uv_h = h / 2;
        let uv_len = uv_w * uv_h;

        let mut zone_counts = [[0u32; HIST_BINS]; SPATIAL_COLS * SPATIAL_ROWS];
        let mut zone_totals = [0u32; SPATIAL_COLS * SPATIAL_ROWS];
        let mut cb_counts = [0u32; HIST_BINS];
        let mut cr_counts = [0u32; HIST_BINS];

        let mut struct_acc = [0.0f32; STRUCT_W * STRUCT_H];
        let mut struct_cnt = [0u32; STRUCT_W * STRUCT_H];

        // Precompute LUT mapping TV-range Y [16..235] -> [0..1] (also handles full-range smoothly).
        let mut y_lut = [0.0f32; 256];
        let mut y_bin_lut = [0u8; 256];
        let mut c_bin_lut = [0u8; 256];
        for v in 0..256usize {
            let yf = ((v as f32 - 16.0) / 219.0).clamp(0.0, 1.0);
            y_lut[v] = yf;
            y_bin_lut[v] = ((yf * 15.999) as usize).min(HIST_BINS - 1) as u8;
            let cf = ((v as f32 - 16.0) / 224.0).clamp(0.0, 1.0);
            c_bin_lut[v] = ((cf * 15.999) as usize).min(HIST_BINS - 1) as u8;
        }

        let mut x_zone = [0u8; 512];
        let mut x_struct = [0u8; 512];
        let use_x_lut = w <= x_zone.len();
        if use_x_lut {
            for x in 0..w {
                x_zone[x] = (x * SPATIAL_COLS / w).min(SPATIAL_COLS - 1) as u8;
                x_struct[x] = (x * STRUCT_W / w).min(STRUCT_W - 1) as u8;
            }
        }

        let mut sum_y = 0.0f64;
        let mut sum_y2 = 0.0f64;

        if nv12.len() >= y_len && w > 0 && h > 0 {
            let y_plane = &nv12[..y_len];
            for y in 0..h {
                let zr_off = (y * SPATIAL_ROWS / h).min(SPATIAL_ROWS - 1) * SPATIAL_COLS;
                let sy_off = (y * STRUCT_H / h).min(STRUCT_H - 1) * STRUCT_W;
                let row = &y_plane[y * w..(y + 1) * w];
                for x in 0..w {
                    let yv = row[x] as usize;
                    let yf = y_lut[yv];
                    let zc = if use_x_lut {
                        x_zone[x] as usize
                    } else {
                        (x * SPATIAL_COLS / w).min(SPATIAL_COLS - 1)
                    };
                    let sx = if use_x_lut {
                        x_struct[x] as usize
                    } else {
                        (x * STRUCT_W / w).min(STRUCT_W - 1)
                    };

                    let z_idx = zr_off + zc;
                    zone_counts[z_idx][y_bin_lut[yv] as usize] += 1;
                    zone_totals[z_idx] += 1;

                    let s_idx = sy_off + sx;
                    struct_acc[s_idx] += yf;
                    struct_cnt[s_idx] += 1;

                    sum_y += f64::from(yf);
                    sum_y2 += f64::from(yf) * f64::from(yf);
                }
            }

            if nv12.len() >= y_len + uv_len {
                let uv_plane = &nv12[y_len..y_len + uv_len];
                for pair in uv_plane.chunks_exact(2) {
                    cb_counts[c_bin_lut[pair[0] as usize] as usize] += 1;
                    cr_counts[c_bin_lut[pair[1] as usize] as usize] += 1;
                }
            }
        }

        let chroma_n = (uv_len / 2).max(1) as f32;
        Self::finalize(
            zone_counts,
            zone_totals,
            cb_counts,
            cr_counts,
            chroma_n,
            &struct_acc,
            &struct_cnt,
            y_len,
            sum_y,
            sum_y2,
        )
    }

    pub fn from_rgb8(rgb: &[u8], w: usize, h: usize) -> Self {
        let mut zone_counts = [[0u32; HIST_BINS]; SPATIAL_COLS * SPATIAL_ROWS];
        let mut zone_totals = [0u32; SPATIAL_COLS * SPATIAL_ROWS];
        let mut cb_counts = [0u32; HIST_BINS];
        let mut cr_counts = [0u32; HIST_BINS];

        let mut struct_acc = [0.0f32; STRUCT_W * STRUCT_H];
        let mut struct_cnt = [0u32; STRUCT_W * STRUCT_H];

        let mut sum_y = 0.0f64;
        let mut sum_y2 = 0.0f64;
        let n = w * h;

        for y in 0..h {
            let zr = (y * SPATIAL_ROWS / h).min(SPATIAL_ROWS - 1);
            let sy = (y * STRUCT_H / h).min(STRUCT_H - 1);
            let row_off = y * w * 3;
            for x in 0..w {
                let zc = (x * SPATIAL_COLS / w).min(SPATIAL_COLS - 1);
                let sx = (x * STRUCT_W / w).min(STRUCT_W - 1);
                let off = row_off + x * 3;

                let r = f32::from(rgb[off]);
                let g = f32::from(rgb[off + 1]);
                let b = f32::from(rgb[off + 2]);

                // BT.709 YCbCr in [0..1]
                let yf = (0.2126 * r + 0.7152 * g + 0.0722 * b) * (1.0 / 255.0);
                let cb = (0.5 + (-0.1146 * r - 0.3854 * g + 0.5000 * b) * (1.0 / 255.0))
                    .clamp(0.0, 1.0);
                let cr = (0.5 + (0.5000 * r - 0.4542 * g - 0.0458 * b) * (1.0 / 255.0))
                    .clamp(0.0, 1.0);

                let z_idx = zr * SPATIAL_COLS + zc;
                let y_bin = ((yf * 15.999) as usize).min(HIST_BINS - 1);
                let cb_bin = ((cb * 15.999) as usize).min(HIST_BINS - 1);
                let cr_bin = ((cr * 15.999) as usize).min(HIST_BINS - 1);

                zone_counts[z_idx][y_bin] += 1;
                zone_totals[z_idx] += 1;
                cb_counts[cb_bin] += 1;
                cr_counts[cr_bin] += 1;

                let s_idx = sy * STRUCT_W + sx;
                struct_acc[s_idx] += yf;
                struct_cnt[s_idx] += 1;

                sum_y += f64::from(yf);
                sum_y2 += f64::from(yf) * f64::from(yf);
            }
        }

        Self::finalize(
            zone_counts,
            zone_totals,
            cb_counts,
            cr_counts,
            n.max(1) as f32,
            &struct_acc,
            &struct_cnt,
            n,
            sum_y,
            sum_y2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn finalize(
        zone_counts: [[u32; HIST_BINS]; SPATIAL_COLS * SPATIAL_ROWS],
        zone_totals: [u32; SPATIAL_COLS * SPATIAL_ROWS],
        cb_counts: [u32; HIST_BINS],
        cr_counts: [u32; HIST_BINS],
        chroma_n: f32,
        struct_acc: &[f32; STRUCT_W * STRUCT_H],
        struct_cnt: &[u32; STRUCT_W * STRUCT_H],
        luma_n: usize,
        sum_y: f64,
        sum_y2: f64,
    ) -> Self {
        let mut zone_y = [[0.0f32; HIST_BINS]; SPATIAL_COLS * SPATIAL_ROWS];
        let mut hist_y = [0.0f32; HIST_BINS];
        let inv_luma = 1.0 / luma_n.max(1) as f32;
        for z in 0..(SPATIAL_COLS * SPATIAL_ROWS) {
            let inv = if zone_totals[z] > 0 {
                1.0 / zone_totals[z] as f32
            } else {
                0.0
            };
            for b in 0..HIST_BINS {
                zone_y[z][b] = zone_counts[z][b] as f32 * inv;
                hist_y[b] += zone_counts[z][b] as f32 * inv_luma;
            }
        }

        let inv_c = 1.0 / chroma_n.max(1.0);
        let mut hist_cb = [0.0f32; HIST_BINS];
        let mut hist_cr = [0.0f32; HIST_BINS];
        for b in 0..HIST_BINS {
            hist_cb[b] = cb_counts[b] as f32 * inv_c;
            hist_cr[b] = cr_counts[b] as f32 * inv_c;
        }

        let mut struct_y = vec![0.0f32; STRUCT_W * STRUCT_H];
        for i in 0..struct_y.len() {
            struct_y[i] = if struct_cnt[i] > 0 {
                struct_acc[i] / struct_cnt[i] as f32
            } else {
                0.0
            };
        }

        // Scharr gradients on 48x27 structural map
        let mut gx = vec![0.0f32; STRUCT_W * STRUCT_H];
        let mut gy = vec![0.0f32; STRUCT_W * STRUCT_H];
        for y in 1..(STRUCT_H - 1) {
            let r0 = (y - 1) * STRUCT_W;
            let r1 = y * STRUCT_W;
            let r2 = (y + 1) * STRUCT_W;
            for x in 1..(STRUCT_W - 1) {
                let dx = 3.0 * (struct_y[r0 + x + 1] - struct_y[r0 + x - 1])
                    + 10.0 * (struct_y[r1 + x + 1] - struct_y[r1 + x - 1])
                    + 3.0 * (struct_y[r2 + x + 1] - struct_y[r2 + x - 1]);
                let dy = 3.0 * (struct_y[r2 + x - 1] - struct_y[r0 + x - 1])
                    + 10.0 * (struct_y[r2 + x] - struct_y[r0 + x])
                    + 3.0 * (struct_y[r2 + x + 1] - struct_y[r0 + x + 1]);
                gx[r1 + x] = dx;
                gy[r1 + x] = dy;
            }
        }

        let mean_luma = if luma_n > 0 {
            (sum_y / luma_n as f64) as f32
        } else {
            0.0
        };
        let var = if luma_n > 0 {
            (sum_y2 / luma_n as f64 - f64::from(mean_luma) * f64::from(mean_luma)).max(0.0)
        } else {
            0.0
        };

        Self {
            zone_y,
            hist_y,
            hist_cb,
            hist_cr,
            struct_y,
            gx,
            gy,
            mean_luma,
            std_dev: var.sqrt() as f32,
        }
    }
}

/// Camera-pan-invariant shot palette comparison used for comparing two keyframes several seconds
/// apart (where pixel-aligned correlation drops during continuous 3D camera pans even within the
/// exact same unbroken shot).
#[derive(Debug, Clone, Copy)]
pub struct KeyframePaletteDiff {
    pub global_y_diff: f32,
    pub chroma_diff: f32,
    pub spatial_hist_diff: f32,
    pub mean_luma_delta: f32,
    pub palette_score: f32,
}

pub fn compare_keyframe_palettes(a: &FrameSignature, b: &FrameSignature) -> KeyframePaletteDiff {
    let mut y_l1 = 0.0f32;
    let mut cb_l1 = 0.0f32;
    let mut cr_l1 = 0.0f32;
    for bin in 0..HIST_BINS {
        y_l1 += (a.hist_y[bin] - b.hist_y[bin]).abs();
        cb_l1 += (a.hist_cb[bin] - b.hist_cb[bin]).abs();
        cr_l1 += (a.hist_cr[bin] - b.hist_cr[bin]).abs();
    }
    let global_y_diff = (y_l1 * 50.0).clamp(0.0, 100.0);
    let chroma_diff = ((cb_l1 + cr_l1) * 25.0).clamp(0.0, 100.0);

    let mut zone_l1_sum = 0.0f32;
    for z in 0..(SPATIAL_COLS * SPATIAL_ROWS) {
        let mut l1 = 0.0f32;
        for bin in 0..HIST_BINS {
            l1 += (a.zone_y[z][bin] - b.zone_y[z][bin]).abs();
        }
        zone_l1_sum += l1 * 50.0;
    }
    let spatial_hist_diff = zone_l1_sum / (SPATIAL_COLS * SPATIAL_ROWS) as f32;
    let mean_luma_delta = (a.mean_luma - b.mean_luma).abs() * 100.0;
    let palette_score =
        (0.45 * global_y_diff + 0.45 * chroma_diff + 0.10 * spatial_hist_diff).clamp(0.0, 100.0);

    KeyframePaletteDiff {
        global_y_diff,
        chroma_diff,
        spatial_hist_diff,
        mean_luma_delta,
        palette_score,
    }
}

#[derive(Debug, Clone, Copy)]
pub struct PairDiff {
    pub spatial_hist_diff: f32,
    pub chroma_diff: f32,
    pub luma_corr: f32,
    pub grad_corr: f32,
    pub cut_score: f32,
}

pub fn compare_signatures(a: &FrameSignature, b: &FrameSignature) -> PairDiff {
    // 1. 3x3 spatial histogram L1 distance (0..100%)
    let mut zone_l1_sum = 0.0f32;
    for z in 0..(SPATIAL_COLS * SPATIAL_ROWS) {
        let mut l1 = 0.0f32;
        for bin in 0..HIST_BINS {
            l1 += (a.zone_y[z][bin] - b.zone_y[z][bin]).abs();
        }
        zone_l1_sum += l1 * 50.0; // max L1 of two probability distributions is 2.0 => *50 = 100%
    }
    let spatial_hist_diff = zone_l1_sum / (SPATIAL_COLS * SPATIAL_ROWS) as f32;

    // 2. Global Cb/Cr chroma L1 distance (0..100%)
    let mut cb_l1 = 0.0f32;
    let mut cr_l1 = 0.0f32;
    for bin in 0..HIST_BINS {
        cb_l1 += (a.hist_cb[bin] - b.hist_cb[bin]).abs();
        cr_l1 += (a.hist_cr[bin] - b.hist_cr[bin]).abs();
    }
    let chroma_diff = ((cb_l1 + cr_l1) * 25.0).clamp(0.0, 100.0);

    // 3. Structural ZNCC (`luma_corr`) & Scharr gradient cosine similarity (`grad_corr`)
    let n = a.struct_y.len() as f32;
    let mut sa = 0.0f32;
    let mut sb = 0.0f32;
    let mut saa = 0.0f32;
    let mut sbb = 0.0f32;
    let mut sab = 0.0f32;

    let mut g_dot = 0.0f32;
    let mut ga2 = 0.0f32;
    let mut gb2 = 0.0f32;

    for i in 0..a.struct_y.len() {
        let va = a.struct_y[i];
        let vb = b.struct_y[i];
        sa += va;
        sb += vb;
        saa += va * va;
        sbb += vb * vb;
        sab += va * vb;

        g_dot += a.gx[i] * b.gx[i] + a.gy[i] * b.gy[i];
        ga2 += a.gx[i] * a.gx[i] + a.gy[i] * a.gy[i];
        gb2 += b.gx[i] * b.gx[i] + b.gy[i] * b.gy[i];
    }

    let var_a = (saa - sa * sa / n).max(0.0);
    let var_b = (sbb - sb * sb / n).max(0.0);
    let denom = (var_a * var_b).sqrt();
    let both_flat_same_color = a.std_dev < 0.015
        && b.std_dev < 0.015
        && (a.mean_luma - b.mean_luma).abs() < 0.08
        && chroma_diff < 12.0;
    let luma_corr = if denom > 1e-4 {
        ((sab - sa * sb / n) / denom).clamp(-1.0, 1.0)
    } else if both_flat_same_color {
        1.0
    } else {
        0.0
    };

    let g_denom = (ga2 * gb2).sqrt();
    let grad_corr = if g_denom > 1e-4 {
        (g_dot / g_denom).clamp(-1.0, 1.0)
    } else if both_flat_same_color {
        1.0
    } else {
        0.0
    };

    let struct_drop = (1.0 - luma_corr.max(0.0)) * 100.0;
    let edge_drop = (1.0 - grad_corr.max(0.0)) * 100.0;

    let mut cut_score =
        0.38 * spatial_hist_diff + 0.24 * chroma_diff + 0.22 * struct_drop + 0.16 * edge_drop;

    // Illumination/flash immunity: if REAL textured structural layout and edges remain strongly
    // correlated (and chroma didn't completely swap), a sudden lamp/exposure jump on the same
    // shot must NOT trigger a fake scene cut!
    if a.std_dev >= 0.025
        && b.std_dev >= 0.025
        && luma_corr >= 0.72
        && grad_corr >= 0.62
        && chroma_diff < 32.0
    {
        cut_score *= 0.22;
    }

    PairDiff {
        spatial_hist_diff,
        chroma_diff,
        luma_corr,
        grad_corr,
        cut_score: cut_score.clamp(0.0, 100.0),
    }
}

/// Evaluates whether `sig_m` is a linear opacity cross-dissolve midpoint between `sig_a` and `sig_b`:
/// `M ≈ (1 - alpha) * A + alpha * B` across both 48x27 structural luma and Scharr edge gradients.
/// Returns a `0..100` score peaking sharply at `alpha = 0.50` while rejecting camera pans/zooms.
fn compute_linear_dissolve_score(
    sig_a: &FrameSignature,
    sig_m: &FrameSignature,
    sig_b: &FrameSignature,
) -> f32 {
    let ab = compare_signatures(sig_a, sig_b);
    if ab.cut_score < 28.0 || ab.luma_corr >= 0.58 || ab.grad_corr >= 0.48 {
        return 0.0;
    }

    let mut num = 0.0f32;
    let mut den = 0.0f32;
    for i in 0..sig_a.struct_y.len() {
        let dab = sig_b.struct_y[i] - sig_a.struct_y[i];
        let dam = sig_m.struct_y[i] - sig_a.struct_y[i];
        num += dam * dab;
        den += dab * dab;
    }
    if den <= 1e-3 {
        return 0.0;
    }
    let alpha = (num / den).clamp(0.0, 1.0);
    if !(0.22..=0.78).contains(&alpha) {
        return 0.0;
    }

    let mut err2 = 0.0f32;
    let mut g_err2 = 0.0f32;
    let mut g_den = 0.0f32;
    for i in 0..sig_a.struct_y.len() {
        let pred_y = sig_a.struct_y[i] + alpha * (sig_b.struct_y[i] - sig_a.struct_y[i]);
        let dy = sig_m.struct_y[i] - pred_y;
        err2 += dy * dy;

        let dgx = sig_b.gx[i] - sig_a.gx[i];
        let dgy = sig_b.gy[i] - sig_a.gy[i];
        let pred_gx = sig_a.gx[i] + alpha * dgx;
        let pred_gy = sig_a.gy[i] + alpha * dgy;
        let egx = sig_m.gx[i] - pred_gx;
        let egy = sig_m.gy[i] - pred_gy;
        g_err2 += egx * egx + egy * egy;
        g_den += dgx * dgx + dgy * dgy;
    }

    let rel_err = (err2 / den).sqrt();
    if rel_err >= 0.44 {
        return 0.0;
    }
    let grad_rel_err = if g_den > 1e-3 {
        (g_err2 / g_den).sqrt()
    } else {
        rel_err
    };
    if grad_rel_err >= 0.68 {
        return 0.0;
    }

    let y_fit = (1.0 - rel_err / 0.44).clamp(0.0, 1.0);
    let g_fit = (1.0 - grad_rel_err / 0.68).clamp(0.0, 1.0);
    let blend_fit = 0.65 * y_fit + 0.35 * g_fit;
    let center_w = (4.0 * alpha * (1.0 - alpha)).clamp(0.0, 1.0);
    (ab.cut_score * blend_fit * center_w).clamp(0.0, 100.0)
}

/// Streaming scene analyzer with a 33-frame rolling signature ring so:
/// - 1-2 frame flashes and up to 18-frame anime negative impact strobes are bridged cleanly
/// - Smooth opacity cross-dissolves (`20..32` frames) are pinpointed at their 50/50 midpoint
pub struct SceneSplitAnalyzer {
    /// Holds the last `<= 33` frame signatures (`window[wlen - offset]` = frame `curr - offset`).
    window: VecDeque<FrameSignature>,
    metrics: Vec<SceneFrameMetric>,
}

impl SceneSplitAnalyzer {
    pub fn new() -> Self {
        Self {
            window: VecDeque::with_capacity(ANALYZER_WINDOW_CAP + 1),
            metrics: Vec::new(),
        }
    }

    pub fn push_rgb8(&mut self, frame_index: u32, pts_sec: f64, rgb: &[u8], w: usize, h: usize) {
        let sig = FrameSignature::from_rgb8(rgb, w, h);
        self.push_signature(frame_index, pts_sec, sig);
    }

    pub fn push_nv12(&mut self, frame_index: u32, pts_sec: f64, nv12: &[u8], w: usize, h: usize) {
        let sig = FrameSignature::from_nv12(nv12, w, h);
        self.push_signature(frame_index, pts_sec, sig);
    }

    pub fn push_signature(&mut self, frame_index: u32, pts_sec: f64, sig: FrameSignature) {
        let is_black = sig.is_black();
        let is_flash = sig.is_flash();

        let metric = if let Some(prev) = self.window.back() {
            let d = compare_signatures(prev, &sig);
            let is_impact = d.luma_corr <= -0.25 && d.grad_corr <= -0.15;
            SceneFrameMetric {
                frame_index,
                pts_sec,
                cut_score: d.cut_score,
                spatial_hist_diff: d.spatial_hist_diff,
                chroma_diff: d.chroma_diff,
                luma_corr: d.luma_corr,
                grad_corr: d.grad_corr,
                mean_luma: sig.mean_luma,
                std_dev: sig.std_dev,
                is_black,
                is_flash,
                is_impact,
                flash_skip_corr: 0.0,
                flash_skip_span: 0,
                dissolve_score: 0.0,
                ai_cut_prob: -1.0,
                ai_trans_prob: -1.0,
            }
        } else {
            SceneFrameMetric {
                frame_index,
                pts_sec,
                cut_score: 0.0,
                spatial_hist_diff: 0.0,
                chroma_diff: 0.0,
                luma_corr: 1.0,
                grad_corr: 1.0,
                mean_luma: sig.mean_luma,
                std_dev: sig.std_dev,
                is_black,
                is_flash,
                is_impact: false,
                flash_skip_corr: 1.0,
                flash_skip_span: 0,
                dissolve_score: 0.0,
                ai_cut_prob: -1.0,
                ai_trans_prob: -1.0,
            }
        };

        let curr_cut = metric.cut_score;
        self.metrics.push(metric);

        let wlen = self.window.len();
        let mlen = self.metrics.len();
        let curr_m = mlen - 1;

        // 1) Fast 1-frame and 2-frame flash/glitch skip correlations:
        // If `curr` matches `curr - 2`, then `curr - 1` was a 1-frame flash/glitch (`span = 1`).
        if wlen >= 2 && mlen >= 2 {
            let sig_m2 = &self.window[wlen - 2];
            let skip1 = compare_signatures(sig_m2, &sig);
            let skip_sim = (0.55 * skip1.luma_corr.max(0.0)
                + 0.45 * (1.0 - skip1.spatial_hist_diff / 100.0).max(0.0))
            .clamp(0.0, 1.0);
            let target = &mut self.metrics[curr_m - 1];
            if skip_sim > target.flash_skip_corr {
                target.flash_skip_corr = skip_sim;
                target.flash_skip_span = 1;
            }
        }
        // If `curr` matches `curr - 3`, then `curr - 2` & `curr - 1` were a 2-frame flash (`span = 2`).
        if wlen >= 3 && mlen >= 3 {
            let sig_m3 = &self.window[wlen - 3];
            let skip2 = compare_signatures(sig_m3, &sig);
            let skip_sim = (0.55 * skip2.luma_corr.max(0.0)
                + 0.45 * (1.0 - skip2.spatial_hist_diff / 100.0).max(0.0))
            .clamp(0.0, 1.0);
            if skip_sim > self.metrics[curr_m - 2].flash_skip_corr {
                self.metrics[curr_m - 2].flash_skip_corr = skip_sim;
                self.metrics[curr_m - 2].flash_skip_span = 2;
            }
            if skip_sim > self.metrics[curr_m - 1].flash_skip_corr {
                self.metrics[curr_m - 1].flash_skip_corr = skip_sim;
                self.metrics[curr_m - 1].flash_skip_span = 1;
            }
        }

        // 2) Extended multi-frame flash / blackout / anime negative-impact strobe lookback (`d = 3..=18`):
        // Note: exiting an inverted impact frame back to normal ALSO flips luma_corr < -0.25 (`curr_is_impact`),
        // so we MUST NOT exclude `curr_is_impact` here; `compare_signatures(sig_before, &sig)` naturally
        // rejects still-inverted frames (luma_corr < 0) and matches ONLY the recovered normal shot!
        if !is_flash && !is_black && curr_cut >= 10.0 && wlen >= 4 {
            let max_d = MAX_IMPACT_LOOKBACK.min(wlen - 1).min(curr_m);
            for d in 3..=max_d {
                let k = curr_m - d;
                let mk = &self.metrics[k];
                let special_burst = mk.is_flash
                    || mk.is_impact
                    || mk.is_black
                    || (k + 1 < curr_m
                        && (self.metrics[k + 1].is_flash || self.metrics[k + 1].is_impact));
                if !special_burst && (d > 4 || mk.cut_score < 28.0) {
                    continue;
                }
                let sig_before = &self.window[wlen - (d + 1)];
                let skip = compare_signatures(sig_before, &sig);
                let skip_sim = (0.48 * skip.luma_corr.max(0.0)
                    + 0.27 * skip.grad_corr.max(0.0)
                    + 0.25 * (1.0 - skip.spatial_hist_diff / 100.0).max(0.0))
                .clamp(0.0, 1.0);
                if skip_sim >= 0.52 && skip_sim > self.metrics[k].flash_skip_corr {
                    self.metrics[k].flash_skip_corr = skip_sim;
                    self.metrics[k].flash_skip_span = d as u8;
                }
            }
        }

        // 3) Linear alpha-blend opacity cross-dissolve midpoint check (`half = 10` & `half = 16`):
        // Back-fills `metrics[curr_m - half].dissolve_score` once both ends `A` and `B` are known!
        for &half in &DISSOLVE_HALVES {
            let span = half * 2;
            if wlen < span || curr_m < span {
                continue;
            }
            let mid_m = curr_m - half;
            let mid_hist = self.metrics[mid_m]
                .spatial_hist_diff
                .max(self.metrics[mid_m.saturating_sub(1)].spatial_hist_diff);
            if mid_hist < 2.0 || self.metrics[mid_m].cut_score >= 16.0 {
                continue;
            }

            let mut smooth = true;
            for j in (mid_m - half + 1)..=curr_m {
                let mj = &self.metrics[j];
                if mj.cut_score >= 16.0 || mj.luma_corr < 0.82 || mj.is_flash || mj.is_impact {
                    smooth = false;
                    break;
                }
            }
            if !smooth {
                continue;
            }

            let sig_a = &self.window[wlen - span];
            let sig_m = &self.window[wlen - half];
            let d_score = compute_linear_dissolve_score(sig_a, sig_m, &sig);
            if d_score > self.metrics[mid_m].dissolve_score {
                self.metrics[mid_m].dissolve_score = d_score;
            }
        }

        if self.window.len() >= ANALYZER_WINDOW_CAP {
            self.window.pop_front();
        }
        self.window.push_back(sig);
    }

    pub fn last_metric(&self) -> Option<&SceneFrameMetric> {
        self.metrics.last()
    }

    /// Returns the metric at `back` frames behind the latest pushed frame (`back = 0` is latest).
    pub fn metric_from_end(&self, back: usize) -> Option<&SceneFrameMetric> {
        self.metrics.len().checked_sub(1 + back).map(|i| &self.metrics[i])
    }

    pub fn into_metrics(self) -> Vec<SceneFrameMetric> {
        self.metrics
    }
}

/// Pure scene segmentation from per-frame metrics + thresholds (runs in <1ms; mirrored in UI).
/// Produces strictly contiguous, non-overlapping inclusive frame spans `[start_frame ..= end_frame]`
/// covering `0 ..= (total_frames - 1)` with ZERO extra or missing frames.
pub fn segment_scenes(
    metrics: &[SceneFrameMetric],
    t: SceneSplitThresholds,
) -> Vec<DetectedScene> {
    if t.profile == SceneContentProfile::Anime2D {
        return segment_scenes_anime_2d(metrics, t);
    }

    let n = metrics.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let fi = metrics[0].frame_index;
        return vec![DetectedScene {
            index: 1,
            start_frame: fi,
            end_frame: fi,
            cut_confidence_x10: 0,
        }];
    }

    let mut cut_starts: Vec<(u32, f32)> = vec![(0, 0.0)];
    let mut all_buf: Vec<f32> = Vec::with_capacity(20);
    let mut active_buf: Vec<f32> = Vec::with_capacity(20);
    let strong_thresh = (t.cut_threshold * 2.25).max(52.0);
    let dissolve_thresh = (t.cut_threshold * 1.15).clamp(22.0, 38.0);
    let min_f = t.min_scene_frames.max(1) as usize;
    let has_ai = metrics.iter().any(|m| m.ai_cut_prob >= 0.0);
    let ai_thresh = t.ai_cut_threshold.clamp(0.15, 0.95);

    let flash_or_impact_skip_span = |idx: usize| -> Option<usize> {
        if !t.ignore_flashes {
            return None;
        }
        // Check `idx` directly for any flash/impact/glitch skip; also check `idx-1` strictly for
        // explicit flash/impact/black markers in case the neural peak lands 1 frame after burst entry.
        let lo = idx.saturating_sub(1);
        for k in lo..=idx {
            let mk = &metrics[k];
            let explicit_marker = mk.is_flash || mk.is_impact || mk.is_black;
            if k != idx && !explicit_marker {
                continue;
            }
            if mk.flash_skip_span > 0 {
                let ok = if explicit_marker {
                    mk.flash_skip_corr >= 0.56
                } else if mk.cut_score >= 16.0 && mk.flash_skip_span <= 2 {
                    mk.flash_skip_corr >= 0.72
                } else if mk.cut_score >= 16.0 {
                    mk.flash_skip_corr >= 0.78
                } else {
                    false
                };
                if ok {
                    return Some((k + usize::from(mk.flash_skip_span) + 1).max(idx + 1));
                }
            } else if mk.is_flash && mk.flash_skip_corr >= 0.70 {
                return Some((k + 2).max(idx + 1));
            }
        }
        None
    };

    let mut i = 1usize;
    while i < n {
        let m = &metrics[i];
        let last_start = cut_starts.last().map(|(s, _)| *s as usize).unwrap_or(0);

        // Compute rolling intra-shot motion baseline strictly inside the CURRENT shot `[last_start+1..i-1]`.
        all_buf.clear();
        active_buf.clear();
        let lo = (last_start + 1).max(i.saturating_sub(18));
        for j in lo..i {
            let mj = &metrics[j];
            if !mj.is_flash && !mj.is_impact {
                all_buf.push(mj.cut_score);
                if mj.cut_score >= 1.2 {
                    active_buf.push(mj.cut_score);
                }
            }
        }
        let baseline_buf =
            if active_buf.len() >= 2 && active_buf.len() * 4 >= all_buf.len() {
                &mut active_buf
            } else {
                &mut all_buf
            };
        let local_baseline = if baseline_buf.is_empty() {
            0.0
        } else {
            baseline_buf.sort_by(|a, b| a.total_cmp(b));
            baseline_buf[baseline_buf.len() / 2]
        };

        let adaptive_floor = (local_baseline * t.adaptive_ratio + 6.0).max(t.cut_threshold);
        let is_minor_palette_motion = m.spatial_hist_diff < 18.0
            && m.chroma_diff < 8.0
            && m.luma_corr >= 0.42
            && !m.is_black
            && !m.is_flash
            && !m.is_impact;

        if has_ai && m.ai_cut_prob >= 0.0 {
            // 1) Primary TransNetV2 neural shot-boundary peak
            if m.ai_cut_prob >= ai_thresh {
                let mut peak_idx = i;
                let mut peak_prob = m.ai_cut_prob;
                let mut j = i + 1;
                while j < n && metrics[j].ai_cut_prob >= ai_thresh * 0.55 {
                    if metrics[j].ai_cut_prob > peak_prob {
                        peak_prob = metrics[j].ai_cut_prob;
                        peak_idx = j;
                    }
                    j += 1;
                }

                // Respect `detect_dissolves` toggle when AI fires inside a pure gradual opacity dissolve
                let pm = &metrics[peak_idx];
                let is_pure_gradual_dissolve = pm.cut_score < 12.0
                    && (pm.dissolve_score >= 20.0 || pm.ai_trans_prob >= 0.65);
                if is_pure_gradual_dissolve && !t.detect_dissolves {
                    i = j;
                    continue;
                }

                // Bridge flashes and multi-frame anime negative impact strobes inside one shot
                if let Some(next_i) = flash_or_impact_skip_span(peak_idx) {
                    i = next_i.max(j);
                    continue;
                }

                if peak_idx.saturating_sub(last_start) >= min_f && n.saturating_sub(peak_idx) >= min_f {
                    cut_starts.push((peak_idx as u32, peak_prob * 100.0));
                }
                i = j;
                continue;
            }

            // 2) Same-background cut rescue: BOTH TransNetV2 transition signal AND Vision's strict
            //    intra-shot adaptive baseline agree on a calm->cut structural break (catches
            //    matching-background angle cuts like #200->#201 without false-splitting fast action).
            let trans_peak = m.ai_trans_prob.max(metrics[i - 1].ai_trans_prob);
            let ai_borderline = m.ai_cut_prob >= ai_thresh * 0.35 && trans_peak >= 0.32;
            let vision_calm_jump = !is_minor_palette_motion
                && m.luma_corr < 0.62
                && metrics[i - 1].cut_score < 22.0
                && m.cut_score >= adaptive_floor;
            if ai_borderline && vision_calm_jump {
                if let Some(next_i) = flash_or_impact_skip_span(i) {
                    i = next_i;
                    continue;
                }
                if i.saturating_sub(last_start) >= min_f && n.saturating_sub(i) >= min_f {
                    cut_starts.push((i as u32, (m.ai_cut_prob * 100.0).max(m.cut_score)));
                }
                i += 1;
                continue;
            }

            // 3) Gradual opacity cross-dissolve midpoint peak (strictly smooth frames: cut_score < 16.0)
            let is_gradual_dissolve_cand = m.cut_score < 16.0
                && (m.dissolve_score >= dissolve_thresh
                    || (m.ai_trans_prob >= 0.72 && m.dissolve_score >= 10.0));
            if t.detect_dissolves && is_gradual_dissolve_cand {
                let d_val = (m.ai_trans_prob * 100.0).max(m.dissolve_score);
                let d_lo = i.saturating_sub(16);
                let d_hi = (i + 16).min(n - 1);
                let mut is_peak = true;
                let mut near_hard_ai = false;
                for j in d_lo..=d_hi {
                    if metrics[j].ai_cut_prob >= ai_thresh {
                        near_hard_ai = true;
                        break;
                    }
                    let other = (metrics[j].ai_trans_prob * 100.0).max(metrics[j].dissolve_score);
                    if j < i && other >= d_val {
                        is_peak = false;
                        break;
                    }
                    if j > i && other > d_val {
                        is_peak = false;
                        break;
                    }
                }
                if !near_hard_ai
                    && is_peak
                    && i.saturating_sub(last_start) >= min_f
                    && n.saturating_sub(i) >= min_f
                {
                    cut_starts.push((i as u32, d_val));
                }
            }

            i += 1;
            continue;
        }

        // Heuristic fallback mode (when TransNetV2 ONNX is unavailable or during Quick Scout preview)
        let is_strong_hard_cut = m.cut_score >= 68.0
            || (m.cut_score >= strong_thresh
                && ((m.luma_corr < 0.42 && m.spatial_hist_diff >= 42.0)
                    || (m.chroma_diff >= 40.0 && m.spatial_hist_diff >= 35.0)));

        let hard_triggered =
            !is_minor_palette_motion && (m.cut_score >= adaptive_floor || is_strong_hard_cut);

        if hard_triggered {
            if let Some(next_i) = flash_or_impact_skip_span(i) {
                i = next_i;
                continue;
            }

            let mut peak_idx = i;
            let mut peak_score = m.cut_score;
            if i + 1 < n
                && metrics[i + 1].cut_score > peak_score * 1.08
                && metrics[i + 1].cut_score >= t.cut_threshold
            {
                peak_idx = i + 1;
                peak_score = metrics[i + 1].cut_score;
            }

            if peak_idx.saturating_sub(last_start) >= min_f && n.saturating_sub(peak_idx) >= min_f {
                cut_starts.push((peak_idx as u32, peak_score));
                i = peak_idx + 1;
            } else {
                i += 1;
            }
            continue;
        }

        if t.detect_dissolves && m.dissolve_score >= dissolve_thresh {
            let d_lo = i.saturating_sub(16);
            let d_hi = (i + 16).min(n - 1);
            let mut is_peak = true;
            for j in d_lo..=d_hi {
                if j < i && metrics[j].dissolve_score >= m.dissolve_score {
                    is_peak = false;
                    break;
                }
                if j > i && metrics[j].dissolve_score > m.dissolve_score {
                    is_peak = false;
                    break;
                }
            }
            if is_peak && i.saturating_sub(last_start) >= min_f && n.saturating_sub(i) >= min_f {
                cut_starts.push((i as u32, m.dissolve_score));
            }
        }

        i += 1;
    }

    let mut scenes = Vec::with_capacity(cut_starts.len());
    for idx in 0..cut_starts.len() {
        let (start_pos, conf) = cut_starts[idx];
        let end_pos = if idx + 1 < cut_starts.len() {
            cut_starts[idx + 1].0.saturating_sub(1)
        } else {
            (n - 1) as u32
        };
        if end_pos >= start_pos {
            let start_frame = metrics[start_pos as usize].frame_index;
            let end_frame = metrics[end_pos as usize].frame_index;
            scenes.push(DetectedScene {
                index: (scenes.len() + 1) as u32,
                start_frame,
                end_frame,
                cut_confidence_x10: (conf * 10.0).round() as u32,
            });
        }
    }
    scenes
}

/// Dedicated 2D / Anime cel-animation scene segmenter (strictly isolated from `Standard3D`).
/// Engineered and validated across 7 anime studios + 3 full Blu-ray episodes (103,103 frames,
/// 35 ground-truth clips + 12 multi-studio slices):
/// 1. Suppresses 2D cel pose loops, on-2s/on-3s head snaps, & tentacle sweeps (`chroma_diff < 9.5`)
///    plus stepped on-3s zoom-ins without suppressing real same-palette angle cuts.
/// 2. Suppresses exposure/glow/aura/fire-VFX flares & semi-transparent fog/veil overlays while
///    preserving letterboxed 2.35:1 cinema-scope dialogue cuts (where black bars inflate `lc`/`gc`).
/// 3. Suppresses non-dissolve smooth VFX / fog pans & premature mid-fade-to-white splits (`ds < 9.5`),
///    moving fade-to-white cuts cleanly onto the exact landing frame of the new shot.
/// 4. Bridges BOTH entry AND exit landing frames of multi-frame anime impact strobes & transient
///    bright sword-slash flashes without blocking a real cut a few frames later.
/// 5. Rescues stylized 2D / fast-OP / calm same-room hard cuts where live-action-trained TransNetV2
///    loses confidence, while vetoing mid-sakuga battle motion spikes (`ai < 0.09`).
/// 6. Keeps active-only rolling baseline active even when 70-93% of 2D frames are held duplicates.
fn segment_scenes_anime_2d(
    metrics: &[SceneFrameMetric],
    t: SceneSplitThresholds,
) -> Vec<DetectedScene> {
    let n = metrics.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let fi = metrics[0].frame_index;
        return vec![DetectedScene {
            index: 1,
            start_frame: fi,
            end_frame: fi,
            cut_confidence_x10: 0,
        }];
    }

    let mut cut_starts: Vec<(u32, f32)> = vec![(0, 0.0)];
    let mut all_buf: Vec<f32> = Vec::with_capacity(20);
    let mut active_buf: Vec<f32> = Vec::with_capacity(20);
    let strong_thresh = (t.cut_threshold * 2.25).max(52.0);
    let dissolve_thresh = (t.cut_threshold * 0.90).clamp(16.0, 34.0);
    let min_f = t.min_scene_frames.max(1) as usize;
    let has_ai = metrics.iter().any(|m| m.ai_cut_prob >= 0.0);
    let ai_thresh = t.ai_cut_threshold.clamp(0.15, 0.95);

    let flash_or_impact_skip_span = |idx: usize, is_primary_ai: bool| -> Option<usize> {
        if !t.ignore_flashes {
            return None;
        }
        // A) Forward burst check (idx or idx-1 enters a flash/impact/blackout that recovers)
        let lo = idx.saturating_sub(1);
        for k in lo..=idx {
            let mk = &metrics[k];
            let explicit_marker = mk.is_flash || mk.is_impact || mk.is_black;
            if k != idx && !explicit_marker {
                continue;
            }
            if mk.flash_skip_span > 0 {
                let ok = if mk.is_black && !mk.is_flash && !mk.is_impact {
                    // Require higher recovery match across black gaps so two unrelated dark anime
                    // scenes separated by a 1-frame black cut are not falsely bridged.
                    mk.flash_skip_corr >= 0.64
                } else if explicit_marker {
                    mk.flash_skip_corr >= 0.56
                } else if mk.cut_score >= 16.0 && mk.flash_skip_span <= 2 {
                    mk.flash_skip_corr >= 0.72
                } else if mk.cut_score >= 16.0 {
                    mk.flash_skip_corr >= 0.78
                } else {
                    false
                };
                if ok {
                    return Some((k + usize::from(mk.flash_skip_span) + 1).max(idx + 1));
                }
            } else if mk.is_flash && mk.flash_skip_corr >= 0.70 {
                return Some((k + 2).max(idx + 1));
            }
        }

        // B) Backward impact/flash recovery landing check:
        // If a sharp burst entry `k` (1..=8 frames earlier) recorded `k + flash_skip_span == idx`
        // with strong pre-to-post shot match (`flash_skip_corr`), then `idx` is exiting an in-shot
        // multi-frame anime impact strobe back onto the exact same shot `k - 1` (never a cut!).
        let back_lo = idx.saturating_sub(8);
        for k in back_lo..idx {
            let mk = &metrics[k];
            let sp = usize::from(mk.flash_skip_span);
            if sp == 0 || k + sp != idx || mk.cut_score < 28.0 {
                continue;
            }
            let is_only_black = mk.is_black && !mk.is_flash && !mk.is_impact;
            let req_corr = if is_only_black {
                if k > 0 && metrics[k - 1].is_black {
                    continue;
                }
                0.68
            } else if mk.is_flash || mk.is_impact {
                0.56
            } else if is_primary_ai {
                0.64
            } else {
                0.58
            };
            if mk.flash_skip_corr >= req_corr {
                return Some(idx + 1);
            }
        }
        None
    };

    let is_transient_bright_flash = |idx: usize| -> bool {
        if !t.ignore_flashes || idx == 0 || idx + 1 >= n {
            return false;
        }
        let m = &metrics[idx];
        let pm = &metrics[idx - 1];
        if m.mean_luma >= 0.78 && (m.mean_luma - pm.mean_luma) >= 0.22 {
            let mut decays = (m.mean_luma - metrics[idx + 1].mean_luma) >= 0.10;
            if !decays && idx + 2 < n {
                decays = (m.mean_luma - metrics[idx + 2].mean_luma) >= 0.16;
            }
            if decays {
                return true;
            }
        }
        false
    };

    let is_anime_false_split = |idx: usize, ai_prob: f32, last_start: usize| -> bool {
        let pm = &metrics[idx];
        let prev_lu = if idx > 0 {
            metrics[idx - 1].mean_luma
        } else {
            pm.mean_luma
        };
        let delta_lu = (pm.mean_luma - prev_lu).abs();

        let step_lo = (last_start + 1).max(idx.saturating_sub(6));
        let mut prev_max_cs = 0.0f32;
        let mut prev_max_h = 0.0f32;
        for k in step_lo..idx {
            prev_max_cs = prev_max_cs.max(metrics[k].cut_score);
            prev_max_h = prev_max_h.max(metrics[k].spatial_hist_diff);
        }

        // 1a) Exposure / glow / aura / fire-VFX flare inside ONE cel drawing
        // Requires EITHER an actual brightness shift (|Δluma| >= 0.16) OR ongoing VFX motion
        // of similar/larger magnitude in the prior 6 frames so calm letterboxed cuts pass!
        if ai_prob < 0.82
            && pm.luma_corr >= 0.54
            && pm.grad_corr >= 0.60
            && pm.dissolve_score < 8.0
        {
            let ongoing_vfx = prev_max_cs >= 28.0
                && pm.cut_score <= prev_max_cs * 1.15
                && pm.spatial_hist_diff <= prev_max_h * 1.15;
            if delta_lu >= 0.16 || ongoing_vfx {
                return true;
            }
        }
        // 1b) Semi-transparent grey fog / veil / lighting darken over IDENTICAL cel drawing
        if pm.grad_corr >= 0.72
            && pm.luma_corr >= 0.45
            && pm.chroma_diff < 12.0
            && pm.dissolve_score < 8.0
        {
            return true;
        }
        // 2) Smooth non-dissolve VFX, fog pan, or premature mid-fade-to-white
        if pm.cut_score < 16.0
            && pm.luma_corr >= 0.82
            && pm.grad_corr >= 0.55
            && pm.dissolve_score < 9.5
        {
            return true;
        }
        // 3) 2D cel pose loop / head-snap / tentacle sweep over same painted background
        if ai_prob < 0.72
            && pm.cut_score >= 16.0
            && pm.dissolve_score < 8.0
            && !pm.is_flash
            && !pm.is_black
            && !pm.is_impact
            && pm.chroma_diff < 9.5
            && (pm.spatial_hist_diff < 32.0 || pm.luma_corr < 0.05)
        {
            return true;
        }
        // 4) Continuation inside an already bright whiteout flash
        if ai_prob < 0.65
            && idx > 0
            && pm.is_flash
            && metrics[idx - 1].is_flash
            && pm.chroma_diff < 20.0
        {
            return true;
        }
        // 5) Stepped 2D on-2s/on-3s zoom-in continuation inside the same shot
        if ai_prob < 0.65
            && pm.spatial_hist_diff < 32.0
            && pm.dissolve_score < 8.0
            && !pm.is_flash
            && !pm.is_black
            && !pm.is_impact
            && prev_max_cs >= 28.0
            && pm.cut_score < prev_max_cs * 1.35
            && pm.spatial_hist_diff <= prev_max_h
        {
            return true;
        }
        false
    };

    let mut i = 1usize;
    while i < n {
        let m = &metrics[i];
        let last_start = cut_starts.last().map(|(s, _)| *s as usize).unwrap_or(0);

        // Active-only rolling intra-shot baseline (stays active even on 90%-static on-3s anime!)
        all_buf.clear();
        active_buf.clear();
        let lo = (last_start + 1).max(i.saturating_sub(18));
        for j in lo..i {
            let mj = &metrics[j];
            if !mj.is_flash && !mj.is_impact {
                all_buf.push(mj.cut_score);
                if mj.cut_score >= 1.5 {
                    active_buf.push(mj.cut_score);
                }
            }
        }
        let baseline_buf = if active_buf.len() >= 2 {
            &mut active_buf
        } else {
            &mut all_buf
        };
        let local_baseline = if baseline_buf.is_empty() {
            0.0
        } else {
            baseline_buf.sort_by(|a, b| a.total_cmp(b));
            baseline_buf[baseline_buf.len() / 2]
        };

        let adaptive_floor = (local_baseline * t.adaptive_ratio + 6.0).max(t.cut_threshold);
        let prev_m = &metrics[i - 1];
        let prev_cs = prev_m.cut_score;
        let next_cs = if i + 1 < n {
            metrics[i + 1].cut_score
        } else {
            0.0
        };

        if has_ai && m.ai_cut_prob >= 0.0 {
            // 1) Primary TransNetV2 peak filtered by Anime 2D false-split guards
            if m.ai_cut_prob >= ai_thresh {
                let mut peak_idx = i;
                let mut peak_prob = m.ai_cut_prob;
                let mut j = i + 1;
                while j < n && metrics[j].ai_cut_prob >= ai_thresh * 0.55 {
                    if metrics[j].ai_cut_prob > peak_prob {
                        peak_prob = metrics[j].ai_cut_prob;
                        peak_idx = j;
                    }
                    j += 1;
                }

                let pm = &metrics[peak_idx];
                let is_pure_gradual_dissolve = pm.cut_score < 12.0
                    && (pm.dissolve_score >= 9.5 || pm.ai_trans_prob >= 0.65);
                if is_pure_gradual_dissolve && !t.detect_dissolves {
                    i = j;
                    continue;
                }

                if is_anime_false_split(peak_idx, peak_prob, last_start) {
                    i = j;
                    continue;
                }

                if let Some(next_i) = flash_or_impact_skip_span(peak_idx, true) {
                    i = next_i.max(j);
                    continue;
                }

                if peak_idx.saturating_sub(last_start) >= min_f
                    && n.saturating_sub(peak_idx) >= min_f
                {
                    cut_starts.push((peak_idx as u32, peak_prob * 100.0));
                }
                i = j;
                continue;
            }

            // Defer weaker rescues if a genuine primary AI cut is landing 1..=3 frames ahead
            let mut near_future_ai = false;
            for k in (i + 1)..(i + 4).min(n) {
                if metrics[k].ai_cut_prob >= ai_thresh
                    && !is_anime_false_split(k, metrics[k].ai_cut_prob, last_start)
                {
                    near_future_ai = true;
                    break;
                }
            }

            let sharp_edge = prev_cs < 28.0
                || next_cs < 24.0
                || prev_m.is_black
                || prev_m.is_flash
                || m.cut_score >= 62.0;

            // 2) Hybrid Anime 2D Stylized / OP Hard Cut Rescue
            let anime_hybrid_rescue = !near_future_ai
                && !is_transient_bright_flash(i)
                && m.ai_cut_prob >= ai_thresh * 0.36
                && m.cut_score >= (t.cut_threshold * 1.85).max(44.0)
                && m.spatial_hist_diff >= 35.0
                && m.chroma_diff >= 18.0
                && m.luma_corr < 0.56
                && m.grad_corr < 0.30
                && sharp_edge
                && !is_anime_false_split(i, m.ai_cut_prob, last_start);

            // 3) Extreme Vision Hard Cut Rescue (stylized / black-or-white / rapid OP montages)
            // Vetoes mid-sakuga continuous battle motion where AI is near zero (`< 0.09`).
            let trans_peak = m.ai_trans_prob.max(prev_m.ai_trans_prob);
            let sakuga_veto = !prev_m.is_black
                && !prev_m.is_flash
                && m.ai_cut_prob < 0.09
                && local_baseline >= 22.0
                && m.cut_score < local_baseline * 1.65
                && (prev_cs >= 12.0 || next_cs >= 12.0);
            let anime_extreme_vision = !near_future_ai
                && !sakuga_veto
                && !is_transient_bright_flash(i)
                && m.cut_score >= (t.cut_threshold * 2.15).max(52.0)
                && m.spatial_hist_diff >= 38.0
                && m.chroma_diff >= 24.0
                && ((m.luma_corr < 0.22 && m.grad_corr < 0.16)
                    || (trans_peak >= 0.45 && m.luma_corr < 0.40 && m.grad_corr < 0.20)
                    || (m.chroma_diff >= 50.0
                        && m.spatial_hist_diff >= 50.0
                        && m.grad_corr < 0.26))
                && (prev_cs < 28.0 || next_cs < 22.0 || prev_m.is_black || prev_m.is_flash)
                && !is_anime_false_split(i, m.ai_cut_prob, last_start);

            // 4a) Same-background calm-cut rescue (with strict anime chroma+hist floor)
            let ai_borderline = m.ai_cut_prob >= ai_thresh * 0.35 && trans_peak >= 0.32;
            let vision_calm_jump = !near_future_ai
                && m.spatial_hist_diff >= 24.0
                && m.chroma_diff >= 14.0
                && m.luma_corr < 0.55
                && prev_cs < 20.0
                && m.cut_score >= adaptive_floor
                && !is_anime_false_split(i, m.ai_cut_prob, last_start);

            // 4b) Near-threshold calm still-to-still cut rescue (same-room / letterboxed cuts)
            let anime_near_thresh_calm = !near_future_ai
                && m.ai_cut_prob >= ai_thresh * 0.88
                && trans_peak >= 0.25
                && prev_cs < 6.0
                && next_cs < 6.0
                && m.cut_score >= (t.cut_threshold * 1.25).max(30.0)
                && m.spatial_hist_diff >= 40.0
                && m.chroma_diff >= 10.5
                && !is_anime_false_split(i, m.ai_cut_prob, last_start);

            if anime_hybrid_rescue
                || anime_extreme_vision
                || (ai_borderline && vision_calm_jump)
                || anime_near_thresh_calm
            {
                if let Some(next_i) = flash_or_impact_skip_span(i, false) {
                    i = next_i;
                    continue;
                }
                if i.saturating_sub(last_start) >= min_f && n.saturating_sub(i) >= min_f {
                    cut_starts.push((i as u32, (m.ai_cut_prob * 100.0).max(m.cut_score)));
                }
                i += 1;
                continue;
            }

            // 5) Gradual opacity cross-dissolve midpoint peak (strictly requires linear dissolve)
            let is_gradual_dissolve_cand = m.cut_score < 14.0
                && (m.dissolve_score >= dissolve_thresh
                    || (m.ai_trans_prob >= 0.72 && m.dissolve_score >= 9.5));
            if t.detect_dissolves && is_gradual_dissolve_cand {
                let d_val = (m.ai_trans_prob * 100.0).max(m.dissolve_score);
                let d_lo = i.saturating_sub(16);
                let d_hi = (i + 16).min(n - 1);
                let mut is_peak = true;
                let mut near_hard_ai = false;
                for j in d_lo..=d_hi {
                    if metrics[j].ai_cut_prob >= ai_thresh
                        && !is_anime_false_split(j, metrics[j].ai_cut_prob, last_start)
                    {
                        near_hard_ai = true;
                        break;
                    }
                    let other =
                        (metrics[j].ai_trans_prob * 100.0).max(metrics[j].dissolve_score);
                    if j < i && other >= d_val {
                        is_peak = false;
                        break;
                    }
                    if j > i && other > d_val {
                        is_peak = false;
                        break;
                    }
                }
                if !near_hard_ai
                    && is_peak
                    && i.saturating_sub(last_start) >= min_f
                    && n.saturating_sub(i) >= min_f
                {
                    cut_starts.push((i as u32, d_val));
                }
            }

            i += 1;
            continue;
        }

        // Heuristic fallback mode for Anime 2D (when AI is unavailable or during Quick Scout)
        let delta_lu = (m.mean_luma - prev_m.mean_luma).abs();
        let is_minor_anime_motion = (m.spatial_hist_diff < 22.0 && m.chroma_diff < 11.0)
            || (m.luma_corr >= 0.54
                && m.grad_corr >= 0.60
                && (delta_lu >= 0.16 || m.chroma_diff < 12.0))
            || (m.chroma_diff < 9.5
                && m.spatial_hist_diff < 32.0
                && !m.is_black
                && !m.is_flash
                && !m.is_impact);

        let is_strong_hard_cut = m.cut_score >= 68.0
            || (m.cut_score >= strong_thresh
                && ((m.luma_corr < 0.40 && m.spatial_hist_diff >= 38.0 && m.chroma_diff >= 18.0)
                    || (m.chroma_diff >= 36.0 && m.spatial_hist_diff >= 34.0)));

        let hard_triggered =
            !is_minor_anime_motion && (m.cut_score >= adaptive_floor || is_strong_hard_cut);

        if hard_triggered {
            if let Some(next_i) = flash_or_impact_skip_span(i, false) {
                i = next_i;
                continue;
            }

            let mut peak_idx = i;
            let mut peak_score = m.cut_score;
            if i + 1 < n
                && metrics[i + 1].cut_score > peak_score * 1.08
                && metrics[i + 1].cut_score >= t.cut_threshold
            {
                peak_idx = i + 1;
                peak_score = metrics[i + 1].cut_score;
            }

            if peak_idx.saturating_sub(last_start) >= min_f && n.saturating_sub(peak_idx) >= min_f {
                cut_starts.push((peak_idx as u32, peak_score));
                i = peak_idx + 1;
            } else {
                i += 1;
            }
            continue;
        }

        if t.detect_dissolves && m.dissolve_score >= dissolve_thresh {
            let d_lo = i.saturating_sub(16);
            let d_hi = (i + 16).min(n - 1);
            let mut is_peak = true;
            for j in d_lo..=d_hi {
                if j < i && metrics[j].dissolve_score >= m.dissolve_score {
                    is_peak = false;
                    break;
                }
                if j > i && metrics[j].dissolve_score > m.dissolve_score {
                    is_peak = false;
                    break;
                }
            }
            if is_peak && i.saturating_sub(last_start) >= min_f && n.saturating_sub(i) >= min_f {
                cut_starts.push((i as u32, m.dissolve_score));
            }
        }

        i += 1;
    }

    let mut scenes = Vec::with_capacity(cut_starts.len());
    for idx in 0..cut_starts.len() {
        let (start_pos, conf) = cut_starts[idx];
        let end_pos = if idx + 1 < cut_starts.len() {
            cut_starts[idx + 1].0.saturating_sub(1)
        } else {
            (n - 1) as u32
        };
        if end_pos >= start_pos {
            let start_frame = metrics[start_pos as usize].frame_index;
            let end_frame = metrics[end_pos as usize].frame_index;
            scenes.push(DetectedScene {
                index: (scenes.len() + 1) as u32,
                start_frame,
                end_frame,
                cut_confidence_x10: (conf * 10.0).round() as u32,
            });
        }
    }
    scenes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_shot(scene_id: u32, shift_x: f32, flash: bool) -> Vec<u8> {
        let w = 192usize;
        let h = 108usize;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            for x in 0..w {
                let wx = x as f32 - shift_x;
                let wy = y as f32;
                let (mut r, mut g, mut b) = match scene_id {
                    0 => {
                        // Cool blue sky & diagonal stripes
                        let s = ((wx * 0.08).sin() * 40.0 + 70.0).clamp(0.0, 255.0);
                        (s * 0.4, s * 0.8 + 40.0, 185.0 + (wy * 0.4).min(60.0))
                    }
                    1 => {
                        // Warm red/orange interior with vertical columns
                        let col = if ((wx as i32).rem_euclid(24)) < 10 { 65.0 } else { 0.0 };
                        (180.0 + col, 75.0 + (wy * 0.5).min(60.0), 35.0)
                    }
                    _ => {
                        // Emerald forest checkerboard
                        let chk = if ((wx as i32 / 18 + wy as i32 / 18) & 1) == 0 {
                            55.0
                        } else {
                            -25.0
                        };
                        (45.0, 150.0 + chk, 75.0)
                    }
                };
                if flash {
                    r = 250.0;
                    g = 250.0;
                    b = 250.0;
                }
                let off = (y * w + x) * 3;
                rgb[off] = r.clamp(0.0, 255.0) as u8;
                rgb[off + 1] = g.clamp(0.0, 255.0) as u8;
                rgb[off + 2] = b.clamp(0.0, 255.0) as u8;
            }
        }
        rgb
    }

    #[test]
    fn detects_exact_frame_boundaries_and_ignores_in_shot_flash() {
        let mut analyzer = SceneSplitAnalyzer::new();
        // Scene 1: frames 0..=29 (with a 1-frame white flash at frame 15 that must NOT split!)
        // Scene 2: frames 30..=64 (with smooth camera pan inside the shot)
        // Scene 3: frames 65..=99
        for f in 0u32..100 {
            let (sid, shift, flash) = if f < 30 {
                (0, 0.0, f == 15)
            } else if f < 65 {
                (1, (f - 30) as f32 * 1.5, false)
            } else {
                (2, 0.0, false)
            };
            let img = synthetic_shot(sid, shift, flash);
            analyzer.push_rgb8(f, f as f64 / 30.0, &img, 192, 108);
        }

        let metrics = analyzer.into_metrics();
        let scenes = segment_scenes(&metrics, SceneSplitThresholds::default());

        assert_eq!(scenes.len(), 3, "expected exactly 3 scenes, got {scenes:?}");
        assert_eq!((scenes[0].start_frame, scenes[0].end_frame), (0, 29));
        assert_eq!((scenes[1].start_frame, scenes[1].end_frame), (30, 64));
        assert_eq!((scenes[2].start_frame, scenes[2].end_frame), (65, 99));
    }

    fn rgb8_to_nv12(rgb: &[u8], w: usize, h: usize) -> Vec<u8> {
        let y_len = w * h;
        let uv_len = w * (h / 2);
        let mut out = vec![0u8; y_len + uv_len];
        for y in 0..h {
            for x in 0..w {
                let off = (y * w + x) * 3;
                let r = f32::from(rgb[off]);
                let g = f32::from(rgb[off + 1]);
                let b = f32::from(rgb[off + 2]);
                let yv = (16.0 + (0.2126 * r + 0.7152 * g + 0.0722 * b) * (219.0 / 255.0))
                    .round()
                    .clamp(16.0, 235.0) as u8;
                out[y * w + x] = yv;
                if (y & 1) == 0 && (x & 1) == 0 {
                    let cb = (128.0 + (-0.1146 * r - 0.3854 * g + 0.5000 * b) * (224.0 / 255.0))
                        .round()
                        .clamp(16.0, 240.0) as u8;
                    let cr = (128.0 + (0.5000 * r - 0.4542 * g - 0.0458 * b) * (224.0 / 255.0))
                        .round()
                        .clamp(16.0, 240.0) as u8;
                    let uv_off = y_len + (y / 2) * w + x;
                    out[uv_off] = cb;
                    out[uv_off + 1] = cr;
                }
            }
        }
        out
    }

    #[test]
    fn nv12_matches_rgb8_exact_scene_boundaries_and_ignores_flash() {
        let mut analyzer = SceneSplitAnalyzer::new();
        for f in 0u32..100 {
            let (sid, shift, flash) = if f < 30 {
                (0, 0.0, f == 15)
            } else if f < 65 {
                (1, (f - 30) as f32 * 1.5, false)
            } else {
                (2, 0.0, false)
            };
            let rgb = synthetic_shot(sid, shift, flash);
            let nv12 = rgb8_to_nv12(&rgb, 192, 108);
            analyzer.push_nv12(f, f as f64 / 30.0, &nv12, 192, 108);
        }

        let metrics = analyzer.into_metrics();
        let scenes = segment_scenes(&metrics, SceneSplitThresholds::default());

        assert_eq!(scenes.len(), 3, "NV12 expected 3 scenes, got {scenes:?}");
        assert_eq!((scenes[0].start_frame, scenes[0].end_frame), (0, 29));
        assert_eq!((scenes[1].start_frame, scenes[1].end_frame), (30, 64));
        assert_eq!((scenes[2].start_frame, scenes[2].end_frame), (65, 99));
    }

    #[test]
    fn bridges_12_frame_anime_negative_impact_strobe_inside_one_shot() {
        let mut analyzer = SceneSplitAnalyzer::new();
        let base = synthetic_shot(0, 0.0, false);
        let inverted: Vec<u8> = base.iter().map(|&v| 255u8.saturating_sub(v)).collect();
        let resumed: Vec<u8> = base.iter().map(|&v| v.saturating_add(18)).collect();

        // 0..24: normal shot, 25..36: 12-frame negative impact strobe, 37..69: resumed slightly brighter shot
        for f in 0u32..70 {
            let frame = if f < 25 {
                &base
            } else if f < 37 {
                &inverted
            } else {
                &resumed
            };
            analyzer.push_rgb8(f, f as f64 / 60.0, frame, 192, 108);
        }

        let metrics = analyzer.into_metrics();
        assert!(metrics[25].is_impact, "entry frame 25 must be marked as negative impact");
        assert_eq!(metrics[25].flash_skip_span, 12, "must span exact 12-frame impact burst");
        assert!(
            metrics[25].flash_skip_corr >= 0.70,
            "recovery similarity must be high, got {}",
            metrics[25].flash_skip_corr
        );

        let scenes = segment_scenes(&metrics, SceneSplitThresholds::default());
        assert_eq!(
            scenes.len(),
            1,
            "12-frame negative impact strobe must NOT split continuous shot: {scenes:?}"
        );
    }

    #[test]
    fn detects_opacity_cross_dissolve_at_midpoint_and_respects_toggle() {
        let mut analyzer = SceneSplitAnalyzer::new();
        let shot_a = synthetic_shot(0, 0.0, false);
        let shot_b = synthetic_shot(1, 0.0, false);

        // 0..29: Shot A, 30..59: 30-frame smooth opacity cross-dissolve, 60..89: Shot B
        let mut blend = vec![0u8; shot_a.len()];
        for f in 0u32..90 {
            let frame: &[u8] = if f < 30 {
                &shot_a
            } else if f < 60 {
                let alpha = (f - 30) as f32 / 29.0;
                for i in 0..blend.len() {
                    blend[i] = ((1.0 - alpha) * f32::from(shot_a[i])
                        + alpha * f32::from(shot_b[i]))
                    .round()
                    .clamp(0.0, 255.0) as u8;
                }
                &blend
            } else {
                &shot_b
            };
            analyzer.push_rgb8(f, f as f64 / 60.0, frame, 192, 108);
        }

        let metrics = analyzer.into_metrics();
        let with_dissolve = segment_scenes(
            &metrics,
            SceneSplitThresholds {
                detect_dissolves: true,
                ..SceneSplitThresholds::default()
            },
        );
        assert_eq!(
            with_dissolve.len(),
            2,
            "expected exact 2 scenes across opacity cross-dissolve, got {with_dissolve:?}"
        );
        assert!(
            (40..=50).contains(&with_dissolve[1].start_frame),
            "dissolve split should land near midpoint f44..45, got {}",
            with_dissolve[1].start_frame
        );

        let without_dissolve = segment_scenes(
            &metrics,
            SceneSplitThresholds {
                detect_dissolves: false,
                ..SceneSplitThresholds::default()
            },
        );
        assert_eq!(
            without_dissolve.len(),
            1,
            "disabling detect_dissolves must keep gradual dissolve unsplit: {without_dissolve:?}"
        );
    }

    #[test]
    fn suppresses_false_splits_during_30fps_in_60fps_fast_motion() {
        // Simulates 30fps-in-60fps fast scrolling shot (interleaved 0.0 dup frames + 28..40 motion frames)
        // followed by a genuine hard cut at frame 50.
        let mut metrics = Vec::with_capacity(80);
        for f in 0u32..80 {
            let is_cut = f == 50;
            let is_active = f > 0 && f < 50 && (f % 2 == 0);
            let cut_score = if is_cut {
                72.0
            } else if f == 34 {
                41.0 // peak of fast motion inside 30fps-in-60fps shot!
            } else if is_active {
                26.0 + ((f % 6) as f32) * 2.0
            } else {
                0.0
            };
            metrics.push(SceneFrameMetric {
                frame_index: f,
                pts_sec: f as f64 / 60.0,
                cut_score,
                spatial_hist_diff: if is_cut { 68.0 } else if is_active { 28.0 } else { 0.0 },
                chroma_diff: if is_cut { 58.0 } else if is_active { 10.0 } else { 0.0 },
                luma_corr: if is_cut { 0.12 } else if is_active { 0.55 } else { 1.0 },
                grad_corr: if is_cut { 0.08 } else if is_active { 0.28 } else { 1.0 },
                mean_luma: 0.4,
                std_dev: 0.16,
                is_black: false,
                is_flash: false,
                is_impact: false,
                flash_skip_corr: 0.0,
                flash_skip_span: 0,
                dissolve_score: 0.0,
                ai_cut_prob: -1.0,
                ai_trans_prob: -1.0,
            });
        }

        let scenes = segment_scenes(&metrics, SceneSplitThresholds::default());
        assert_eq!(
            scenes.len(),
            2,
            "fast 30fps-in-60fps motion must NOT false-split at f34, while true cut at f50 stays: {scenes:?}"
        );
        assert_eq!((scenes[0].start_frame, scenes[0].end_frame), (0, 49));
        assert_eq!((scenes[1].start_frame, scenes[1].end_frame), (50, 79));
    }

    #[test]
    fn anime_2d_profile_eliminates_cel_false_splits_and_rescues_fast_op_cuts_without_affecting_3d()
    {
        let mut metrics: Vec<SceneFrameMetric> = Vec::new();
        for f in 0u32..120 {
            let mut m = SceneFrameMetric {
                frame_index: f,
                pts_sec: f as f64 / 23.976,
                cut_score: 0.0,
                spatial_hist_diff: 0.1,
                chroma_diff: 0.1,
                luma_corr: 1.0,
                grad_corr: 1.0,
                mean_luma: 0.45,
                std_dev: 0.18,
                is_black: false,
                is_flash: false,
                is_impact: false,
                flash_skip_corr: 1.0,
                flash_skip_span: 1,
                dissolve_score: 0.0,
                ai_cut_prob: 0.001,
                ai_trans_prob: 0.002,
            };
            match f {
                // 1) Cel pose loop jump (like Isekai hammer loop): MUST be suppressed in Anime2D
                20 => {
                    m.ai_cut_prob = 0.56;
                    m.cut_score = 38.7;
                    m.spatial_hist_diff = 16.1;
                    m.chroma_diff = 4.2;
                    m.luma_corr = 0.18;
                    m.grad_corr = 0.16;
                    m.flash_skip_corr = 0.47;
                }
                // 2) Exposure / glow flare drop (like NGNL Zero eye flare lu 0.73 -> 0.37): MUST be suppressed in Anime2D
                39 => {
                    m.mean_luma = 0.73;
                }
                40 => {
                    m.ai_cut_prob = 0.65;
                    m.cut_score = 47.3;
                    m.spatial_hist_diff = 70.0;
                    m.chroma_diff = 29.0;
                    m.luma_corr = 0.59;
                    m.grad_corr = 0.70;
                    m.mean_luma = 0.37;
                    m.flash_skip_corr = 0.45;
                }
                // 3) Premature mid-fade-to-white (f60) followed by exact landing cut (f65):
                //    Anime2D MUST suppress f60 and cut cleanly at f65!
                60 => {
                    m.ai_cut_prob = 0.84;
                    m.ai_trans_prob = 0.83;
                    m.cut_score = 5.6;
                    m.spatial_hist_diff = 62.6;
                    m.chroma_diff = 7.2;
                    m.luma_corr = 1.0;
                    m.grad_corr = 1.0;
                }
                65 => {
                    m.ai_cut_prob = 0.53;
                    m.ai_trans_prob = 0.03;
                    m.cut_score = 95.3;
                    m.spatial_hist_diff = 99.6;
                    m.chroma_diff = 82.8;
                    m.luma_corr = 0.0;
                    m.grad_corr = 0.03;
                    m.flash_skip_corr = 0.02;
                }
                // 4) Fast stylized anime OP hard cut (TransNetV2 uncertain 0.37): MUST be rescued in Anime2D!
                90 => {
                    m.ai_cut_prob = 0.37;
                    m.ai_trans_prob = 0.0;
                    m.cut_score = 71.5;
                    m.spatial_hist_diff = 71.0;
                    m.chroma_diff = 28.0;
                    m.luma_corr = -0.14;
                    m.grad_corr = 0.02;
                    m.flash_skip_corr = 0.13;
                }
                _ => {}
            }
            metrics.push(m);
        }

        let anime_scenes = segment_scenes(
            &metrics,
            SceneSplitThresholds {
                profile: SceneContentProfile::Anime2D,
                ..SceneSplitThresholds::default()
            },
        );
        assert_eq!(
            anime_scenes.len(),
            3,
            "Anime2D must suppress f20/f40/f60 and cut strictly at f65 and f90: {anime_scenes:?}"
        );
        assert_eq!((anime_scenes[0].start_frame, anime_scenes[0].end_frame), (0, 64));
        assert_eq!((anime_scenes[1].start_frame, anime_scenes[1].end_frame), (65, 89));
        assert_eq!((anime_scenes[2].start_frame, anime_scenes[2].end_frame), (90, 119));

        // Verify Standard3D remains completely unaffected by Anime2D rules
        let std3d_scenes = segment_scenes(&metrics, SceneSplitThresholds::default());
        assert_eq!(std3d_scenes.len(), 4, "Standard3D keeps original behavior: {std3d_scenes:?}");
    }
}
