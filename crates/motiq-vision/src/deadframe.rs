//! High-accuracy, illumination-invariant, camera-motion-compensated deadframe detector.
//!
//! Distinguishes five distinct frame states on anime and 3D game footage:
//! 1. `Deadframe`  — camera static, lighting steady, subject frozen (true duplicate/stagnant frame)
//! 2. `LightOnly`  — camera static, subject frozen, only lighting/flash/bloom/fade changed
//! 3. `CameraOnly` — camera panning/zooming/shaking, subject pose frozen (cel-hold on pan)
//! 4. `Active`     — genuine subject/character/object motion (including micro-motions like eye/mouth)
//! 5. `SceneCut`   — hard shot transition (protected against bright VFX flashes)

use std::collections::VecDeque;

pub const DETECT_GRID_COLS: usize = 16;
pub const DETECT_GRID_ROWS: usize = 9;
const CAM_GRID_COLS: usize = 8;
const CAM_GRID_ROWS: usize = 5;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FrameMotionClass {
    Active,
    Deadframe,
    LightOnly,
    CameraOnly,
    SceneCut,
}

impl FrameMotionClass {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Deadframe => "deadframe",
            Self::LightOnly => "light_only",
            Self::CameraOnly => "camera_only",
            Self::SceneCut => "scene_cut",
        }
    }
}

/// Top hot-block descriptor (16x9 grid cell coordinates + normalized structural residual).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotBlock {
    pub col: u8,
    pub row: u8,
    pub residual: f32,
    pub luma_delta: f32,
}

/// Full numeric telemetry emitted for every frame so the UI can re-classify instantaneously
/// when the user adjusts sensitivity or toggles Light-Only / Camera-Only rules without rescanning.
#[derive(Debug, Clone)]
pub struct FrameAnalysis {
    pub frame_index: u32,
    pub timestamp_sec: f64,
    pub classification: FrameMotionClass,
    /// Mean absolute raw luma difference (0..100%).
    pub luma_mad_pct: f32,
    /// Max per-block mean luma shift (0..100%), catches localized spotlights/flashes.
    pub max_block_luma_delta_pct: f32,
    /// Global illumination-normalized structural correlation (-1..1).
    pub global_zncc: f32,
    /// Normalized Scharr gradient orientation similarity (0..1).
    pub grad_corr: f32,
    /// Scene cut score (0..100%).
    pub cut_score: f32,
    /// Estimated global camera translation in 320x180 pixels.
    pub camera_dx: f32,
    pub camera_dy: f32,
    /// Combined camera displacement magnitude (px at 320x180 scale, includes zoom edge motion).
    pub camera_shift_px: f32,
    /// Estimated frame-to-frame zoom percentage (0.0 = no zoom, +1.0 = +1% zoom in).
    pub camera_zoom_pct: f32,
    /// Fraction of textured tiles agreeing with the rigid global camera model (0..1).
    pub camera_inlier_ratio: f32,
    /// Camera-compensated & illumination-invariant local residual score (0..100).
    /// High values mean real character/object motion even after camera & lighting compensation.
    pub residual_motion: f32,
    /// Peak single-block residual score (0..100), sensitive to eye blinks / mouth flaps.
    pub peak_block_residual: f32,
    /// Residual against the last kept active anchor frame (0..100), prevents slow-motion drift.
    pub anchor_residual: f32,
    /// Minimum local ZNCC among textured blocks (-1..1).
    pub min_block_zncc: f32,
    /// True if frame is near-solid black/single color (low texture).
    pub is_flat_frame: bool,
    /// Up to 8 blocks with highest residual motion (for visual verification overlay).
    pub hot_blocks: Vec<HotBlock>,
}

/// Tunable thresholds for classification (also mirrored in frontend for instant 0ms re-classify).
#[derive(Debug, Clone, Copy)]
pub struct DeadframeThresholds {
    /// Camera-compensated residual above this => Active character/object motion (default ~3.2).
    pub motion_residual: f32,
    /// Single high-contrast patch residual above this => Active micro-motion (default ~6.5).
    pub peak_micro_motion: f32,
    /// Accumulated residual vs last Active anchor above this => Active (catches ultra-slow motion).
    pub anchor_residual: f32,
    /// Global camera displacement (px at 320x180) above this => camera moved (default ~0.32 px).
    pub camera_shift_px: f32,
    /// Raw luma MAD (%) or localized block luma shift (%) above this => lighting changed.
    pub light_mad_pct: f32,
    pub light_block_delta_pct: f32,
    /// Hard scene cut threshold.
    pub scene_cut_score: f32,
}

impl Default for DeadframeThresholds {
    fn default() -> Self {
        Self {
            motion_residual: 0.24,
            peak_micro_motion: 0.58,
            anchor_residual: 0.38,
            camera_shift_px: 0.18,
            light_mad_pct: 1.2,
            light_block_delta_pct: 5.5,
            scene_cut_score: 26.0,
        }
    }
}

/// Precomputed multi-scale representation of a single frame at 320x180 (or smaller).
struct PreparedFrame {
    w: usize,
    h: usize,
    /// Smoothed BT.709 luma in [0.0, 1.0].
    luma: Vec<f32>,
    /// True if raw pixel or its 1px neighbor was clipped at highlight (>=0.96) or black (<=0.025).
    clipped: Vec<bool>,
    /// Scharr horizontal & vertical gradients.
    gx: Vec<f32>,
    gy: Vec<f32>,
    /// 2x downsampled luma (w/2 x h/2) for pyramid ZNCC search.
    luma_half: Vec<f32>,
    w_half: usize,
    h_half: usize,
    /// 4x downsampled luma (w/4 x h/4) for coarse wide-range camera motion search.
    luma_quarter: Vec<f32>,
    w_quarter: usize,
    h_quarter: usize,
    /// 32-bin normalized luma histogram.
    hist: [f32; 32],
    /// Global luma standard deviation (flat/black detection).
    std_dev: f32,
}

impl PreparedFrame {
    fn from_rgb8(rgb: &[u8], w: usize, h: usize) -> Self {
        let n = w * h;
        let mut raw = vec![0.0f32; n];
        let mut hist_counts = [0u32; 32];
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;

        for i in 0..n {
            let off = i * 3;
            let r = f32::from(rgb[off]);
            let g = f32::from(rgb[off + 1]);
            let b = f32::from(rgb[off + 2]);
            // BT.709 luma scaled to [0..1]
            let y = (0.2126 * r + 0.7152 * g + 0.0722 * b) * (1.0 / 255.0);
            raw[i] = y;
            let bin = ((y * 31.999) as usize).min(31);
            hist_counts[bin] += 1;
            sum += f64::from(y);
            sum_sq += f64::from(y) * f64::from(y);
        }

        let inv_n = if n > 0 { 1.0 / n as f32 } else { 0.0 };
        let mut hist = [0.0f32; 32];
        for i in 0..32 {
            hist[i] = hist_counts[i] as f32 * inv_n;
        }
        let mean = if n > 0 { sum / n as f64 } else { 0.0 };
        let var = if n > 0 {
            (sum_sq / n as f64 - mean * mean).max(0.0)
        } else {
            0.0
        };
        let std_dev = var.sqrt() as f32;

        // Mark pixels clipped at white (>=0.96) or crushed black (<=0.025) BEFORE blur,
        // dilated by 1px so 3x3 Gaussian & Scharr neighborhoods stay strictly linear on unclipped pixels.
        let mut clipped = vec![false; n];
        for y in 0..h {
            for x in 0..w {
                let v = raw[y * w + x];
                if v >= 0.96 || v <= 0.025 {
                    let y0 = y.saturating_sub(1);
                    let y1 = (y + 1).min(h - 1);
                    let x0 = x.saturating_sub(1);
                    let x1 = (x + 1).min(w - 1);
                    for ny in y0..=y1 {
                        let r = ny * w;
                        for nx in x0..=x1 {
                            clipped[r + nx] = true;
                        }
                    }
                }
            }
        }

        // 3x3 Gaussian blur ([1,2,1; 2,4,2; 1,2,1] / 16) to suppress H.264/VP9 codec noise & grain.
        let mut luma = raw.clone();
        if w >= 3 && h >= 3 {
            for y in 1..(h - 1) {
                let r0 = (y - 1) * w;
                let r1 = y * w;
                let r2 = (y + 1) * w;
                for x in 1..(w - 1) {
                    let v = raw[r0 + x - 1]
                        + 2.0 * raw[r0 + x]
                        + raw[r0 + x + 1]
                        + 2.0 * raw[r1 + x - 1]
                        + 4.0 * raw[r1 + x]
                        + 2.0 * raw[r1 + x + 1]
                        + raw[r2 + x - 1]
                        + 2.0 * raw[r2 + x]
                        + raw[r2 + x + 1];
                    luma[r1 + x] = v * (1.0 / 16.0);
                }
            }
        }

        // Scharr gradient (rotationally accurate directional edges, invariant to DC brightness offset).
        let mut gx = vec![0.0f32; n];
        let mut gy = vec![0.0f32; n];
        if w >= 3 && h >= 3 {
            for y in 1..(h - 1) {
                let r0 = (y - 1) * w;
                let r1 = y * w;
                let r2 = (y + 1) * w;
                for x in 1..(w - 1) {
                    let tl = luma[r0 + x - 1];
                    let tc = luma[r0 + x];
                    let tr = luma[r0 + x + 1];
                    let ml = luma[r1 + x - 1];
                    let mr = luma[r1 + x + 1];
                    let bl = luma[r2 + x - 1];
                    let bc = luma[r2 + x];
                    let br = luma[r2 + x + 1];

                    let dx = (3.0 * (tr - tl) + 10.0 * (mr - ml) + 3.0 * (br - bl)) * (1.0 / 32.0);
                    let dy = (3.0 * (bl - tl) + 10.0 * (bc - tc) + 3.0 * (br - tr)) * (1.0 / 32.0);
                    let idx = r1 + x;
                    gx[idx] = dx;
                    gy[idx] = dy;
                }
            }
        }

        let (luma_half, w_half, h_half) = downsample_2x(&luma, w, h);
        let (luma_quarter, w_quarter, h_quarter) = downsample_2x(&luma_half, w_half, h_half);

        Self {
            w,
            h,
            luma,
            clipped,
            gx,
            gy,
            luma_half,
            w_half,
            h_half,
            luma_quarter,
            w_quarter,
            h_quarter,
            hist,
            std_dev,
        }
    }
}

fn downsample_2x(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let dw = (w / 2).max(1);
    let dh = (h / 2).max(1);
    let mut dst = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy0 = (y * 2).min(h - 1);
        let sy1 = (sy0 + 1).min(h - 1);
        for x in 0..dw {
            let sx0 = (x * 2).min(w - 1);
            let sx1 = (sx0 + 1).min(w - 1);
            dst[y * dw + x] = 0.25
                * (src[sy0 * w + sx0]
                    + src[sy0 * w + sx1]
                    + src[sy1 * w + sx0]
                    + src[sy1 * w + sx1]);
        }
    }
    (dst, dw, dh)
}

#[derive(Debug, Clone, Copy)]
struct CameraModel {
    /// Rigid similarity model mapping prev(x,y) -> curr(x', y'):
    /// x' = cx + scale * (x - cx) + dx
    /// y' = cy + scale * (y - cy) + dy
    dx: f32,
    dy: f32,
    scale: f32,
    shift_px: f32,
    zoom_pct: f32,
    inlier_ratio: f32,
}

impl Default for CameraModel {
    fn default() -> Self {
        Self {
            dx: 0.0,
            dy: 0.0,
            scale: 1.0,
            shift_px: 0.0,
            zoom_pct: 0.0,
            inlier_ratio: 1.0,
        }
    }
}

/// Computes Zero-Mean Normalized Cross-Correlation (ZNCC) between a patch in `a` at `(ax, ay)`
/// and a shifted patch in `b` at `(bx, by)` of size `(pw, ph)`.
/// Completely invariant to linear brightness and contrast changes (I' = alpha * I + beta).
fn patch_zncc(
    a: &[f32],
    b: &[f32],
    w: usize,
    h: usize,
    ax: isize,
    ay: isize,
    bx: isize,
    by: isize,
    pw: usize,
    ph: usize,
) -> f32 {
    if ax < 0
        || ay < 0
        || bx < 0
        || by < 0
        || (ax as usize + pw) > w
        || (ay as usize + ph) > h
        || (bx as usize + pw) > w
        || (by as usize + ph) > h
    {
        return -1.0;
    }
    let ax = ax as usize;
    let ay = ay as usize;
    let bx = bx as usize;
    let by = by as usize;

    let mut sum_a = 0.0f32;
    let mut sum_b = 0.0f32;
    let mut sum_aa = 0.0f32;
    let mut sum_bb = 0.0f32;
    let mut sum_ab = 0.0f32;
    let n = (pw * ph) as f32;

    for dy in 0..ph {
        let ra = (ay + dy) * w + ax;
        let rb = (by + dy) * w + bx;
        for dx in 0..pw {
            let va = a[ra + dx];
            let vb = b[rb + dx];
            sum_a += va;
            sum_b += vb;
            sum_aa += va * va;
            sum_bb += vb * vb;
            sum_ab += va * vb;
        }
    }

    let inv_n = 1.0 / n;
    let var_a = (sum_aa - sum_a * sum_a * inv_n).max(0.0);
    let var_b = (sum_bb - sum_b * sum_b * inv_n).max(0.0);
    let denom = (var_a * var_b).sqrt();
    if denom < 1e-5 {
        return 0.0;
    }
    let cov = sum_ab - sum_a * sum_b * inv_n;
    (cov / denom).clamp(-1.0, 1.0)
}

fn patch_std(img: &[f32], w: usize, x0: usize, y0: usize, pw: usize, ph: usize) -> f32 {
    let mut sum = 0.0f32;
    let mut sum_sq = 0.0f32;
    let n = (pw * ph) as f32;
    for dy in 0..ph {
        let r = (y0 + dy) * w + x0;
        for dx in 0..pw {
            let v = img[r + dx];
            sum += v;
            sum_sq += v * v;
        }
    }
    let mean = sum / n;
    ((sum_sq / n) - mean * mean).max(0.0).sqrt()
}

/// Parabolic 1D sub-pixel refinement from three scores (left, center, right).
fn subpixel_offset(v_left: f32, v_center: f32, v_right: f32) -> f32 {
    let denom = v_left - 2.0 * v_center + v_right;
    if denom.abs() < 1e-5 {
        return 0.0;
    }
    (0.5 * (v_left - v_right) / denom).clamp(-0.5, 0.5)
}

/// Coarse-to-fine illumination-invariant ZNCC tile matching + RANSAC rigid camera fit (pan + zoom).
fn estimate_camera_motion(prev: &PreparedFrame, curr: &PreparedFrame) -> CameraModel {
    if prev.w < 32 || prev.h < 24 || prev.std_dev < 0.012 || curr.std_dev < 0.012 {
        return CameraModel::default();
    }

    let w = prev.w;
    let h = prev.h;
    let tile_w = (w / (CAM_GRID_COLS + 2)).max(16);
    let tile_h = (h / (CAM_GRID_ROWS + 2)).max(12);
    let margin_x = (w / 10).max(16);
    let margin_y = (h / 10).max(12);

    if w <= margin_x * 2 + tile_w || h <= margin_y * 2 + tile_h {
        return CameraModel::default();
    }

    let usable_w = w - margin_x * 2 - tile_w;
    let usable_h = h - margin_y * 2 - tile_h;

    // Collect (center_x, center_y, dx, dy, confidence) across textured anchor tiles.
    let mut samples: Vec<(f32, f32, f32, f32, f32)> =
        Vec::with_capacity(CAM_GRID_COLS * CAM_GRID_ROWS);

    for gy in 0..CAM_GRID_ROWS {
        let ay = margin_y + (gy * usable_h) / (CAM_GRID_ROWS - 1).max(1);
        for gx in 0..CAM_GRID_COLS {
            let ax = margin_x + (gx * usable_w) / (CAM_GRID_COLS - 1).max(1);

            // Skip low-texture sky/wall patches that produce ambiguous ZNCC peaks.
            if patch_std(&prev.luma, w, ax, ay, tile_w, tile_h) < 0.022 {
                continue;
            }

            // Fast zero-shift check first: if tile aligns almost identically at (0, 0),
            // only refine locally +-2px instead of full quarter-res pyramid search.
            let zero_zncc = patch_zncc(
                &prev.luma,
                &curr.luma,
                w,
                h,
                ax as isize,
                ay as isize,
                ax as isize,
                ay as isize,
                tile_w,
                tile_h,
            );

            let (mut best_dx, mut best_dy): (isize, isize) = (0, 0);

            if zero_zncc < 0.965 {
                // Level 2 (quarter-res): radius +-7 px => covers +-28 px at 320x180 (+-168 px at 1080p!)
                let qx = (ax / 4) as isize;
                let qy = (ay / 4) as isize;
                let qpw = (tile_w / 4).max(4);
                let qph = (tile_h / 4).max(3);
                let mut q_best = -2.0f32;
                let (mut qdx, mut qdy) = (0isize, 0isize);
                for dy in -7..=7 {
                    for dx in -7..=7 {
                        let s = patch_zncc(
                            &prev.luma_quarter,
                            &curr.luma_quarter,
                            prev.w_quarter,
                            prev.h_quarter,
                            qx,
                            qy,
                            qx + dx,
                            qy + dy,
                            qpw,
                            qph,
                        );
                        if s > q_best {
                            q_best = s;
                            qdx = dx;
                            qdy = dy;
                        }
                    }
                }

                // Level 1 (half-res): refine +-2 px around 2*q
                let hx = (ax / 2) as isize;
                let hy = (ay / 2) as isize;
                let hpw = (tile_w / 2).max(6);
                let hph = (tile_h / 2).max(5);
                let mut h_best = -2.0f32;
                let (mut hdx, mut hdy) = (qdx * 2, qdy * 2);
                for dy in (qdy * 2 - 2)..=(qdy * 2 + 2) {
                    for dx in (qdx * 2 - 2)..=(qdx * 2 + 2) {
                        let s = patch_zncc(
                            &prev.luma_half,
                            &curr.luma_half,
                            prev.w_half,
                            prev.h_half,
                            hx,
                            hy,
                            hx + dx,
                            hy + dy,
                            hpw,
                            hph,
                        );
                        if s > h_best {
                            h_best = s;
                            hdx = dx;
                            hdy = dy;
                        }
                    }
                }
                best_dx = hdx * 2;
                best_dy = hdy * 2;
            }

            // Level 0 (full 320x180): refine +-2 px around candidate
            let c_dx = best_dx;
            let c_dy = best_dy;
            let mut f_best = -2.0f32;
            let mut fdx = c_dx;
            let mut fdy = c_dy;
            for dy in (c_dy - 2)..=(c_dy + 2) {
                for dx in (c_dx - 2)..=(c_dx + 2) {
                    let s = patch_zncc(
                        &prev.luma,
                        &curr.luma,
                        w,
                        h,
                        ax as isize,
                        ay as isize,
                        ax as isize + dx,
                        ay as isize + dy,
                        tile_w,
                        tile_h,
                    );
                    if s > f_best {
                        f_best = s;
                        fdx = dx;
                        fdy = dy;
                    }
                }
            }

            if f_best < 0.62 {
                continue;
            }

            // Parabolic sub-pixel refinement (0.1 px precision)
            let s_l = patch_zncc(
                &prev.luma,
                &curr.luma,
                w,
                h,
                ax as isize,
                ay as isize,
                ax as isize + fdx - 1,
                ay as isize + fdy,
                tile_w,
                tile_h,
            );
            let s_r = patch_zncc(
                &prev.luma,
                &curr.luma,
                w,
                h,
                ax as isize,
                ay as isize,
                ax as isize + fdx + 1,
                ay as isize + fdy,
                tile_w,
                tile_h,
            );
            let s_u = patch_zncc(
                &prev.luma,
                &curr.luma,
                w,
                h,
                ax as isize,
                ay as isize,
                ax as isize + fdx,
                ay as isize + fdy - 1,
                tile_w,
                tile_h,
            );
            let s_d = patch_zncc(
                &prev.luma,
                &curr.luma,
                w,
                h,
                ax as isize,
                ay as isize,
                ax as isize + fdx,
                ay as isize + fdy + 1,
                tile_w,
                tile_h,
            );

            let sub_x = fdx as f32 + subpixel_offset(s_l, f_best, s_r);
            let sub_y = fdy as f32 + subpixel_offset(s_u, f_best, s_d);
            let cx = ax as f32 + tile_w as f32 * 0.5;
            let cy = ay as f32 + tile_h as f32 * 0.5;
            samples.push((cx, cy, sub_x, sub_y, f_best));
        }
    }

    if samples.len() < 3 {
        return CameraModel::default();
    }

    let img_cx = w as f32 * 0.5;
    let img_cy = h as f32 * 0.5;

    // Deterministic RANSAC fitting 3-DOF isotropic pan + zoom:
    //   dx_pred(x, y) = (scale - 1.0) * (x - cx) + tx
    //   dy_pred(x, y) = (scale - 1.0) * (y - cy) + ty
    let mut best_inliers: Vec<usize> = Vec::new();
    let mut best_model = (1.0f32, 0.0f32, 0.0f32); // (scale, tx, ty)
    let inlier_thresh_sq = 0.70f32 * 0.70f32;

    // First test pure-translation hypotheses from each sample (handles pure pan/static cleanly).
    for &( _, _, ux, uy, _) in &samples {
        let mut inliers = Vec::new();
        for (idx, &(_, _, sx, sy, _)) in samples.iter().enumerate() {
            let ex = sx - ux;
            let ey = sy - uy;
            if ex * ex + ey * ey <= inlier_thresh_sq {
                inliers.push(idx);
            }
        }
        if inliers.len() > best_inliers.len() {
            best_inliers = inliers;
            best_model = (1.0, ux, uy);
        }
    }

    // Next test 2-point pan+zoom hypotheses across evenly spaced pairs (handles zoom/dolly cleanly).
    let step = (samples.len() / 8).max(1);
    for i in (0..samples.len()).step_by(step) {
        let (x1, y1, u1, v1, _) = samples[i];
        let rx1 = x1 - img_cx;
        let ry1 = y1 - img_cy;
        for j in ((i + 1)..samples.len()).step_by(step) {
            let (x2, y2, u2, v2, _) = samples[j];
            let rx2 = x2 - img_cx;
            let ry2 = y2 - img_cy;
            let drx = rx2 - rx1;
            let dry = ry2 - ry1;
            let denom = drx * drx + dry * dry;
            if denom < 400.0 {
                continue;
            }
            // Least-squares isotropic scale delta (s - 1) from this pair:
            let du = u2 - u1;
            let dv = v2 - v1;
            let ds = ((du * drx + dv * dry) / denom).clamp(-0.18, 0.18);
            let tx = 0.5 * ((u1 - ds * rx1) + (u2 - ds * rx2));
            let ty = 0.5 * ((v1 - ds * ry1) + (v2 - ds * ry2));

            let mut inliers = Vec::new();
            for (idx, &(px, py, sx, sy, _)) in samples.iter().enumerate() {
                let pred_u = ds * (px - img_cx) + tx;
                let pred_v = ds * (py - img_cy) + ty;
                let ex = sx - pred_u;
                let ey = sy - pred_v;
                if ex * ex + ey * ey <= inlier_thresh_sq {
                    inliers.push(idx);
                }
            }
            if inliers.len() > best_inliers.len() {
                best_inliers = inliers;
                best_model = (1.0 + ds, tx, ty);
            }
        }
    }

    // Refit (ds, tx, ty) via exact closed-form least squares over all RANSAC inliers.
    let (scale, tx, ty) = if best_inliers.len() >= 3 {
        let mut s_r2 = 0.0f64;
        let mut s_rx = 0.0f64;
        let mut s_ry = 0.0f64;
        let mut s_u = 0.0f64;
        let mut s_v = 0.0f64;
        let mut s_ru = 0.0f64;
        let m = best_inliers.len() as f64;
        for &idx in &best_inliers {
            let (px, py, ux, uy, _) = samples[idx];
            let rx = f64::from(px - img_cx);
            let ry = f64::from(py - img_cy);
            s_rx += rx;
            s_ry += ry;
            s_r2 += rx * rx + ry * ry;
            s_u += f64::from(ux);
            s_v += f64::from(uy);
            s_ru += rx * f64::from(ux) + ry * f64::from(uy);
        }
        let mean_rx = s_rx / m;
        let mean_ry = s_ry / m;
        let mean_u = s_u / m;
        let mean_v = s_v / m;
        let var_r = s_r2 - m * (mean_rx * mean_rx + mean_ry * mean_ry);
        let ds = if var_r > 100.0 {
            let cov_ru = s_ru - m * (mean_rx * mean_u + mean_ry * mean_v);
            (cov_ru / var_r).clamp(-0.18, 0.18)
        } else {
            0.0
        };
        let tx = mean_u - ds * mean_rx;
        let ty = mean_v - ds * mean_ry;
        // Clamp tiny numerical zoom jitter (< 0.12%) to exact 1.0 so static shots stay crisp.
        let ds_clean = if ds.abs() < 0.0012 { 0.0 } else { ds };
        (1.0 + ds_clean as f32, tx as f32, ty as f32)
    } else {
        best_model
    };

    let zoom_edge_px = ((scale - 1.0).abs() * (w as f32 * 0.35)).max(0.0);
    let trans_px = (tx * tx + ty * ty).sqrt();
    let shift_px = trans_px.max(zoom_edge_px);
    let inlier_ratio = best_inliers.len() as f32 / samples.len() as f32;

    CameraModel {
        dx: tx,
        dy: ty,
        scale,
        shift_px,
        zoom_pct: (scale - 1.0) * 100.0,
        inlier_ratio,
    }
}

#[inline]
fn sample_bilinear(img: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let x0 = x.floor() as isize;
    let y0 = y.floor() as isize;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let x0u = x0.clamp(0, (w - 1) as isize) as usize;
    let y0u = y0.clamp(0, (h - 1) as isize) as usize;
    let x1u = (x0 + 1).clamp(0, (w - 1) as isize) as usize;
    let y1u = (y0 + 1).clamp(0, (h - 1) as isize) as usize;

    let v00 = img[y0u * w + x0u];
    let v10 = img[y0u * w + x1u];
    let v01 = img[y1u * w + x0u];
    let v11 = img[y1u * w + x1u];
    let top = v00 + (v10 - v00) * fx;
    let bot = v01 + (v11 - v01) * fx;
    top + (bot - top) * fy
}

struct ResidualSummary {
    residual_motion: f32,
    peak_block_residual: f32,
    max_block_luma_delta_pct: f32,
    min_block_zncc: f32,
    hot_blocks: Vec<HotBlock>,
}

/// Computes camera-compensated, illumination-normalized structural residual across a 16x9 block grid.
fn compute_compensated_residual(
    prev: &PreparedFrame,
    curr: &PreparedFrame,
    cam: CameraModel,
) -> ResidualSummary {
    let w = prev.w;
    let h = prev.h;
    let cx = w as f32 * 0.5;
    let cy = h as f32 * 0.5;
    let needs_warp = cam.shift_px >= 0.06 || (cam.scale - 1.0).abs() >= 0.0005;

    let bw = (w / DETECT_GRID_COLS).max(4);
    let bh = (h / DETECT_GRID_ROWS).max(4);

    let mut block_scores = [0.0f32; DETECT_GRID_COLS * DETECT_GRID_ROWS];
    let mut block_luma_deltas = [0.0f32; DETECT_GRID_COLS * DETECT_GRID_ROWS];
    let mut max_block_luma_delta_pct = 0.0f32;
    let mut min_block_zncc = 1.0f32;
    let mut all_hot: Vec<HotBlock> = Vec::new();

    for by in 0..DETECT_GRID_ROWS {
        let y0 = by * bh;
        let y1 = if by + 1 == DETECT_GRID_ROWS { h } else { (by + 1) * bh };
        for bx in 0..DETECT_GRID_COLS {
            let x0 = bx * bw;
            let x1 = if bx + 1 == DETECT_GRID_COLS { w } else { (bx + 1) * bw };

            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;
            let mut sum_aa = 0.0f32;
            let mut sum_bb = 0.0f32;
            let mut sum_ab = 0.0f32;

            let mut ga_dot_gb = 0.0f32;
            let mut ga_norm2 = 0.0f32;
            let mut gb_norm2 = 0.0f32;
            let mut count = 0u32;

            // Track unclipped (non-saturated) pixels separately so white flash highlight
            // clipping (>=0.94) or black shadow crushing (<=0.03) cannot fake object motion!
            let mut nc_sum_a = 0.0f32;
            let mut nc_sum_b = 0.0f32;
            let mut nc_sum_aa = 0.0f32;
            let mut nc_sum_bb = 0.0f32;
            let mut nc_sum_ab = 0.0f32;
            let mut nc_ga_dot_gb = 0.0f32;
            let mut nc_ga_norm2 = 0.0f32;
            let mut nc_gb_norm2 = 0.0f32;
            let mut nc_count = 0u32;
            let mut clipped_count = 0u32;

            // Leave 1px border for Scharr validity
            let sy0 = y0.max(1);
            let sy1 = y1.min(h.saturating_sub(1));
            let sx0 = x0.max(1);
            let sx1 = x1.min(w.saturating_sub(1));

            for y in sy0..sy1 {
                let wy = if needs_warp {
                    cy + cam.scale * (y as f32 - cy) + cam.dy
                } else {
                    y as f32
                };
                if wy < 1.5 || wy > (h as f32 - 2.5) {
                    continue;
                }
                let row = y * w;
                for x in sx0..sx1 {
                    let wx = if needs_warp {
                        cx + cam.scale * (x as f32 - cx) + cam.dx
                    } else {
                        x as f32
                    };
                    if wx < 1.5 || wx > (w as f32 - 2.5) {
                        continue;
                    }
                    let idx = row + x;
                    let va = prev.luma[idx];
                    let vb = if needs_warp {
                        sample_bilinear(&curr.luma, w, h, wx, wy)
                    } else {
                        curr.luma[idx]
                    };

                    sum_a += va;
                    sum_b += vb;
                    sum_aa += va * va;
                    sum_bb += vb * vb;
                    sum_ab += va * vb;

                    let gax = prev.gx[idx];
                    let gay = prev.gy[idx];
                    let (gbx, gby) = if needs_warp {
                        (
                            sample_bilinear(&curr.gx, w, h, wx, wy),
                            sample_bilinear(&curr.gy, w, h, wx, wy),
                        )
                    } else {
                        (curr.gx[idx], curr.gy[idx])
                    };
                    ga_dot_gb += gax * gbx + gay * gby;
                    ga_norm2 += gax * gax + gay * gay;
                    gb_norm2 += gbx * gbx + gby * gby;
                    count += 1;

                    let b_clipped = if needs_warp {
                        let bx_u = (wx.round() as isize).clamp(0, (w - 1) as isize) as usize;
                        let by_u = (wy.round() as isize).clamp(0, (h - 1) as isize) as usize;
                        curr.clipped[by_u * w + bx_u]
                    } else {
                        curr.clipped[idx]
                    };
                    let is_clipped = prev.clipped[idx] || b_clipped;
                    if is_clipped {
                        clipped_count += 1;
                    } else {
                        nc_sum_a += va;
                        nc_sum_b += vb;
                        nc_sum_aa += va * va;
                        nc_sum_bb += vb * vb;
                        nc_sum_ab += va * vb;
                        nc_ga_dot_gb += gax * gbx + gay * gby;
                        nc_ga_norm2 += gax * gax + gay * gay;
                        nc_gb_norm2 += gbx * gbx + gby * gby;
                        nc_count += 1;
                    }
                }
            }

            let min_valid = ((x1 - x0) * (y1 - y0)) as u32 / 2;
            if count < min_valid.max(16) {
                // Skip border blocks shifted out of frame by camera motion.
                continue;
            }

            let n = count as f32;
            let mean_a = sum_a / n;
            let mean_b = sum_b / n;
            let luma_delta_pct = (mean_b - mean_a).abs() * 100.0;
            block_luma_deltas[by * DETECT_GRID_COLS + bx] = luma_delta_pct;
            if luma_delta_pct > max_block_luma_delta_pct {
                max_block_luma_delta_pct = luma_delta_pct;
            }

            // When a lighting shift occurs with highlight/shadow clipping, evaluate structure on
            // unclipped interior pixels so flash clipping doesn't masquerade as object motion.
            let use_unclipped = luma_delta_pct >= 3.5 && clipped_count > 0 && nc_count >= (count / 3).max(16);
            let (e_n, e_sa, e_sb, e_saa, e_sbb, e_sab, e_gd, e_ga2, e_gb2) = if use_unclipped {
                (
                    nc_count as f32,
                    nc_sum_a,
                    nc_sum_b,
                    nc_sum_aa,
                    nc_sum_bb,
                    nc_sum_ab,
                    nc_ga_dot_gb,
                    nc_ga_norm2,
                    nc_gb_norm2,
                )
            } else {
                (
                    n, sum_a, sum_b, sum_aa, sum_bb, sum_ab, ga_dot_gb, ga_norm2, gb_norm2,
                )
            };

            let e_mean_a = e_sa / e_n;
            let e_mean_b = e_sb / e_n;
            let var_a = (e_saa / e_n - e_mean_a * e_mean_a).max(0.0);
            let var_b = (e_sbb / e_n - e_mean_b * e_mean_b).max(0.0);
            let std_a = var_a.sqrt();
            let std_b = var_b.sqrt();
            let max_std = std_a.max(std_b);

            // Contrast gate: ignore pure flat noisy areas (std < 0.016), full weight above 0.06.
            let contrast_gate = ((max_std - 0.016) / 0.044).clamp(0.0, 1.0);
            if contrast_gate <= 0.01 {
                continue;
            }

            // Local ZNCC (100% invariant to linear lighting gain & bias inside this block!)
            let denom = std_a * std_b;
            let zncc = if denom > 1e-4 {
                let cov = e_sab / e_n - e_mean_a * e_mean_b;
                (cov / denom).clamp(-1.0, 1.0)
            } else {
                0.0
            };

            if max_std >= 0.035 && zncc < min_block_zncc {
                min_block_zncc = zncc;
            }

            // Normalized directional edge similarity (cosine similarity of gradient vectors).
            // Invariant to linear contrast/brightness scaling, sensitive to moving contours.
            let g_denom = (e_ga2 * e_gb2).sqrt();
            let grad_sim = if g_denom > 1e-5 {
                (e_gd / g_denom).clamp(-1.0, 1.0)
            } else if e_ga2.max(e_gb2) > 1e-3 {
                0.0
            } else {
                1.0
            };

            // Slight interpolation forgiveness when camera warp was active (~bilinear softening)
            // or when a flash caused gradient bleed from adjacent clipped pixels.
            // Keep static floor ultra-low (0.0005) so gentle 60fps 4K motion is NEVER swallowed!
            let warp_floor = if needs_warp { 0.012 } else { 0.0005 };
            let clip_frac = clipped_count as f32 / n;
            let flash_clip_floor = if luma_delta_pct >= 4.0 && clip_frac > 0.02 {
                (clip_frac * 0.14).min(0.05)
            } else {
                0.0
            };
            let struct_dissim = ((1.0 - zncc).max(0.0) - warp_floor - flash_clip_floor).max(0.0);
            let grad_dissim =
                ((1.0 - grad_sim).max(0.0) - warp_floor * 1.3 - flash_clip_floor * 1.6).max(0.0);

            // Combined structural residual scaled to 0..100.
            let score = (0.58 * struct_dissim + 0.42 * grad_dissim) * contrast_gate * 100.0;
            block_scores[by * DETECT_GRID_COLS + bx] = score;

            if score >= 0.25 {
                all_hot.push(HotBlock {
                    col: bx as u8,
                    row: by as u8,
                    residual: score,
                    luma_delta: luma_delta_pct,
                });
            }
        }
    }

    // Aggregate via Peak + Top-3 + 2x2 Spatial Cluster so localized eye/mouth motion is caught
    // while isolated single-block compression artifacts are suppressed.
    let mut sorted = block_scores.to_vec();
    sorted.sort_by(|a, b| b.total_cmp(a));
    let peak_block_residual = sorted.first().copied().unwrap_or(0.0);
    let top3_avg = if sorted.len() >= 3 {
        (sorted[0] + sorted[1] + sorted[2]) / 3.0
    } else {
        peak_block_residual
    };

    let mut max_cluster = 0.0f32;
    for by in 0..(DETECT_GRID_ROWS - 1) {
        for bx in 0..(DETECT_GRID_COLS - 1) {
            let avg = 0.25
                * (block_scores[by * DETECT_GRID_COLS + bx]
                    + block_scores[by * DETECT_GRID_COLS + bx + 1]
                    + block_scores[(by + 1) * DETECT_GRID_COLS + bx]
                    + block_scores[(by + 1) * DETECT_GRID_COLS + bx + 1]);
            if avg > max_cluster {
                max_cluster = avg;
            }
        }
    }

    // Residual score blends top-3 localized blocks and strongest 2x2 coherent region.
    let residual_motion = (top3_avg * 0.65 + max_cluster * 0.35).clamp(0.0, 100.0);

    all_hot.sort_by(|a, b| b.residual.total_cmp(&a.residual));
    all_hot.truncate(8);

    ResidualSummary {
        residual_motion,
        peak_block_residual,
        max_block_luma_delta_pct,
        min_block_zncc,
        hot_blocks: all_hot,
    }
}

fn compute_global_pair_metrics(prev: &PreparedFrame, curr: &PreparedFrame) -> (f32, f32, f32, f32) {
    let n = prev.luma.len().min(curr.luma.len());
    if n == 0 {
        return (0.0, 1.0, 1.0, 0.0);
    }
    let mut mad_sum = 0.0f64;
    let mut sum_a = 0.0f64;
    let mut sum_b = 0.0f64;
    let mut sum_aa = 0.0f64;
    let mut sum_bb = 0.0f64;
    let mut sum_ab = 0.0f64;

    let mut ga_dot_gb = 0.0f64;
    let mut ga_norm2 = 0.0f64;
    let mut gb_norm2 = 0.0f64;

    for i in 0..n {
        let a = f64::from(prev.luma[i]);
        let b = f64::from(curr.luma[i]);
        mad_sum += (a - b).abs();
        sum_a += a;
        sum_b += b;
        sum_aa += a * a;
        sum_bb += b * b;
        sum_ab += a * b;

        let gax = f64::from(prev.gx[i]);
        let gay = f64::from(prev.gy[i]);
        let gbx = f64::from(curr.gx[i]);
        let gby = f64::from(curr.gy[i]);
        ga_dot_gb += gax * gbx + gay * gby;
        ga_norm2 += gax * gax + gay * gay;
        gb_norm2 += gbx * gbx + gby * gby;
    }

    let nf = n as f64;
    let luma_mad_pct = ((mad_sum / nf) * 100.0) as f32;
    let cov = sum_ab - (sum_a * sum_b) / nf;
    let var_a = (sum_aa - (sum_a * sum_a) / nf).max(0.0);
    let var_b = (sum_bb - (sum_b * sum_b) / nf).max(0.0);
    let denom = (var_a * var_b).sqrt();
    let global_zncc = if denom > 1e-6 {
        (cov / denom).clamp(-1.0, 1.0) as f32
    } else if prev.std_dev < 0.012 && curr.std_dev < 0.012 {
        1.0
    } else {
        0.0
    };

    let g_denom = (ga_norm2 * gb_norm2).sqrt();
    let grad_corr = if g_denom > 1e-6 {
        (ga_dot_gb / g_denom).clamp(-1.0, 1.0) as f32
    } else if prev.std_dev < 0.012 && curr.std_dev < 0.012 {
        1.0
    } else {
        0.0
    };

    let mut hist_l1 = 0.0f32;
    for i in 0..32 {
        hist_l1 += (prev.hist[i] - curr.hist[i]).abs();
    }
    let hist_delta_pct = (hist_l1 * 50.0).clamp(0.0, 100.0);
    let cut_score = (luma_mad_pct * 0.55 + hist_delta_pct * 0.45).clamp(0.0, 100.0);

    (luma_mad_pct, global_zncc, grad_corr, cut_score)
}

/// Pure classifier from telemetry + thresholds (also reusable for instant threshold changes).
pub fn classify_frame_metrics(
    luma_mad_pct: f32,
    max_block_luma_delta_pct: f32,
    global_zncc: f32,
    grad_corr: f32,
    min_block_zncc: f32,
    cut_score: f32,
    camera_shift_px: f32,
    residual_motion: f32,
    peak_block_residual: f32,
    anchor_residual: f32,
    is_flat_frame: bool,
    recent_cut_avg: f32,
    t: DeadframeThresholds,
) -> FrameMotionClass {
    // 1. Hard Scene Cut check — explicitly immune to bright VFX flashes & lighting jumps
    // because a flash on the same shot keeps high ZNCC & gradient orientation similarity!
    let structure_preserved = global_zncc >= 0.65 || grad_corr >= 0.52;
    let is_scene_cut = !structure_preserved
        && !is_flat_frame
        && (cut_score >= t.scene_cut_score
            || (cut_score >= 16.0 && cut_score >= recent_cut_avg * 2.5 + 8.0 && global_zncc < 0.42));
    if is_scene_cut {
        return FrameMotionClass::SceneCut;
    }

    // 2. Flat / solid-black frame handling (fade-from-black or black hold)
    if is_flat_frame {
        if luma_mad_pct >= t.light_mad_pct {
            return FrameMotionClass::LightOnly;
        }
        return FrameMotionClass::Deadframe;
    }

    // 3. Adaptive regime bar:
    //    - Static camera + steady light: razor-sharp sub-pixel threshold (`0.24`) so gentle 60fps 4K
    //      motion is NEVER misclassified as a deadframe.
    //    - Sudden flash/spotlight with intact edges (`grad_corr >= 0.92 && min_block_zncc >= 0.80`)
    //      OR rigid camera pan/zoom (`camera_shift_px >= t.camera_shift_px && min_block_zncc >= 0.82`):
    //      apply bilinear-warp / illumination-ramp forgiveness so flashes stay `LightOnly` and
    //      frozen-subject pans stay `CameraOnly`, while real foreground motion (`min_block_zncc < 0.80`
    //      or strong local residual) is still caught as `Active`!
    let light_jumped =
        luma_mad_pct >= t.light_mad_pct || max_block_luma_delta_pct >= t.light_block_delta_pct;
    let flash_structure_intact =
        light_jumped && camera_shift_px < t.camera_shift_px && grad_corr >= 0.92 && min_block_zncc >= 0.80;
    let rigid_camera_pan = camera_shift_px >= t.camera_shift_px && min_block_zncc >= 0.82;

    let eff_motion_thresh = if flash_structure_intact {
        (t.motion_residual * 18.0).max(4.5)
    } else if rigid_camera_pan {
        (t.motion_residual * 15.0).max(3.6)
    } else {
        t.motion_residual
    };
    let eff_peak_thresh = if flash_structure_intact {
        (t.peak_micro_motion * 14.0).max(7.5)
    } else if rigid_camera_pan {
        (t.peak_micro_motion * 12.0).max(6.5)
    } else {
        t.peak_micro_motion
    };
    let eff_anchor_thresh = if flash_structure_intact || rigid_camera_pan {
        (t.anchor_residual * 14.0).max(5.0)
    } else {
        t.anchor_residual
    };

    // 4. True subject/character motion (camera-compensated & illumination-invariant!)
    let has_subject_motion = residual_motion >= eff_motion_thresh
        || peak_block_residual >= eff_peak_thresh
        || anchor_residual >= eff_anchor_thresh;
    if has_subject_motion {
        return FrameMotionClass::Active;
    }

    // 5. Camera moved (pan/tilt/zoom/shake) while subject remained frozen (cel-hold)
    if camera_shift_px >= t.camera_shift_px {
        return FrameMotionClass::CameraOnly;
    }

    // 6. Camera static & subject frozen, but global or localized lighting changed (flash/lamp/fade)
    if light_jumped {
        return FrameMotionClass::LightOnly;
    }

    // 7. True Deadframe (camera static, light steady, subject frozen)
    FrameMotionClass::Deadframe
}

/// Stateful streaming analyzer: feed frames `0, 1, 2, ...` (320x180 RGB8) one by one.
pub struct DeadframeAnalyzer {
    thresholds: DeadframeThresholds,
    prev: Option<PreparedFrame>,
    anchor: Option<PreparedFrame>,
    recent_cuts: VecDeque<f32>,
}

impl DeadframeAnalyzer {
    pub fn new(thresholds: DeadframeThresholds) -> Self {
        Self {
            thresholds,
            prev: None,
            anchor: None,
            recent_cuts: VecDeque::with_capacity(12),
        }
    }

    pub fn analyze_rgb8(
        &mut self,
        frame_index: u32,
        timestamp_sec: f64,
        rgb: &[u8],
        w: usize,
        h: usize,
    ) -> FrameAnalysis {
        let curr = PreparedFrame::from_rgb8(rgb, w, h);
        let is_flat = curr.std_dev < 0.012;

        let Some(prev) = self.prev.as_ref() else {
            // Frame 0 is always the initial Active anchor.
            self.prev = Some(PreparedFrame::from_rgb8(rgb, w, h));
            self.anchor = Some(curr);
            return FrameAnalysis {
                frame_index,
                timestamp_sec,
                classification: FrameMotionClass::Active,
                luma_mad_pct: 0.0,
                max_block_luma_delta_pct: 0.0,
                global_zncc: 1.0,
                grad_corr: 1.0,
                cut_score: 0.0,
                camera_dx: 0.0,
                camera_dy: 0.0,
                camera_shift_px: 0.0,
                camera_zoom_pct: 0.0,
                camera_inlier_ratio: 1.0,
                residual_motion: 0.0,
                peak_block_residual: 0.0,
                anchor_residual: 0.0,
                min_block_zncc: 1.0,
                is_flat_frame: is_flat,
                hot_blocks: Vec::new(),
            };
        };

        let (luma_mad_pct, global_zncc, grad_corr, cut_score) =
            compute_global_pair_metrics(prev, &curr);
        let both_flat = is_flat && prev.std_dev < 0.012;

        // Fast-path skip camera estimation ONLY when frames are virtually bit-identical.
        // Keep threshold tight (mad < 0.015% && zncc > 0.99985) so gentle 60fps 4K pans are still tracked!
        let cam = if both_flat || (luma_mad_pct < 0.015 && global_zncc > 0.99985) {
            CameraModel::default()
        } else {
            estimate_camera_motion(prev, &curr)
        };

        let res = compute_compensated_residual(prev, &curr, cam);

        // Anchor drift guard: if curr looks static relative to prev (no camera move), check against
        // the last Active anchor so ultra-slow continuous movement never gets dropped across many frames.
        let anchor_residual = if let Some(anchor) = self.anchor.as_ref() {
            if cam.shift_px < self.thresholds.camera_shift_px
                && res.residual_motion < self.thresholds.motion_residual
                && !both_flat
            {
                let a_res = compute_compensated_residual(anchor, &curr, CameraModel::default());
                a_res.residual_motion
            } else {
                res.residual_motion
            }
        } else {
            0.0
        };

        let recent_cut_avg = if self.recent_cuts.is_empty() {
            cut_score
        } else {
            self.recent_cuts.iter().sum::<f32>() / self.recent_cuts.len() as f32
        };

        let classification = classify_frame_metrics(
            luma_mad_pct,
            res.max_block_luma_delta_pct,
            global_zncc,
            grad_corr,
            res.min_block_zncc,
            cut_score,
            cam.shift_px,
            res.residual_motion,
            res.peak_block_residual,
            anchor_residual,
            both_flat,
            recent_cut_avg,
            self.thresholds,
        );

        if classification == FrameMotionClass::SceneCut {
            self.recent_cuts.clear();
        } else {
            if self.recent_cuts.len() >= 10 {
                self.recent_cuts.pop_front();
            }
            self.recent_cuts.push_back(cut_score);
        }

        // Update anchor whenever real motion, scene cut, or camera pan occurs.
        if matches!(
            classification,
            FrameMotionClass::Active | FrameMotionClass::SceneCut | FrameMotionClass::CameraOnly
        ) {
            self.anchor = Some(PreparedFrame::from_rgb8(rgb, w, h));
        }
        self.prev = Some(curr);

        FrameAnalysis {
            frame_index,
            timestamp_sec,
            classification,
            luma_mad_pct,
            max_block_luma_delta_pct: res.max_block_luma_delta_pct,
            global_zncc,
            grad_corr,
            cut_score,
            camera_dx: cam.dx,
            camera_dy: cam.dy,
            camera_shift_px: cam.shift_px,
            camera_zoom_pct: cam.zoom_pct,
            camera_inlier_ratio: cam.inlier_ratio,
            residual_motion: res.residual_motion,
            peak_block_residual: res.peak_block_residual,
            anchor_residual,
            min_block_zncc: res.min_block_zncc,
            is_flat_frame: both_flat,
            hot_blocks: res.hot_blocks,
        }
    }
}

/// Bidirectional temporal refinement (`prev <-> curr <-> next`) over a scanned sequence.
///
/// Prevents false-positive deadframes during smooth slow 60fps motion where `curr` moves gently
/// in continuity with `prev` and `next` (instead of dropping to a sudden near-zero dip like a
/// real duplicate deadframe). Also catches noisy deadframes that plunge sharply compared to
/// clearly moving neighbors.
pub fn refine_bidirectional(frames: &mut [FrameAnalysis], t: DeadframeThresholds) {
    let n = frames.len();
    if n < 3 {
        return;
    }

    let snapshot: Vec<(
        FrameMotionClass,
        f32,
        f32,
        f32,
        f32,
        f32,
        f32,
    )> = frames
        .iter()
        .map(|f| {
            (
                f.classification,
                f.residual_motion,
                f.peak_block_residual,
                f.camera_dx,
                f.camera_dy,
                f.camera_shift_px,
                f.luma_mad_pct,
            )
        })
        .collect();

    for i in 1..(n - 1) {
        let (cls, res, pk, dx, dy, cam_shift, mad) = snapshot[i];
        let (_, p_res, _, p_dx, p_dy, p_cam, p_mad) = snapshot[i - 1];
        let (_, n_res, _, n_dx, n_dy, n_cam, n_mad) = snapshot[i + 1];

        // 1. Protect smooth slow continuous motion from being falsely flagged as Deadframe:
        //    If frame `i` is NOT near-zero (has real subtle diff or camera shift) AND moves in
        //    continuity with its neighbors, promote it to Active or CameraOnly.
        if cls == FrameMotionClass::Deadframe {
            // Check coherent sub-threshold slow camera pan across neighbors (e.g. 0.08..0.17px/frame at 60fps)
            let prev_cam_aligned =
                cam_shift >= 0.05 && p_cam >= 0.05 && (dx * p_dx + dy * p_dy) > 0.0015;
            let next_cam_aligned =
                cam_shift >= 0.05 && n_cam >= 0.05 && (dx * n_dx + dy * n_dy) > 0.0015;

            if prev_cam_aligned || next_cam_aligned {
                frames[i].classification = if res >= t.motion_residual * 0.55 || pk >= t.peak_micro_motion * 0.55 {
                    FrameMotionClass::Active
                } else {
                    FrameMotionClass::CameraOnly
                };
                continue;
            }

            // Check continuous subtle subject motion: neither a true zero-dip nor isolated noise.
            // A true deadframe drops sharply relative to moving neighbors (res < 0.18 * neighbor);
            // smooth gentle motion stays proportional to neighbors and has real luma/block diff.
            let neighbor_min_res = p_res.min(n_res);
            let neighbor_max_res = p_res.max(n_res);
            let is_gentle_continuous = res >= (t.motion_residual * 0.45).max(0.08)
                && pk >= (t.peak_micro_motion * 0.45).max(0.20)
                && mad >= 0.08
                && (neighbor_min_res >= 0.08
                    || (neighbor_max_res > 0.0 && res >= neighbor_max_res * 0.25));
            if is_gentle_continuous {
                frames[i].classification = FrameMotionClass::Active;
                continue;
            }
        }

        // 2. Catch noisy true deadframes on heavily compressed clips:
        //    If neighbors are clearly moving strongly, and frame `i` suddenly plunges to <8% of
        //    neighbor motion with near-zero camera shift and near-zero luma diff, flag as Deadframe.
        if cls == FrameMotionClass::Active {
            let neighbor_strong = p_res >= 1.5 && n_res >= 1.5 && p_mad >= 0.4 && n_mad >= 0.4;
            let sharp_dip = res <= t.motion_residual * 1.4
                && res < p_res.min(n_res) * 0.08
                && cam_shift < 0.03
                && mad < 0.06;
            if neighbor_strong && sharp_dip {
                frames[i].classification = FrameMotionClass::Deadframe;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a rich synthetic textured scene (anime-like crisp shapes + lines) at 320x180,
    /// with optional camera shift `(shift_x, shift_y)`, global brightness gain/offset,
    /// localized spotlight, or localized character micro-motion patch.
    fn render_scene(
        shift_x: f32,
        shift_y: f32,
        gain: f32,
        bias: f32,
        spotlight: bool,
        move_character: bool,
        micro_blink: bool,
        seed_alt_scene: bool,
    ) -> Vec<u8> {
        let w = 320usize;
        let h = 180usize;
        let mut rgb = vec![0u8; w * h * 3];

        for y in 0..h {
            for x in 0..w {
                // World coordinates with camera shift
                let wx = x as f32 - shift_x;
                let wy = y as f32 - shift_y;

                let base = if seed_alt_scene {
                    // Completely different scene for hard scene cut test
                    let v = ((wx * 0.14).cos() * (wy * 0.17).sin() * 90.0 + 125.0)
                        + if (wx as i32 / 25 + wy as i32 / 25) % 2 == 0 {
                            35.0
                        } else {
                            -35.0
                        };
                    v
                } else {
                    // Textured background grid + smooth anti-aliased architectural lines + character silhouette
                    let bg_wave = ((wx * 0.06).sin() * 32.0 + (wy * 0.08).cos() * 28.0) + 95.0;
                    let phase1 = ((wx + wy * 2.0).rem_euclid(28.0) - 14.0).abs();
                    let phase2 = ((wx * 2.0 - wy).rem_euclid(37.0) - 18.5).abs();
                    let lines = if phase1 < 2.2 {
                        65.0 * (1.0 - phase1 / 2.2)
                    } else if phase2 < 1.8 {
                        -45.0 * (1.0 - phase2 / 1.8)
                    } else {
                        0.0
                    };
                    // Static character head/body in center (130..190, 50..135)
                    let mut v = bg_wave + lines;
                    if wx >= 130.0 && wx <= 190.0 && wy >= 50.0 && wy <= 135.0 {
                        v = 145.0;
                        // Eyes (142..154, 72..80) and (166..178, 72..80)
                        let in_eye = ((wx >= 142.0 && wx <= 154.0) || (wx >= 166.0 && wx <= 178.0))
                            && (wy >= 72.0 && wy <= 80.0);
                        if in_eye {
                            v = if micro_blink { 145.0 } else { 25.0 };
                        }
                        // Mouth
                        if wx >= 150.0 && wx <= 170.0 && wy >= 98.0 && wy <= 104.0 {
                            v = if micro_blink { 35.0 } else { 115.0 };
                        }
                    }
                    // Moving foreground arm/object when move_character is true
                    let arm_x = if move_character { 108.0 } else { 82.0 };
                    let arm_y = if move_character { 78.0 } else { 96.0 };
                    if (wx - arm_x).abs() < 16.0 && (wy - arm_y).abs() < 22.0 {
                        v = 30.0 + ((wx - arm_x) * 3.0).abs();
                    }
                    v
                };

                // Optional localized spotlight turning on (right half brightening smoothly)
                let spot = if spotlight {
                    let dx = x as f32 - 230.0;
                    let dy = y as f32 - 80.0;
                    let r2 = (dx * dx + dy * dy) / (65.0 * 65.0);
                    75.0 * (-r2).exp()
                } else {
                    0.0
                };

                let val = (base * gain + bias + spot).clamp(0.0, 255.0) as u8;
                let off = (y * w + x) * 3;
                rgb[off] = val;
                rgb[off + 1] = val;
                rgb[off + 2] = val;
            }
        }
        rgb
    }

    #[test]
    fn distinguishes_deadframe_light_camera_character_micro_and_cut() {
        let mut analyzer = DeadframeAnalyzer::new(DeadframeThresholds::default());

        // Frame 0: initial anchor
        let f0 = render_scene(0.0, 0.0, 1.0, 0.0, false, false, false, false);
        let a0 = analyzer.analyze_rgb8(0, 0.0, &f0, 320, 180);
        assert_eq!(a0.classification, FrameMotionClass::Active);

        // Frame 1: Exact duplicate -> Deadframe
        let f1 = render_scene(0.0, 0.0, 1.0, 0.0, false, false, false, false);
        let a1 = analyzer.analyze_rgb8(1, 1.0 / 30.0, &f1, 320, 180);
        assert_eq!(
            a1.classification,
            FrameMotionClass::Deadframe,
            "duplicate must be Deadframe, got {a1:?}"
        );

        // Frame 2: Sudden bright flash + exposure boost on static scene -> LightOnly (NOT Active, NOT SceneCut!)
        let f2 = render_scene(0.0, 0.0, 1.25, 42.0, false, false, false, false);
        let a2 = analyzer.analyze_rgb8(2, 2.0 / 30.0, &f2, 320, 180);
        assert_eq!(
            a2.classification,
            FrameMotionClass::LightOnly,
            "global flash must be LightOnly, got {a2:?}"
        );

        // Frame 3: Localized spotlight turns on while subject is still -> LightOnly
        let f3 = render_scene(0.0, 0.0, 1.0, 0.0, true, false, false, false);
        let a3 = analyzer.analyze_rgb8(3, 3.0 / 30.0, &f3, 320, 180);
        assert_eq!(
            a3.classification,
            FrameMotionClass::LightOnly,
            "localized light must be LightOnly, got {a3:?}"
        );

        // Frame 4: Camera pans (+5px, +2px) while character stays completely frozen -> CameraOnly!
        let f4 = render_scene(5.0, 2.0, 1.0, 0.0, false, false, false, false);
        let a4 = analyzer.analyze_rgb8(4, 4.0 / 30.0, &f4, 320, 180);
        assert_eq!(
            a4.classification,
            FrameMotionClass::CameraOnly,
            "camera pan with frozen subject must be CameraOnly, got {a4:?}"
        );
        assert!(
            (a4.camera_dx - 5.0).abs() < 0.6 && (a4.camera_dy - 2.0).abs() < 0.6,
            "camera pan estimate should be near (5, 2), got ({}, {})",
            a4.camera_dx,
            a4.camera_dy
        );

        // Frame 5: Camera pans further (+9px, +3px) AND character arm moves -> Active!
        let f5 = render_scene(9.0, 3.0, 1.0, 0.0, false, true, false, false);
        let a5 = analyzer.analyze_rgb8(5, 5.0 / 30.0, &f5, 320, 180);
        assert_eq!(
            a5.classification,
            FrameMotionClass::Active,
            "camera pan + character move must be Active, got {a5:?}"
        );

        // Frame 6: Static camera + tiny eye blink / mouth change -> Active (micro-motion caught!)
        let f6 = render_scene(9.0, 3.0, 1.0, 0.0, false, true, true, false);
        let a6 = analyzer.analyze_rgb8(6, 6.0 / 30.0, &f6, 320, 180);
        assert_eq!(
            a6.classification,
            FrameMotionClass::Active,
            "eye/mouth micro-motion must be Active, got {a6:?}"
        );

        // Frame 7: Hard scene cut -> SceneCut
        let f7 = render_scene(0.0, 0.0, 1.0, 0.0, false, false, false, true);
        let a7 = analyzer.analyze_rgb8(7, 7.0 / 30.0, &f7, 320, 180);
        assert_eq!(
            a7.classification,
            FrameMotionClass::SceneCut,
            "shot change must be SceneCut, got {a7:?}"
        );
    }

    #[test]
    fn gentle_60fps_motion_stays_alive_while_true_duplicate_is_deadframe() {
        let mut analyzer = DeadframeAnalyzer::new(DeadframeThresholds::default());
        let mut seq = Vec::new();
        // Simulate 4K60 gentle slow camera/scene pan (~0.16 px/frame at analysis scale = ~1.5px at 4K)
        // followed by 1 true duplicate deadframe (frame 4 identical to frame 3), then motion resumes!
        let shifts = [0.0f32, 0.16, 0.32, 0.48, 0.48, 0.64, 0.80];
        for (i, &sx) in shifts.iter().enumerate() {
            let f = render_scene(sx, 0.0, 1.0, 0.0, false, false, false, false);
            seq.push(analyzer.analyze_rgb8(i as u32, i as f64 / 60.0, &f, 320, 180));
        }
        refine_bidirectional(&mut seq, DeadframeThresholds::default());

        assert_ne!(seq[1].classification, FrameMotionClass::Deadframe, "frame 1 moved: {:?}", seq[1]);
        assert_ne!(seq[2].classification, FrameMotionClass::Deadframe, "frame 2 moved: {:?}", seq[2]);
        assert_ne!(seq[3].classification, FrameMotionClass::Deadframe, "frame 3 moved: {:?}", seq[3]);
        assert_eq!(
            seq[4].classification,
            FrameMotionClass::Deadframe,
            "frame 4 is exact duplicate of frame 3 and must be Deadframe: {:?}",
            seq[4]
        );
        assert_ne!(seq[5].classification, FrameMotionClass::Deadframe, "frame 5 resumed: {:?}", seq[5]);
    }
}
