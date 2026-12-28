//! Pure-Rust tile-based 2D Gaussian Splatting rasterizer & differentiable Adam optimizer.
//!
//! Zero PyTorch, zero CUDA, zero VRAM — runs in parallel on CPU via Rayon using 16x16
//! spatial tile binning and exact front-to-back reverse-transmittance analytical gradients.

use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::time::Instant;

pub const TILE_SIZE: usize = 16;
pub const MAX_GAUSSIANS: usize = 16_384;
pub const MAX_STEPS: u32 = 400;
pub const MAX_DIM: u32 = 2048;
pub const MAX_FIT_DIM: u32 = 512;
pub const MAX_FIT_GAUSSIANS: usize = 8_192;
pub const MAX_FIT_STEPS: u32 = 300;
pub const MAX_TILE_ENTRIES: usize = 4_000_000;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Gaussian2D {
    /// Normalized center X in [0.0, 1.0] (origin top-left).
    pub x: f32,
    /// Normalized center Y in [0.0, 1.0] (origin top-left).
    pub y: f32,
    /// Normalized standard deviation along local X axis relative to min(width, height).
    pub sx: f32,
    /// Normalized standard deviation along local Y axis relative to min(width, height).
    pub sy: f32,
    /// Rotation angle in radians.
    pub theta: f32,
    /// sRGB red in [0.0, 1.0].
    pub r: f32,
    /// sRGB green in [0.0, 1.0].
    pub g: f32,
    /// sRGB blue in [0.0, 1.0].
    pub b: f32,
    /// Peak opacity in [0.0, 1.0].
    pub alpha: f32,
}

#[derive(Debug, Clone)]
pub struct SplatFitResult {
    pub gaussians: Vec<Gaussian2D>,
    pub rgba: Vec<u8>,
    pub background: [f32; 3],
    pub psnr: f32,
    pub fit_ms: f64,
    pub steps_run: u32,
}

#[derive(Clone, Copy)]
struct PrecompGaussian {
    gx: f32,
    gy: f32,
    inv_sx: f32,
    inv_sy: f32,
    c: f32,
    s: f32,
    r: f32,
    g: f32,
    b: f32,
    alpha: f32,
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        let e = (-x).exp();
        1.0 / (1.0 + e)
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

#[inline]
fn logit(p: f32) -> f32 {
    let pc = p.clamp(0.004, 0.996);
    (pc / (1.0 - pc)).ln()
}

#[inline]
fn xorshift64(state: &mut u64) -> u64 {
    let mut x = *state;
    if x == 0 {
        x = 0x9E37_79B9_7F4A_7C15;
    }
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    x
}

#[inline]
fn rand01(state: &mut u64) -> f32 {
    (xorshift64(state) >> 40) as f32 * (1.0 / 16_777_216.0)
}

fn validate_dims(width: u32, height: u32) -> Result<(usize, usize), String> {
    if width == 0 || height == 0 || width > MAX_DIM || height > MAX_DIM {
        return Err(format!(
            "Invalid 2DGS dimensions {width}x{height}. Must be within [1, {MAX_DIM}]."
        ));
    }
    Ok((width as usize, height as usize))
}

fn precompute_and_bin(
    gaussians: &[Gaussian2D],
    width: usize,
    height: usize,
    tiles_x: usize,
    tiles_y: usize,
    min_alpha: f32,
) -> Result<(Vec<PrecompGaussian>, Vec<Vec<u32>>), String> {
    let wf = width as f32;
    let hf = height as f32;
    let base = wf.min(hf);
    let mut pre = Vec::with_capacity(gaussians.len());
    let mut tiles: Vec<Vec<u32>> = vec![Vec::new(); tiles_x * tiles_y];
    let mut total_entries: usize = 0;

    for (idx, g) in gaussians.iter().enumerate() {
        let alpha = if g.alpha.is_finite() { g.alpha.clamp(0.0, 1.0) } else { 0.0 };
        if alpha < min_alpha {
            pre.push(PrecompGaussian {
                gx: 0.0,
                gy: 0.0,
                inv_sx: 1.0,
                inv_sy: 1.0,
                c: 1.0,
                s: 0.0,
                r: 0.0,
                g: 0.0,
                b: 0.0,
                alpha: 0.0,
            });
            continue;
        }
        let x = if g.x.is_finite() { g.x } else { 0.5 };
        let y = if g.y.is_finite() { g.y } else { 0.5 };
        let sx = if g.sx.is_finite() { g.sx.clamp(0.0015, 0.5) } else { 0.02 };
        let sy = if g.sy.is_finite() { g.sy.clamp(0.0015, 0.5) } else { 0.02 };
        let theta = if g.theta.is_finite() { g.theta } else { 0.0 };

        let gx = x * wf;
        let gy = y * hf;
        let sx_px = (sx * base).max(0.6);
        let sy_px = (sy * base).max(0.6);
        let (s, c) = theta.sin_cos();

        let rx = 3.0 * ((c * sx_px).powi(2) + (s * sy_px).powi(2)).sqrt();
        let ry = 3.0 * ((s * sx_px).powi(2) + (c * sy_px).powi(2)).sqrt();

        let x0 = (gx - rx).floor();
        let x1 = (gx + rx).ceil();
        let y0 = (gy - ry).floor();
        let y1 = (gy + ry).ceil();

        if x1 < 0.0 || y1 < 0.0 || x0 >= wf || y0 >= hf {
            pre.push(PrecompGaussian {
                gx,
                gy,
                inv_sx: 1.0 / sx_px,
                inv_sy: 1.0 / sy_px,
                c,
                s,
                r: g.r.clamp(0.0, 1.0),
                g: g.g.clamp(0.0, 1.0),
                b: g.b.clamp(0.0, 1.0),
                alpha,
            });
            continue;
        }

        let min_tx = (x0.max(0.0) as usize / TILE_SIZE).min(tiles_x - 1);
        let max_tx = (x1.clamp(0.0, wf - 1.0) as usize / TILE_SIZE).min(tiles_x - 1);
        let min_ty = (y0.max(0.0) as usize / TILE_SIZE).min(tiles_y - 1);
        let max_ty = (y1.clamp(0.0, hf - 1.0) as usize / TILE_SIZE).min(tiles_y - 1);

        let span_entries = (max_tx - min_tx + 1).saturating_mul(max_ty - min_ty + 1);
        total_entries = total_entries.saturating_add(span_entries);
        if total_entries > MAX_TILE_ENTRIES {
            return Err(format!(
                "2DGS tile bin budget exceeded ({total_entries} > {MAX_TILE_ENTRIES}); reduce Gaussian count or scale."
            ));
        }

        let id = idx as u32;
        for ty in min_ty..=max_ty {
            let row = ty * tiles_x;
            for tx in min_tx..=max_tx {
                tiles[row + tx].push(id);
            }
        }

        pre.push(PrecompGaussian {
            gx,
            gy,
            inv_sx: 1.0 / sx_px,
            inv_sy: 1.0 / sy_px,
            c,
            s,
            r: if g.r.is_finite() { g.r.clamp(0.0, 1.0) } else { 0.0 },
            g: if g.g.is_finite() { g.g.clamp(0.0, 1.0) } else { 0.0 },
            b: if g.b.is_finite() { g.b.clamp(0.0, 1.0) } else { 0.0 },
            alpha,
        });
    }

    Ok((pre, tiles))
}

/// Rasterize a list of anisotropic 2D Gaussians using 16x16 tile binning and Rayon.
pub fn render_2dgs(
    gaussians: &[Gaussian2D],
    width: u32,
    height: u32,
    bg_rgb: [f32; 3],
    transparent_bg: bool,
) -> Result<(Vec<u8>, f64), String> {
    let (w, h) = validate_dims(width, height)?;
    if gaussians.len() > MAX_GAUSSIANS {
        return Err(format!(
            "Too many 2D Gaussians ({} > {MAX_GAUSSIANS}).",
            gaussians.len()
        ));
    }
    let t0 = Instant::now();
    let tiles_x = (w + TILE_SIZE - 1) / TILE_SIZE;
    let tiles_y = (h + TILE_SIZE - 1) / TILE_SIZE;
    let (pre, tiles) = precompute_and_bin(gaussians, w, h, tiles_x, tiles_y, 0.004)?;
    let bg = [
        if bg_rgb[0].is_finite() { bg_rgb[0].clamp(0.0, 1.0) } else { 0.0 },
        if bg_rgb[1].is_finite() { bg_rgb[1].clamp(0.0, 1.0) } else { 0.0 },
        if bg_rgb[2].is_finite() { bg_rgb[2].clamp(0.0, 1.0) } else { 0.0 },
    ];

    let tile_outputs: Vec<Vec<u8>> = (0..(tiles_x * tiles_y))
        .into_par_iter()
        .map(|tile_idx| {
            let tx = tile_idx % tiles_x;
            let ty = tile_idx / tiles_x;
            let x0 = tx * TILE_SIZE;
            let y0 = ty * TILE_SIZE;
            let x1 = (x0 + TILE_SIZE).min(w);
            let y1 = (y0 + TILE_SIZE).min(h);
            let tw = x1 - x0;
            let th = y1 - y0;
            let list = &tiles[tile_idx];
            let mut out = vec![0u8; tw * th * 4];

            for ly in 0..th {
                let py = (y0 + ly) as f32 + 0.5;
                for lx in 0..tw {
                    let px = (x0 + lx) as f32 + 0.5;
                    let mut cr = 0.0f32;
                    let mut cg = 0.0f32;
                    let mut cb = 0.0f32;
                    let mut t = 1.0f32;

                    for &gid in list {
                        let pg = &pre[gid as usize];
                        let dx = px - pg.gx;
                        let dy = py - pg.gy;
                        let u = pg.c * dx + pg.s * dy;
                        let v = -pg.s * dx + pg.c * dy;
                        let un = u * pg.inv_sx;
                        let vn = v * pg.inv_sy;
                        let q = 0.5 * (un * un + vn * vn);
                        if q > 4.5 {
                            continue;
                        }
                        let a = (pg.alpha * (-q).exp()).min(0.99);
                        if a < 0.002 {
                            continue;
                        }
                        let weight = t * a;
                        cr += weight * pg.r;
                        cg += weight * pg.g;
                        cb += weight * pg.b;
                        t *= 1.0 - a;
                        if t < 0.002 {
                            break;
                        }
                    }

                    let off = (ly * tw + lx) * 4;
                    if transparent_bg {
                        let cov = (1.0 - t).clamp(0.0, 1.0);
                        if cov > 1e-4 {
                            let inv = 1.0 / cov;
                            out[off] = (cr * inv * 255.0).round().clamp(0.0, 255.0) as u8;
                            out[off + 1] = (cg * inv * 255.0).round().clamp(0.0, 255.0) as u8;
                            out[off + 2] = (cb * inv * 255.0).round().clamp(0.0, 255.0) as u8;
                            out[off + 3] = (cov * 255.0).round().clamp(0.0, 255.0) as u8;
                        }
                    } else {
                        out[off] = ((cr + t * bg[0]) * 255.0).round().clamp(0.0, 255.0) as u8;
                        out[off + 1] = ((cg + t * bg[1]) * 255.0).round().clamp(0.0, 255.0) as u8;
                        out[off + 2] = ((cb + t * bg[2]) * 255.0).round().clamp(0.0, 255.0) as u8;
                        out[off + 3] = 255;
                    }
                }
            }
            out
        })
        .collect();

    let mut rgba = vec![0u8; w * h * 4];
    for (tile_idx, tile_buf) in tile_outputs.iter().enumerate() {
        let tx = tile_idx % tiles_x;
        let ty = tile_idx / tiles_x;
        let x0 = tx * TILE_SIZE;
        let y0 = ty * TILE_SIZE;
        let tw = (x0 + TILE_SIZE).min(w) - x0;
        let th = (y0 + TILE_SIZE).min(h) - y0;
        let row_bytes = tw * 4;
        for ly in 0..th {
            let dst = ((y0 + ly) * w + x0) * 4;
            let src = ly * row_bytes;
            rgba[dst..dst + row_bytes].copy_from_slice(&tile_buf[src..src + row_bytes]);
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    Ok((rgba, elapsed_ms))
}

fn estimate_border_bg(target: &[[f32; 3]], w: usize, h: usize) -> [f32; 3] {
    let mut sum = [0.0f32; 3];
    let mut count = 0u32;
    for x in 0..w {
        for y in [0usize, h - 1] {
            let p = target[y * w + x];
            sum[0] += p[0];
            sum[1] += p[1];
            sum[2] += p[2];
            count += 1;
        }
    }
    if h > 2 {
        for y in 1..(h - 1) {
            for x in [0usize, w - 1] {
                let p = target[y * w + x];
                sum[0] += p[0];
                sum[1] += p[1];
                sum[2] += p[2];
                count += 1;
            }
        }
    }
    if count == 0 {
        return [0.0, 0.0, 0.0];
    }
    let inv = 1.0 / count as f32;
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

fn compute_sobel_weights(target: &[[f32; 3]], w: usize, h: usize) -> Vec<f32> {
    let luma = |x: usize, y: usize| -> f32 {
        let p = target[y * w + x];
        0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2]
    };
    let mut weights = vec![0.08f32; w * h];
    if w < 3 || h < 3 {
        return weights;
    }
    for y in 1..(h - 1) {
        for x in 1..(w - 1) {
            let tl = luma(x - 1, y - 1);
            let tc = luma(x, y - 1);
            let tr = luma(x + 1, y - 1);
            let ml = luma(x - 1, y);
            let mr = luma(x + 1, y);
            let bl = luma(x - 1, y + 1);
            let bc = luma(x, y + 1);
            let br = luma(x + 1, y + 1);
            let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
            let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
            weights[y * w + x] = (gx * gx + gy * gy).sqrt() + 0.08;
        }
    }
    weights
}

fn params_to_gaussians(params: &[[f32; 9]]) -> Vec<Gaussian2D> {
    params
        .iter()
        .map(|p| Gaussian2D {
            x: p[0].clamp(0.0, 1.0),
            y: p[1].clamp(0.0, 1.0),
            sx: p[2].exp().clamp(0.002, 0.45),
            sy: p[3].exp().clamp(0.002, 0.45),
            theta: p[4],
            r: p[5].clamp(0.0, 1.0),
            g: p[6].clamp(0.0, 1.0),
            b: p[7].clamp(0.0, 1.0),
            alpha: sigmoid(p[8]).clamp(0.005, 0.99),
        })
        .collect()
}

fn sample_target(target: &[[f32; 3]], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let ix = ((x * w as f32).floor() as isize).clamp(0, w as isize - 1) as usize;
    let iy = ((y * h as f32).floor() as isize).clamp(0, h as isize - 1) as usize;
    target[iy * w + ix]
}

fn compute_psnr(target: &[[f32; 3]], rgba: &[u8]) -> f32 {
    let n = target.len();
    if n == 0 {
        return 0.0;
    }
    let mut mse = 0.0f64;
    for (i, t) in target.iter().enumerate() {
        let off = i * 4;
        let dr = rgba[off] as f64 / 255.0 - t[0] as f64;
        let dg = rgba[off + 1] as f64 / 255.0 - t[1] as f64;
        let db = rgba[off + 2] as f64 / 255.0 - t[2] as f64;
        mse += (dr * dr + dg * dg + db * db) / 3.0;
    }
    mse /= n as f64;
    if mse <= 1e-10 {
        return 99.0;
    }
    (10.0 * (1.0 / mse).log10()) as f32
}

/// Fit an image (RGBA u8) into a compact set of anisotropic 2D Gaussians using
/// Sobel edge-guided initialization + parallel exact-gradient Adam optimization.
pub fn fit_2dgs(
    target_rgba: &[u8],
    width: u32,
    height: u32,
    n_gaussians: usize,
    steps: u32,
    seed: u64,
) -> Result<SplatFitResult, String> {
    let (w, h) = validate_dims(width, height)?;
    if width > MAX_FIT_DIM || height > MAX_FIT_DIM {
        return Err(format!(
            "2DGS fit dimensions {width}x{height} exceed safe limit {MAX_FIT_DIM}x{MAX_FIT_DIM}."
        ));
    }
    let expected_len = w * h * 4;
    if target_rgba.len() != expected_len {
        return Err(format!(
            "Target RGBA buffer length mismatch: got {}, expected {expected_len}.",
            target_rgba.len()
        ));
    }
    let n = n_gaussians.clamp(16, MAX_FIT_GAUSSIANS);
    let n_steps = steps.clamp(1, MAX_FIT_STEPS);

    let t0 = Instant::now();
    let wf = w as f32;
    let hf = h as f32;
    let base = wf.min(hf);
    let inv_wh = 1.0 / (w * h) as f32;

    // Estimate opaque border background first so alpha<255 pixels composite cleanly
    let mut bg_sum = [0.0f32; 3];
    let mut bg_wt = 0.0f32;
    for y in 0..h {
        for x in 0..w {
            if y == 0 || y == h - 1 || x == 0 || x == w - 1 {
                let off = (y * w + x) * 4;
                let a = target_rgba[off + 3] as f32 / 255.0;
                if a > 0.01 {
                    bg_sum[0] += (target_rgba[off] as f32 / 255.0) * a;
                    bg_sum[1] += (target_rgba[off + 1] as f32 / 255.0) * a;
                    bg_sum[2] += (target_rgba[off + 2] as f32 / 255.0) * a;
                    bg_wt += a;
                }
            }
        }
    }
    let bg_init = if bg_wt > 0.01 {
        [bg_sum[0] / bg_wt, bg_sum[1] / bg_wt, bg_sum[2] / bg_wt]
    } else {
        [0.0, 0.0, 0.0]
    };
    let mut target = Vec::with_capacity(w * h);
    for i in 0..(w * h) {
        let off = i * 4;
        let a = target_rgba[off + 3] as f32 / 255.0;
        let r = target_rgba[off] as f32 / 255.0;
        let g = target_rgba[off + 1] as f32 / 255.0;
        let b = target_rgba[off + 2] as f32 / 255.0;
        target.push([
            r * a + bg_init[0] * (1.0 - a),
            g * a + bg_init[1] * (1.0 - a),
            b * a + bg_init[2] * (1.0 - a),
        ]);
    }
    let bg = estimate_border_bg(&target, w, h);
    let weights = compute_sobel_weights(&target, w, h);

    // Build CDF for edge-weighted importance sampling
    let mut cdf = Vec::with_capacity(weights.len());
    let mut acc = 0.0f64;
    for &wt in &weights {
        acc += wt as f64;
        cdf.push(acc);
    }

    let mut rng = seed.wrapping_add(0xD6E8_FEB8_6659_FD93);
    let n_grid = ((n as f32) * 0.30).round() as usize;
    let n_detail = n.saturating_sub(n_grid);

    // Layout: detail Gaussians in front (lower index), smooth grid Gaussians behind (higher index)
    let mut params = Vec::with_capacity(n);
    let s_detail = (0.48 / (n_detail.max(1) as f32).sqrt()).clamp(0.006, 0.055);
    let log_s_detail = s_detail.ln();
    let logit_detail = logit(0.72);
    for _ in 0..n_detail {
        let u = rand01(&mut rng) as f64 * acc;
        let pix = cdf
            .binary_search_by(|v| v.partial_cmp(&u).unwrap_or(std::cmp::Ordering::Equal))
            .unwrap_or_else(|i| i.min(w * h - 1));
        let px = pix % w;
        let py = pix / w;
        let x = ((px as f32 + rand01(&mut rng)) / wf).clamp(0.005, 0.995);
        let y = ((py as f32 + rand01(&mut rng)) / hf).clamp(0.005, 0.995);
        let col = sample_target(&target, w, h, x, y);
        let jitter = 0.85 + 0.30 * rand01(&mut rng);
        params.push([
            x,
            y,
            (log_s_detail + jitter.ln()).clamp(0.002f32.ln(), 0.45f32.ln()),
            (log_s_detail + (0.85 + 0.30 * rand01(&mut rng)).ln()).clamp(0.002f32.ln(), 0.45f32.ln()),
            (rand01(&mut rng) - 0.5) * std::f32::consts::PI,
            col[0],
            col[1],
            col[2],
            logit_detail,
        ]);
    }

    let grid_cols = ((n_grid as f32) * (wf / hf)).sqrt().round().max(1.0) as usize;
    let grid_rows = (n_grid + grid_cols - 1) / grid_cols;
    let s_grid = (0.80 / (n_grid.max(1) as f32).sqrt()).clamp(0.018, 0.14);
    let log_s_grid = s_grid.ln();
    let logit_grid = logit(0.75);
    for gi in 0..n_grid {
        let gx = gi % grid_cols;
        let gy = gi / grid_cols;
        let x = ((gx as f32 + 0.2 + 0.6 * rand01(&mut rng)) / grid_cols as f32).clamp(0.005, 0.995);
        let y = ((gy as f32 + 0.2 + 0.6 * rand01(&mut rng)) / grid_rows.max(1) as f32).clamp(0.005, 0.995);
        let col = sample_target(&target, w, h, x, y);
        params.push([
            x,
            y,
            log_s_grid,
            log_s_grid,
            0.0,
            col[0],
            col[1],
            col[2],
            logit_grid,
        ]);
    }

    let tiles_x = (w + TILE_SIZE - 1) / TILE_SIZE;
    let tiles_y = (h + TILE_SIZE - 1) / TILE_SIZE;
    let mut m = vec![[0.0f32; 9]; n];
    let mut v = vec![[0.0f32; 9]; n];

    let beta1 = 0.9f32;
    let beta2 = 0.999f32;
    let eps = 1e-8f32;
    let base_lrs = [
        0.010f32, // x
        0.010f32, // y
        0.045f32, // log_sx
        0.045f32, // log_sy
        0.055f32, // theta
        0.075f32, // r
        0.075f32, // g
        0.075f32, // b
        0.075f32, // logit_alpha
    ];
    let min_log_s = 0.002f32.ln();
    let max_log_s = 0.45f32.ln();
    let min_logit_a = logit(0.005);
    let max_logit_a = logit(0.99);
    let respawn_step_1 = if n_steps >= 24 { n_steps / 3 } else { u32::MAX };
    let respawn_step_2 = if n_steps >= 60 { (n_steps * 2) / 3 } else { u32::MAX };

    for step in 0..n_steps {
        let gaussians = params_to_gaussians(&params);
        let (pre, tiles) = precompute_and_bin(&gaussians, w, h, tiles_x, tiles_y, 0.004)?;

        let grads = (0..(tiles_x * tiles_y))
            .into_par_iter()
            .fold(
                || (vec![[0.0f32; 9]; n], Vec::<(u32, f32, f32, f32, f32, f32, f32)>::with_capacity(64)),
                |(mut acc_g, mut trace), tile_idx| {
                    let tx = tile_idx % tiles_x;
                    let ty = tile_idx / tiles_x;
                    let x0 = tx * TILE_SIZE;
                    let y0 = ty * TILE_SIZE;
                    let x1 = (x0 + TILE_SIZE).min(w);
                    let y1 = (y0 + TILE_SIZE).min(h);
                    let list = &tiles[tile_idx];
                    if list.is_empty() {
                        return (acc_g, trace);
                    }

                    for py_i in y0..y1 {
                        let py = py_i as f32 + 0.5;
                        for px_i in x0..x1 {
                            let px = px_i as f32 + 0.5;
                            let tgt = target[py_i * w + px_i];
                            trace.clear();

                            let mut cr = 0.0f32;
                            let mut cg = 0.0f32;
                            let mut cb = 0.0f32;
                            let mut t = 1.0f32;

                            for &gid in list {
                                let pg = &pre[gid as usize];
                                let dx = px - pg.gx;
                                let dy = py - pg.gy;
                                let u = pg.c * dx + pg.s * dy;
                                let v_loc = -pg.s * dx + pg.c * dy;
                                let un = u * pg.inv_sx;
                                let vn = v_loc * pg.inv_sy;
                                let q = 0.5 * (un * un + vn * vn);
                                if q > 4.5 {
                                    continue;
                                }
                                let raw_a = pg.alpha * (-q).exp();
                                let a = raw_a.min(0.99);
                                if a < 0.002 {
                                    continue;
                                }
                                let wt = t * a;
                                cr += wt * pg.r;
                                cg += wt * pg.g;
                                cb += wt * pg.b;
                                trace.push((gid, t, a, un, vn, u, v_loc));
                                t *= 1.0 - a;
                                if t < 0.002 {
                                    break;
                                }
                            }

                            if trace.is_empty() {
                                continue;
                            }

                            let pr = cr + t * bg[0];
                            let pg_c = cg + t * bg[1];
                            let pb = cb + t * bg[2];

                            let d_r = 2.0 * (pr - tgt[0]) * inv_wh;
                            let d_g = 2.0 * (pg_c - tgt[1]) * inv_wh;
                            let d_b = 2.0 * (pb - tgt[2]) * inv_wh;

                            let mut sr = bg[0];
                            let mut sg = bg[1];
                            let mut sb = bg[2];

                            for &(gid, t_i, a, un, vn, u, v_loc) in trace.iter().rev() {
                                let pg = &pre[gid as usize];
                                let g_slot = &mut acc_g[gid as usize];

                                let wt = t_i * a;
                                g_slot[5] += wt * d_r;
                                g_slot[6] += wt * d_g;
                                g_slot[7] += wt * d_b;

                                let d_a = t_i * (d_r * (pg.r - sr) + d_g * (pg.g - sg) + d_b * (pg.b - sb));
                                let d_logit = d_a * a * (1.0 - pg.alpha);
                                g_slot[8] += d_logit;

                                let d_q = -d_a * a;
                                let d_u = d_q * un * pg.inv_sx;
                                let d_v = d_q * vn * pg.inv_sy;

                                g_slot[2] += -d_q * (un * un);
                                g_slot[3] += -d_q * (vn * vn);
                                g_slot[0] += -(pg.c * d_u - pg.s * d_v) * wf;
                                g_slot[1] += -(pg.s * d_u + pg.c * d_v) * hf;
                                g_slot[4] += d_u * v_loc - d_v * u;

                                let oma = 1.0 - a;
                                sr = a * pg.r + oma * sr;
                                sg = a * pg.g + oma * sg;
                                sb = a * pg.b + oma * sb;
                            }
                        }
                    }

                    (acc_g, trace)
                },
            )
            .map(|(acc_g, _)| acc_g)
            .reduce(
                || vec![[0.0f32; 9]; n],
                |mut a, b| {
                    for (ga, gb) in a.iter_mut().zip(b.iter()) {
                        for k in 0..9 {
                            ga[k] += gb[k];
                        }
                    }
                    a
                },
            );

        let progress = step as f32 / n_steps as f32;
        let lr_decay = 0.25 + 0.75 * 0.5 * (1.0 + (std::f32::consts::PI * progress).cos());
        let bc1 = 1.0 - beta1.powi((step + 1) as i32);
        let bc2 = 1.0 - beta2.powi((step + 1) as i32);

        for i in 0..n {
            for k in 0..9 {
                let raw = grads[i][k];
                let gk = if raw.is_finite() { raw.clamp(-10.0, 10.0) } else { 0.0 };
                let mk = beta1 * m[i][k] + (1.0 - beta1) * gk;
                let vk = beta2 * v[i][k] + (1.0 - beta2) * gk * gk;
                m[i][k] = mk;
                v[i][k] = vk;
                let m_hat = mk / bc1;
                let v_hat = vk / bc2;
                let delta = (base_lrs[k] * lr_decay) * m_hat / (v_hat.sqrt() + eps);
                if delta.is_finite() {
                    params[i][k] -= delta;
                }
            }
            params[i][0] = params[i][0].clamp(0.0, 1.0);
            params[i][1] = params[i][1].clamp(0.0, 1.0);
            params[i][2] = params[i][2].clamp(min_log_s, max_log_s);
            params[i][3] = params[i][3].clamp(min_log_s, max_log_s);
            params[i][5] = params[i][5].clamp(0.0, 1.0);
            params[i][6] = params[i][6].clamp(0.0, 1.0);
            params[i][7] = params[i][7].clamp(0.0, 1.0);
            params[i][8] = params[i][8].clamp(min_logit_a, max_logit_a);
        }

        // Mid-training error-guided respawn of dead/faint Gaussians
        if step == respawn_step_1 || step == respawn_step_2 {
            let dead: Vec<usize> = params
                .iter()
                .enumerate()
                .filter_map(|(i, p)| if sigmoid(p[8]) < 0.045 { Some(i) } else { None })
                .collect();
            if !dead.is_empty() {
                let cur_g = params_to_gaussians(&params);
                if let Ok((cur_rgba, _)) = render_2dgs(&cur_g, width, height, bg, false) {
                    let mut errs: Vec<(f32, usize)> = (0..(w * h))
                        .map(|pix| {
                            let off = pix * 4;
                            let t = target[pix];
                            let err = (cur_rgba[off] as f32 / 255.0 - t[0]).abs()
                                + (cur_rgba[off + 1] as f32 / 255.0 - t[1]).abs()
                                + (cur_rgba[off + 2] as f32 / 255.0 - t[2]).abs();
                            (err, pix)
                        })
                        .collect();
                    errs.sort_unstable_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                    let stride = (errs.len() / (dead.len() * 2).max(1)).max(1).min(5);
                    let respawn_s = (3.0 / base).clamp(0.008, 0.04).ln();
                    for (j, &gid) in dead.iter().enumerate() {
                        let pix = errs[(j * stride) % errs.len()].1;
                        let x = ((pix % w) as f32 + 0.5) / wf;
                        let y = ((pix / w) as f32 + 0.5) / hf;
                        let col = target[pix];
                        params[gid] = [x, y, respawn_s, respawn_s, 0.0, col[0], col[1], col[2], logit(0.65)];
                        m[gid] = [0.0; 9];
                        v[gid] = [0.0; 9];
                    }
                }
            }
        }
    }

    let final_gaussians = params_to_gaussians(&params);
    let (rgba, _) = render_2dgs(&final_gaussians, width, height, bg, false)?;
    let psnr = compute_psnr(&target, &rgba);
    let fit_ms = t0.elapsed().as_secs_f64() * 1000.0;

    Ok(SplatFitResult {
        gaussians: final_gaussians,
        rgba,
        background: bg,
        psnr,
        fit_ms,
        steps_run: n_steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_render_2dgs_synthetic() {
        let g = vec![
            Gaussian2D {
                x: 0.5,
                y: 0.5,
                sx: 0.25,
                sy: 0.25,
                theta: 0.0,
                r: 1.0,
                g: 0.2,
                b: 0.1,
                alpha: 0.95,
            },
            Gaussian2D {
                x: 0.2,
                y: 0.2,
                sx: 0.12,
                sy: 0.12,
                theta: 0.5,
                r: 0.1,
                g: 0.4,
                b: 1.0,
                alpha: 0.9,
            },
        ];
        let (rgba, ms) = render_2dgs(&g, 64, 64, [0.0, 0.0, 0.0], false).expect("render ok");
        assert_eq!(rgba.len(), 64 * 64 * 4);
        assert!(ms >= 0.0);
        // Center pixel should be strongly red
        let c_off = (32 * 64 + 32) * 4;
        assert!(rgba[c_off] > 200, "expected red center, got {:?}", &rgba[c_off..c_off + 4]);
    }

    #[test]
    fn test_fit_2dgs_reaches_high_psnr() {
        let w = 64u32;
        let h = 64u32;
        let mut target = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let fx = x as f32 / w as f32;
                let fy = y as f32 / h as f32;
                let dist = ((fx - 0.5).powi(2) + (fy - 0.5).powi(2)).sqrt();
                let (r, g, b) = if dist < 0.28 {
                    (0.95, 0.78, 0.15)
                } else {
                    (0.08 + 0.15 * fx, 0.18 + 0.35 * fy, 0.42 + 0.25 * (1.0 - fx))
                };
                let off = ((y * w + x) * 4) as usize;
                target[off] = (r * 255.0) as u8;
                target[off + 1] = (g * 255.0) as u8;
                target[off + 2] = (b * 255.0) as u8;
                target[off + 3] = 255;
            }
        }
        let fit = fit_2dgs(&target, w, h, 160, 70, 42).expect("fit ok");
        assert_eq!(fit.gaussians.len(), 160);
        assert_eq!(fit.rgba.len(), (w * h * 4) as usize);
        assert!(fit.psnr > 24.0, "expected PSNR > 24 dB, got {}", fit.psnr);
    }

    #[test]
    fn test_render_2dgs_rejects_oversized() {
        let res = render_2dgs(&[], MAX_DIM + 1, 64, [0.0, 0.0, 0.0], false);
        assert!(res.is_err());
    }

    #[test]
    fn test_2dgs_edge_cases_transparent_solid_and_nan() {
        // Empty + non-finite bg
        let (empty, _) = render_2dgs(&[], 16, 16, [f32::NAN, f32::INFINITY, -1.0], false).expect("empty ok");
        assert_eq!(empty.len(), 16 * 16 * 4);
        // NaN Gaussian fields
        let bad = vec![Gaussian2D {
            x: f32::NAN, y: f32::INFINITY, sx: -5.0, sy: 0.0, theta: f32::NAN,
            r: f32::NAN, g: 2.0, b: -1.0, alpha: f32::NAN,
        }];
        let (out_bad, _) = render_2dgs(&bad, 16, 16, [0.2, 0.2, 0.2], false).expect("nan guarded");
        assert_eq!(out_bad.len(), 16 * 16 * 4);
        // Transparent + solid input fit
        let mut solid = vec![0u8; 16 * 16 * 4];
        for px in solid.chunks_exact_mut(4) {
            px[0] = 60; px[1] = 120; px[2] = 180; px[3] = 0; // fully transparent
        }
        let fit = fit_2dgs(&solid, 16, 16, 16, 10, 7).expect("transparent solid fit ok");
        assert!(fit.psnr.is_finite());
        assert_eq!(fit.rgba.len(), 16 * 16 * 4);
    }
}
