//! Deterministic 3-level Hierarchical 2D Radiance Cascades Global Illumination (GI).
//! Replaces noisy Monte Carlo path tracing with zero-noise real-time colored light bounce
//! and soft occlusion shadows directly on the GPU/CPU raster buffers.

use rayon::prelude::*;

#[inline]
fn sample_bilinear_f32(grid: &[f32], gw: usize, gh: usize, u: f32, v: f32) -> f32 {
    let x = (u * (gw as f32 - 1.0)).clamp(0.0, gw as f32 - 1.001);
    let y = (v * (gh as f32 - 1.0)).clamp(0.0, gh as f32 - 1.001);
    let x0 = x as usize;
    let y0 = y as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let a = grid[y0 * gw + x0];
    let b = grid[y0 * gw + x1];
    let c = grid[y1 * gw + x0];
    let d = grid[y1 * gw + x1];
    (a * (1.0 - fx) + b * fx) * (1.0 - fy) + (c * (1.0 - fx) + d * fx) * fy
}

#[inline]
fn sample_bilinear_rgb(grid: &[[f32; 3]], gw: usize, gh: usize, u: f32, v: f32) -> [f32; 3] {
    let x = (u * (gw as f32 - 1.0)).clamp(0.0, gw as f32 - 1.001);
    let y = (v * (gh as f32 - 1.0)).clamp(0.0, gh as f32 - 1.001);
    let x0 = x as usize;
    let y0 = y as usize;
    let x1 = (x0 + 1).min(gw - 1);
    let y1 = (y0 + 1).min(gh - 1);
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let w00 = (1.0 - fx) * (1.0 - fy);
    let w10 = fx * (1.0 - fy);
    let w01 = (1.0 - fx) * fy;
    let w11 = fx * fy;
    let p00 = grid[y0 * gw + x0];
    let p10 = grid[y0 * gw + x1];
    let p01 = grid[y1 * gw + x0];
    let p11 = grid[y1 * gw + x1];
    [
        p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11,
        p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11,
        p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11,
    ]
}

/// Trace one ray interval `[t_start, t_end]` over normalized UV space returning `(rgb, transmittance)`.
#[inline]
fn trace_interval(
    u: f32,
    v: f32,
    du: f32,
    dv: f32,
    t_start: f32,
    t_end: f32,
    steps: usize,
    em_grid: &[[f32; 3]],
    occ_grid: &[f32],
    gw: usize,
    gh: usize,
) -> ([f32; 3], f32) {
    let mut rad = [0.0f32; 3];
    let mut trans = 1.0f32;
    let dt = (t_end - t_start) / steps.max(1) as f32;
    for s in 0..steps {
        let t = t_start + (s as f32 + 0.5) * dt;
        let su = u + du * t;
        let sv = v + dv * t;
        if su < 0.0 || su > 1.0 || sv < 0.0 || sv > 1.0 {
            break;
        }
        let em = sample_bilinear_rgb(em_grid, gw, gh, su, sv);
        let em_lum = em[0] + em[1] + em[2];
        if em_lum.is_finite() && em_lum > 0.002 {
            let falloff = 1.0 / (1.0 + t * t * 22.0);
            let boost = (dt * 6.5).clamp(0.08, 0.45);
            rad[0] += em[0] * trans * falloff * boost;
            rad[1] += em[1] * trans * falloff * boost;
            rad[2] += em[2] * trans * falloff * boost;
        }
        let occ = sample_bilinear_f32(occ_grid, gw, gh, su, sv);
        if occ > 0.15 {
            trans *= (1.0 - occ * (dt * 18.0).clamp(0.25, 0.92)).max(0.0);
            if trans < 0.03 {
                break;
            }
        }
    }
    (rad, trans)
}

/// Evaluates a cascade level at reduced probe resolution, merging optionally with a coarser upper cascade.
fn eval_cascade(
    pw: usize,
    ph: usize,
    n_dirs: usize,
    t_start: f32,
    t_end: f32,
    steps: usize,
    em_grid: &[[f32; 3]],
    occ_grid: &[f32],
    gw: usize,
    gh: usize,
    upper: Option<(&[[f32; 4]], usize, usize, usize)>,
) -> Vec<[f32; 4]> {
    let mut out = vec![[0.0f32; 4]; pw * ph * n_dirs];
    let inv_dirs = std::f32::consts::TAU / n_dirs as f32;
    let dirs: Vec<(f32, f32)> = (0..n_dirs)
        .map(|d| {
            let ang = (d as f32 + 0.5) * inv_dirs;
            (ang.cos(), ang.sin())
        })
        .collect();

    out.par_chunks_mut(pw * n_dirs)
        .enumerate()
        .for_each(|(py, row)| {
            let v = (py as f32 + 0.5) / ph as f32;
            for px in 0..pw {
                let u = (px as f32 + 0.5) / pw as f32;
                let base = px * n_dirs;
                for (di, &(du, dv)) in dirs.iter().enumerate() {
                    let (mut rad, mut trans) =
                        trace_interval(u, v, du, dv, t_start, t_end, steps, em_grid, occ_grid, gw, gh);
                    if let Some((up_buf, up_w, up_h, up_dirs)) = upper {
                        if trans > 0.02 {
                            // Average the 2 corresponding child angular bins from the upper cascade
                            let ratio = up_dirs / n_dirs;
                            let ux = (u * (up_w as f32 - 1.0)).clamp(0.0, up_w as f32 - 1.001);
                            let uy = (v * (up_h as f32 - 1.0)).clamp(0.0, up_h as f32 - 1.001);
                            let x0 = ux as usize;
                            let y0 = uy as usize;
                            let x1 = (x0 + 1).min(up_w - 1);
                            let y1 = (y0 + 1).min(up_h - 1);
                            let fx = ux - x0 as f32;
                            let fy = uy - y0 as f32;
                            let w00 = (1.0 - fx) * (1.0 - fy);
                            let w10 = fx * (1.0 - fy);
                            let w01 = (1.0 - fx) * fy;
                            let w11 = fx * fy;

                            let mut up_r = [0.0f32; 3];
                            let mut up_t = 0.0f32;
                            for sub in 0..ratio {
                                let ui = (di * ratio + sub) % up_dirs;
                                let p00 = up_buf[(y0 * up_w + x0) * up_dirs + ui];
                                let p10 = up_buf[(y0 * up_w + x1) * up_dirs + ui];
                                let p01 = up_buf[(y1 * up_w + x0) * up_dirs + ui];
                                let p11 = up_buf[(y1 * up_w + x1) * up_dirs + ui];
                                up_r[0] += p00[0] * w00 + p10[0] * w10 + p01[0] * w01 + p11[0] * w11;
                                up_r[1] += p00[1] * w00 + p10[1] * w10 + p01[1] * w01 + p11[1] * w11;
                                up_r[2] += p00[2] * w00 + p10[2] * w10 + p01[2] * w01 + p11[2] * w11;
                                up_t += p00[3] * w00 + p10[3] * w10 + p01[3] * w01 + p11[3] * w11;
                            }
                            let inv_r = 1.0 / ratio as f32;
                            rad[0] += up_r[0] * inv_r * trans;
                            rad[1] += up_r[1] * inv_r * trans;
                            rad[2] += up_r[2] * inv_r * trans;
                            trans *= up_t * inv_r;
                        }
                    }
                    row[base + di] = [rad[0], rad[1], rad[2], trans];
                }
            }
        });
    out
}

/// Applies 3-level Hierarchical 2D Radiance Cascades GI directly into `hdr_rgb`.
pub fn apply_radiance_cascades_2d(
    hdr_rgb: &mut [[f32; 3]],
    emissive_map: &[[f32; 3]],
    opacity_map: &[f32],
    width: usize,
    height: usize,
    gi_strength: f32,
) {
    apply_radiance_cascades_2d_cfg(hdr_rgb, emissive_map, opacity_map, width, height, gi_strength, 192);
}

/// Configurable variant allowing adaptive probe grid resolution (`max_grid` clamped 48..=256).
pub fn apply_radiance_cascades_2d_cfg(
    hdr_rgb: &mut [[f32; 3]],
    emissive_map: &[[f32; 3]],
    opacity_map: &[f32],
    width: usize,
    height: usize,
    gi_strength: f32,
    max_grid: usize,
) {
    let strength = if gi_strength.is_finite() {
        gi_strength.clamp(0.0, 2.0)
    } else {
        0.0
    };
    let total = match width.checked_mul(height) {
        Some(t) if t > 0 => t,
        _ => return,
    };
    if strength <= 0.001 || emissive_map.len() != total || opacity_map.len() != total {
        return;
    }

    // Build compact working emission & occluder grid (clamped max_grid px on long edge)
    let cap = max_grid.clamp(48, 256) as f32;
    let scale = (cap / (width.max(height) as f32)).min(1.0);
    let gw = ((width as f32 * scale).round() as usize).max(24);
    let gh = ((height as f32 * scale).round() as usize).max(24);
    let mut em_grid = vec![[0.0f32; 3]; gw * gh];
    let mut occ_grid = vec![0.0f32; gw * gh];
    for gy in 0..gh {
        let sy = (gy * height) / gh;
        for gx in 0..gw {
            let sx = (gx * width) / gw;
            let idx = sy * width + sx;
            let em = emissive_map[idx];
            em_grid[gy * gw + gx] = [
                if em[0].is_finite() { em[0].max(0.0) } else { 0.0 },
                if em[1].is_finite() { em[1].max(0.0) } else { 0.0 },
                if em[2].is_finite() { em[2].max(0.0) } else { 0.0 },
            ];
            let occ_v = opacity_map[idx];
            occ_grid[gy * gw + gx] = if occ_v.is_finite() { occ_v.clamp(0.0, 1.0) } else { 0.0 };
        }
    }

    // Probe grids: Cascade 2 (far, 32 dirs), Cascade 1 (mid, 16 dirs), Cascade 0 (near, 8 dirs)
    let c2_w = (gw / 4).max(10);
    let c2_h = (gh / 4).max(10);
    let c1_w = (gw / 2).max(16);
    let c1_h = (gh / 2).max(16);
    let c0_w = gw;
    let c0_h = gh;

    let c2 = eval_cascade(c2_w, c2_h, 32, 0.18, 0.95, 16, &em_grid, &occ_grid, gw, gh, None);
    let c1 = eval_cascade(
        c1_w,
        c1_h,
        16,
        0.045,
        0.20,
        10,
        &em_grid,
        &occ_grid,
        gw,
        gh,
        Some((&c2, c2_w, c2_h, 32)),
    );
    let c0 = eval_cascade(
        c0_w,
        c0_h,
        8,
        0.004,
        0.055,
        6,
        &em_grid,
        &occ_grid,
        gw,
        gh,
        Some((&c1, c1_w, c1_h, 16)),
    );

    // Average Cascade 0 near-field directions into smooth irradiance RGB grid
    let mut irr = vec![[0.0f32; 3]; c0_w * c0_h];
    for i in 0..(c0_w * c0_h) {
        let base = i * 8;
        let mut s = [0.0f32; 3];
        for d in 0..8 {
            let p = c0[base + d];
            s[0] += p[0];
            s[1] += p[1];
            s[2] += p[2];
        }
        irr[i] = [s[0] * 0.125, s[1] * 0.125, s[2] * 0.125];
    }

    // Bilinear upsample and composite onto HDR buffer
    hdr_rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let v = (y as f32 + 0.5) / height as f32;
        for x in 0..width {
            let u = (x as f32 + 0.5) / width as f32;
            let g = sample_bilinear_rgb(&irr, c0_w, c0_h, u, v);
            let occ = opacity_map[y * width + x];
            // Keep opaque occluders crisp & dark while surrounding air catches smooth GI bounce
            let recv = (1.0 - occ * 0.90) * 0.30;
            row[x][0] += g[0] * strength * recv;
            row[x][1] += g[1] * strength * recv;
            row[x][2] += g[2] * strength * recv;
        }
    });
}
