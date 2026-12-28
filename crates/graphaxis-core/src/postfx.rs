//! Cinematic HDR post-processing: Depth-aware Bokeh DoF, separable Gaussian HDR Bloom,
//! exposure, and ACES Filmic / Reinhard tonemapping.

use crate::ir::SceneMeta;
use rayon::prelude::*;

#[inline]
pub fn tonemap_aces(x: f32) -> f32 {
    let v = x.max(0.0);
    ((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14)).clamp(0.0, 1.0)
}

#[inline]
pub fn tonemap_reinhard(x: f32) -> f32 {
    let v = x.max(0.0);
    (v / (1.0 + v)).clamp(0.0, 1.0)
}

#[inline]
pub fn needs_cinema_postfx(meta: &SceneMeta) -> bool {
    let tm = meta.tonemap.trim().to_ascii_lowercase();
    meta.dof > 0.001
        || meta.bloom > 0.01
        || (tm != "none" && !tm.is_empty())
        || (meta.exposure - 1.0).abs() > 0.001
}

/// Applies Depth-of-Field Bokeh, separable HDR bloom, exposure, and tonemapping in-place.
pub fn apply_cinema_postfx(
    hdr_rgb: &mut [[f32; 3]],
    depth: &[f32],
    width: usize,
    height: usize,
    meta: &SceneMeta,
) {
    let total = match width.checked_mul(height) {
        Some(t) if t > 0 => t,
        _ => return,
    };
    if hdr_rgb.len() != total || depth.len() != total {
        return;
    }

    // 0. Sanitize any non-finite values so NaN/Inf cannot smear across Bloom/DoF
    hdr_rgb.par_iter_mut().for_each(|px| {
        for c in 0..3 {
            if !px[c].is_finite() {
                px[c] = 0.0;
            }
        }
    });

    // 1. Depth-aware Bokeh DoF (12-tap Vogel disk)
    let dof_amt = if meta.dof.is_finite() { meta.dof.clamp(0.0, 1.0) } else { 0.0 };
    if dof_amt > 0.001 {
        let focus_z = if meta.focus_z.is_finite() { meta.focus_z.clamp(0.0, 1.0) } else { 0.5 };
        let max_radius = (height as f32 * 0.014 * dof_amt).clamp(1.0, 10.0);
        let src = hdr_rgb.to_vec();
        let golden_angle = 2.399_963_2f32;
        hdr_rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for x in 0..width {
                let idx = y * width + x;
                let center_d = depth[idx];
                let coc = ((center_d - focus_z).abs() * dof_amt * 2.2).clamp(0.0, 1.0);
                if coc <= 0.03 {
                    continue;
                }
                let r_px = coc * max_radius;
                let mut acc = src[idx];
                let mut w_sum = 1.0f32;
                for i in 1..=12u32 {
                    let frac = (i as f32 / 12.0).sqrt();
                    let theta = i as f32 * golden_angle;
                    let sx = (x as f32 + theta.cos() * r_px * frac).round() as isize;
                    let sy = (y as f32 + theta.sin() * r_px * frac).round() as isize;
                    if sx >= 0 && sx < width as isize && sy >= 0 && sy < height as isize {
                        let sidx = sy as usize * width + sx as usize;
                        let s_coc = ((depth[sidx] - focus_z).abs() * dof_amt * 2.2).clamp(0.0, 1.0);
                        let wt = if depth[sidx] <= center_d + 0.05 { 1.0 } else { s_coc.max(0.25) };
                        acc[0] += src[sidx][0] * wt;
                        acc[1] += src[sidx][1] * wt;
                        acc[2] += src[sidx][2] * wt;
                        w_sum += wt;
                    }
                }
                row[x] = [acc[0] / w_sum, acc[1] / w_sum, acc[2] / w_sum];
            }
        });
    }

    // 2. Separable Gaussian HDR Bloom
    let bloom_amt = if meta.bloom.is_finite() { meta.bloom.clamp(0.0, 2.0) } else { 0.0 };
    if bloom_amt > 0.01 {
        let thresh = if meta.bloom_threshold.is_finite() {
            meta.bloom_threshold.clamp(0.1, 3.0)
        } else {
            0.72
        };
        let knee = 0.25f32;
        let bright: Vec<[f32; 3]> = hdr_rgb
            .par_iter()
            .map(|px| {
                let lum = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
                let soft = (lum - thresh + knee).clamp(0.0, 2.0 * knee);
                let contrib = (soft * soft) / (4.0 * knee + 1e-5);
                let w = ((lum - thresh).max(contrib) / lum.max(1e-4)).clamp(0.0, 1.5);
                [px[0] * w, px[1] * w, px[2] * w]
            })
            .collect();

        let rad = ((height as f32 / 128.0) * (1.0 + bloom_amt * 0.45)).round().clamp(2.0, 12.0) as usize;
        let sigma = (rad as f32 * 0.45).max(1.0);
        let mut kernel = vec![0.0f32; rad * 2 + 1];
        let mut ksum = 0.0f32;
        for i in 0..=rad * 2 {
            let d = i as f32 - rad as f32;
            let v = (-(d * d) / (2.0 * sigma * sigma)).exp();
            kernel[i] = v;
            ksum += v;
        }
        for v in &mut kernel {
            *v /= ksum;
        }

        // Horizontal pass
        let mut temp = vec![[0.0f32; 3]; total];
        temp.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            let base = y * width;
            for x in 0..width {
                let mut acc = [0.0f32; 3];
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sx = (x as isize + ki as isize - rad as isize).clamp(0, width as isize - 1) as usize;
                    let p = bright[base + sx];
                    acc[0] += p[0] * kw;
                    acc[1] += p[1] * kw;
                    acc[2] += p[2] * kw;
                }
                row[x] = acc;
            }
        });

        // Vertical pass + additive composite
        let strength = bloom_amt * 0.55;
        hdr_rgb.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
            for x in 0..width {
                let mut acc = [0.0f32; 3];
                for (ki, &kw) in kernel.iter().enumerate() {
                    let sy = (y as isize + ki as isize - rad as isize).clamp(0, height as isize - 1) as usize;
                    let p = temp[sy * width + x];
                    acc[0] += p[0] * kw;
                    acc[1] += p[1] * kw;
                    acc[2] += p[2] * kw;
                }
                row[x][0] += acc[0] * strength;
                row[x][1] += acc[1] * strength;
                row[x][2] += acc[2] * strength;
            }
        });
    }

    // 3. Exposure + Tonemapping
    let exposure = if meta.exposure.is_finite() { meta.exposure.clamp(0.05, 8.0) } else { 1.0 };
    let tm = meta.tonemap.trim().to_ascii_lowercase();
    let mode = match tm.as_str() {
        "aces" => 1u8,
        "reinhard" => 2u8,
        _ => 0u8,
    };
    if mode != 0 || (exposure - 1.0).abs() > 0.001 {
        hdr_rgb.par_iter_mut().for_each(|px| {
            for c in 0..3 {
                let v = px[c] * exposure;
                px[c] = match mode {
                    1 => tonemap_aces(v),
                    2 => tonemap_reinhard(v),
                    _ => v.clamp(0.0, 1.0),
                };
            }
        });
    } else {
        hdr_rgb.par_iter_mut().for_each(|px| {
            px[0] = px[0].clamp(0.0, 1.0);
            px[1] = px[1].clamp(0.0, 1.0);
            px[2] = px[2].clamp(0.0, 1.0);
        });
    }
}
