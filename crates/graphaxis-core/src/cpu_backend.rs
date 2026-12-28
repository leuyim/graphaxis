//! Parallel CPU renderer (Rayon) producing RGB + Depth + Normals + Masks.

use crate::coords::pixel_to_cartesian;
use crate::ir::SceneGraph;
use crate::layout::ResolvedNode;
use crate::lighting::{
    apply_post_process, blend_rgb, node_gradient_color, resolve_background, resolve_lights,
    shade_25d_hdr,
};
use crate::postfx;
use crate::radiance;
use crate::primitives::{
    eval_diffusion_curve, eval_gaussian2d, eval_noise_field, eval_procedural_surface,
    eval_sdf_world, smooth_min, smoothstep, world_to_local,
};
use crate::RenderOutput;
use rayon::prelude::*;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

static POOL_CACHE: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();

pub fn render_cpu(
    scene: &SceneGraph,
    nodes: &[ResolvedNode],
    width: u32,
    height: u32,
    threads: Option<usize>,
) -> Result<RenderOutput, String> {
    let start = Instant::now();
    let w = width as usize;
    let h = height as usize;
    let total = w
        .checked_mul(h)
        .filter(|&t| t > 0)
        .ok_or_else(|| format!("Invalid CPU render dimensions {width}x{height}."))?;
    let aspect = width as f32 / height as f32;
    let bg = resolve_background(scene);
    let lights = resolve_lights(scene);
    let ambient = scene.meta.ambient.clamp(0.0, 1.5);
    let vignette = scene.meta.vignette;
    let grain = scene.meta.grain;
    let bloom = scene.meta.bloom.clamp(0.0, 2.0);
    let seed = scene.meta.seed;
    let use_gi = scene.meta.gi.is_finite() && scene.meta.gi > 0.001;
    let use_cinema = postfx::needs_cinema_postfx(&scene.meta) || use_gi;

    let mask_to_pos: HashMap<u32, usize> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.mask_id, i))
        .collect();

    // Nodes that are consumed strictly as CSG subtract/intersect targets? Keep normal painting unless hidden.
    let render_row = |py: usize| -> (Vec<[f32; 3]>, Vec<[f32; 3]>, Vec<f32>, Vec<f32>, Vec<u8>, Vec<u32>) {
        let mut row_hdr = vec![[0.0f32; 3]; w];
        let mut row_em = vec![[0.0f32; 3]; if use_gi { w } else { 0 }];
        let mut row_occ = vec![0.0f32; if use_gi { w } else { 0 }];
        let mut row_depth = vec![0.0f32; w];
        let mut row_normals = vec![0u8; w * 3];
        let mut row_masks = vec![0u32; w];

        for px in 0..w {
            let wp = pixel_to_cartesian(px as u32, py as u32, width, height);
            let mut rgb = [bg[0], bg[1], bg[2]];
            let mut depth = 0.0f32;
            let mut norm = [0.0f32, 0.0f32, 1.0f32];
            let mut mask = 0u32;
            let mut em_px = [0.0f32; 3];
            let mut occ_px = 0.0f32;

            for node in nodes {
                if !node.visible || node.kind == "text" {
                    continue;
                }
                let base_rgba = node_gradient_color(node, wp);
                let opacity = (base_rgba[3] * node.material.opacity).clamp(0.0, 1.0);
                if opacity <= 0.001 {
                    continue;
                }

                match node.kind.as_str() {
                    "bg_grad" => {
                        let a = opacity;
                        rgb = blend_rgb(rgb, [base_rgba[0], base_rgba[1], base_rgba[2]], a, node.blend_mode);
                        if a > 0.5 {
                            depth = depth.max(node.z.clamp(0.0, 1.0) * 0.05);
                            mask = node.mask_id;
                        }
                    }
                    "diffusion_curve" => {
                        let (inf, side_t) = eval_diffusion_curve(node, wp);
                        let a = (inf * opacity).clamp(0.0, 1.0);
                        if a > 0.002 {
                            let sr = node.fill[0] + (node.fill2[0] - node.fill[0]) * side_t;
                            let sg = node.fill[1] + (node.fill2[1] - node.fill[1]) * side_t;
                            let sb = node.fill[2] + (node.fill2[2] - node.fill[2]) * side_t;
                            rgb = blend_rgb(rgb, [sr, sg, sb], a, node.blend_mode);
                            if a > 0.35 {
                                depth = depth.max(node.z.clamp(0.0, 1.0));
                                mask = node.mask_id;
                                norm = [0.0, 0.0, 1.0];
                            }
                        }
                    }
                    "gaussian2d" => {
                        let g = eval_gaussian2d(node, wp);
                        let a = (g * opacity).clamp(0.0, 1.0);
                        if a > 0.002 {
                            let add = node.material.emissive.max(0.0) * 0.35;
                            let sr = base_rgba[0] * (1.0 + add);
                            let sg = base_rgba[1] * (1.0 + add);
                            let sb = base_rgba[2] * (1.0 + add);
                            rgb = blend_rgb(rgb, [sr, sg, sb], a, node.blend_mode);
                            if a > 0.25 {
                                depth = depth.max(node.z.clamp(0.0, 1.0));
                                mask = node.mask_id;
                                norm = [0.0, 0.0, 1.0];
                            }
                        }
                    }
                    "noise_field" => {
                        let nf = eval_noise_field(node, wp);
                        let a = (nf * opacity).clamp(0.0, 1.0);
                        if a > 0.002 {
                            rgb = blend_rgb(rgb, [base_rgba[0], base_rgba[1], base_rgba[2]], a, node.blend_mode);
                            if a > 0.35 {
                                depth = depth.max(node.z.clamp(0.0, 1.0));
                                mask = node.mask_id;
                            }
                        }
                    }
                    _ => {
                        let Some(mut d) = eval_sdf_world(node, wp) else {
                            continue;
                        };
                        let csg_target = if node.csg_op > 0 && node.csg_target_mask > 0 {
                            mask_to_pos.get(&node.csg_target_mask).map(|&pi| &nodes[pi])
                        } else {
                            None
                        };
                        if let Some(tn) = csg_target {
                            if let Some(td) = eval_sdf_world(tn, wp) {
                                d = match node.csg_op {
                                    1 => smooth_min(d, td, node.csg_k),
                                    2 => d.max(-td),
                                    3 => d.max(td),
                                    4 => d.min(td),
                                    _ => d,
                                };
                            }
                        }

                        // Soft drop shadow / emissive glow outside shape
                        let elev = node.material.elevation.max(0.0);
                        if elev > 0.01 && d > 0.0 {
                            let s_wp = crate::coords::Vec2::new(wp.x - 0.025 * elev, wp.y + 0.032 * elev);
                            if let Some(sd) = eval_sdf_world(node, s_wp) {
                                let sh_w = 0.04 + 0.14 * elev;
                                let sh = (1.0 - smoothstep(0.0, sh_w, sd)) * 0.36 * elev * opacity;
                                rgb[0] *= 1.0 - sh;
                                rgb[1] *= 1.0 - sh;
                                rgb[2] *= 1.0 - sh;
                            }
                        }
                        if node.material.emissive > 0.01 && d > 0.0 {
                            let glow_r = 0.12 + 0.16 * (node.material.emissive + bloom * 0.5);
                            let g = (-d / glow_r.max(0.05)).exp() * node.material.emissive * 0.42 * opacity;
                            if g > 0.002 {
                                rgb[0] = (rgb[0] + base_rgba[0] * g).clamp(0.0, 1.0);
                                rgb[1] = (rgb[1] + base_rgba[1] * g).clamp(0.0, 1.0);
                                rgb[2] = (rgb[2] + base_rgba[2] * g).clamp(0.0, 1.0);
                            }
                        }

                        let soft = node.softness.max(1.5 / height as f32);
                        let cov = 1.0 - smoothstep(-soft * 0.5, soft * 0.5, d);
                        if cov > 0.002 {
                            let mut n_vec = if elev > 0.001 {
                                let eps = 0.006f32;
                                let dx1 = eval_sdf_at(node, csg_target, wp.x + eps, wp.y);
                                let dx0 = eval_sdf_at(node, csg_target, wp.x - eps, wp.y);
                                let dy1 = eval_sdf_at(node, csg_target, wp.x, wp.y + eps);
                                let dy0 = eval_sdf_at(node, csg_target, wp.x, wp.y - eps);
                                let gx = (dx1 - dx0) / (2.0 * eps);
                                let gy = (dy1 - dy0) / (2.0 * eps);
                                let bevel = node.material.bevel.max(0.015);
                                let slope = ((-d / bevel).clamp(0.0, 1.0) - 1.0).abs().powf(0.7) * elev * 2.2;
                                let nx = gx * slope;
                                let ny = gy * slope;
                                let nz = 1.0f32;
                                let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                                [nx / len, ny / len, nz / len]
                            } else {
                                [0.0, 0.0, 1.0]
                            };

                            let mut albedo = [base_rgba[0], base_rgba[1], base_rgba[2]];
                            let mut rough_delta = 0.0f32;
                            if node.tex_id > 0 {
                                let lp = world_to_local(node, wp);
                                let ts = node.material.tex_scale.max(0.5);
                                let (a_mul, r_d, h_c) = eval_procedural_surface(node.tex_id, lp, ts, seed as f32);
                                albedo[0] = (albedo[0] * a_mul).clamp(0.0, 1.5);
                                albedo[1] = (albedo[1] * a_mul).clamp(0.0, 1.5);
                                albedo[2] = (albedo[2] * a_mul).clamp(0.0, 1.5);
                                rough_delta = r_d;
                                let bump = node.material.bump.clamp(0.0, 2.0);
                                if bump > 0.001 {
                                    let beps = 0.012 / ts.max(1.0);
                                    let (_, _, hx) = eval_procedural_surface(
                                        node.tex_id,
                                        crate::coords::Vec2::new(lp.x + beps, lp.y),
                                        ts,
                                        seed as f32,
                                    );
                                    let (_, _, hy) = eval_procedural_surface(
                                        node.tex_id,
                                        crate::coords::Vec2::new(lp.x, lp.y + beps),
                                        ts,
                                        seed as f32,
                                    );
                                    let nx = n_vec[0] - (hx - h_c) * bump * 1.6;
                                    let ny = n_vec[1] - (hy - h_c) * bump * 1.6;
                                    let nz = n_vec[2];
                                    let len = (nx * nx + ny * ny + nz * nz).sqrt().max(1e-5);
                                    n_vec = [nx / len, ny / len, nz / len];
                                }
                            }

                            let shaded = shade_25d_hdr(
                                albedo,
                                n_vec,
                                wp,
                                node,
                                &lights,
                                ambient,
                                rough_delta,
                                use_cinema,
                            );
                            let a = (cov * opacity).clamp(0.0, 1.0);
                            rgb = blend_rgb(rgb, shaded, a, node.blend_mode);

                            if cov > 0.5 && opacity > 0.05 {
                                depth = node.z.clamp(0.0, 1.0);
                                norm = n_vec;
                                mask = node.mask_id;
                                if use_gi {
                                    if node.material.emissive > 0.05 {
                                        let e_s = node.material.emissive * 2.1;
                                        em_px = [albedo[0] * e_s, albedo[1] * e_s, albedo[2] * e_s];
                                        occ_px = 0.0;
                                    } else if opacity > 0.65 {
                                        em_px = [0.0, 0.0, 0.0];
                                        occ_px = 1.0;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            row_hdr[px] = apply_post_process(rgb, wp, aspect, vignette, grain, seed);
            if use_gi {
                row_em[px] = em_px;
                row_occ[px] = occ_px;
            }
            row_depth[px] = depth;
            let ni = px * 3;
            row_normals[ni] = ((norm[0] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            row_normals[ni + 1] = ((norm[1] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            row_normals[ni + 2] = ((norm[2] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            row_masks[px] = mask;
        }
        (row_hdr, row_em, row_occ, row_depth, row_normals, row_masks)
    };

    let rows: Vec<_> = if let Some(nt) = threads.filter(|&t| t > 0) {
        let capped = nt.min(128);
        let pool: Arc<rayon::ThreadPool> = {
            let cache = POOL_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(p) = guard.get(&capped) {
                Arc::clone(p)
            } else {
                let p = Arc::new(
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(capped)
                        .build()
                        .map_err(|e| format!("Failed to build Rayon pool: {e}"))?,
                );
                guard.insert(capped, Arc::clone(&p));
                p
            }
        };
        pool.install(|| (0..h).into_par_iter().map(render_row).collect())
    } else {
        (0..h).into_par_iter().map(render_row).collect()
    };

    let mut hdr_rgb = Vec::with_capacity(total);
    let mut em_map = Vec::with_capacity(if use_gi { total } else { 0 });
    let mut occ_map = Vec::with_capacity(if use_gi { total } else { 0 });
    let mut depth = Vec::with_capacity(total);
    let mut normals = Vec::with_capacity(total * 3);
    let mut masks = Vec::with_capacity(total);
    let mut node_pixel_counts = vec![0u32; scene.nodes.len()];

    for (rh, rem, rocc, rd, rn, rm) in rows {
        hdr_rgb.extend_from_slice(&rh);
        if use_gi {
            em_map.extend_from_slice(&rem);
            occ_map.extend_from_slice(&rocc);
        }
        depth.extend_from_slice(&rd);
        normals.extend_from_slice(&rn);
        for &m in &rm {
            if m > 0 && (m as usize) <= node_pixel_counts.len() {
                node_pixel_counts[(m - 1) as usize] += 1;
            }
        }
        masks.extend_from_slice(&rm);
    }

    if use_gi {
        let max_grid = match scene.meta.quality.trim().to_ascii_lowercase().as_str() {
            "ultra_fast" | "fast" | "draft" => 96,
            "studio_max" | "max" | "cinema" | "studio" => 192,
            _ => 144,
        };
        radiance::apply_radiance_cascades_2d_cfg(&mut hdr_rgb, &em_map, &occ_map, w, h, scene.meta.gi, max_grid);
    }
    if use_cinema {
        postfx::apply_cinema_postfx(&mut hdr_rgb, &depth, w, h, &scene.meta);
    }

    let mut rgba = Vec::with_capacity(total * 4);
    for px in hdr_rgb {
        rgba.push((px[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        rgba.push((px[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        rgba.push((px[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
        rgba.push(255);
    }

    let render_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(RenderOutput {
        width,
        height,
        rgba,
        depth,
        normals,
        masks,
        backend_used: "rust-cpu".to_string(),
        render_ms,
        warnings: Vec::new(),
        node_pixel_counts,
    })
}

#[inline]
fn eval_sdf_at(node: &ResolvedNode, csg_target: Option<&ResolvedNode>, x: f32, y: f32) -> f32 {
    let p = crate::coords::Vec2::new(x, y);
    let mut d = eval_sdf_world(node, p).unwrap_or(1e5);
    if let Some(tn) = csg_target {
        if let Some(td) = eval_sdf_world(tn, p) {
            d = match node.csg_op {
                1 => smooth_min(d, td, node.csg_k),
                2 => d.max(-td),
                3 => d.max(td),
                4 => d.min(td),
                _ => d,
            };
        }
    }
    d
}
