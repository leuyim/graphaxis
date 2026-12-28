//! Relative layout solver, palette/material/light resolution, and world Mat3 compilation.

use crate::color::parse_color;
use crate::coords::{polar_to_cartesian, Mat3, Vec2};
use crate::ir::{MaterialDef, NodeDef, SceneGraph};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone)]
pub struct ResolvedNode {
    /// 1-based mask index (matches declaration order in scene.nodes + 1).
    pub mask_id: u32,
    pub id: String,
    pub kind: String,
    pub z: f32,
    pub world: Mat3,
    pub inv_world: Mat3,
    pub scale_est: f32,
    pub fill: [f32; 4],
    pub fill2: [f32; 4],
    pub has_fill2: bool,
    pub grad_angle_rad: f32,
    pub material: MaterialDef,
    pub softness: f32,
    pub mirror_x: bool,
    pub repeat_x: f32,
    pub repeat_y: f32,
    pub csg_op: u32, // 0=none, 1=smooth_union, 2=subtract, 3=intersect, 4=union
    pub csg_k: f32,
    pub csg_target_mask: u32,
    pub p: [f32; 8],
    pub poly_verts: Vec<[f32; 2]>,
    pub visible: bool,
    pub blend_mode: u8, // 0=normal, 1=multiply, 2=screen, 3=overlay, 4=add, 5=soft_light
    pub tex_id: u8,     // 0=none, 1=leather, 2=metal, 3=marble, 4=carbon, 5=water, 6=wood, 7=fabric
}

pub struct ResolvedScene {
    pub scene: SceneGraph,
    pub nodes: Vec<ResolvedNode>,
    pub warnings: Vec<String>,
}

pub fn resolve_color(spec: Option<&str>, palette: &[String], default: [f32; 4]) -> [f32; 4] {
    let Some(s) = spec else { return default };
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return default;
    }
    if let Ok(idx) = trimmed.parse::<usize>() {
        if let Some(hex) = palette.get(idx) {
            return parse_color(hex).unwrap_or(default);
        }
        return default;
    }
    parse_color(trimmed).unwrap_or(default)
}

#[inline]
fn param_f32(n: &NodeDef, key: &str, default: f32) -> f32 {
    n.params
        .get(key)
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

#[inline]
fn param_u32(n: &NodeDef, key: &str, default: u32) -> u32 {
    let Some(v) = n.params.get(key) else {
        return default;
    };
    if let Some(u) = v.as_u64() {
        return u.min(u32::MAX as u64) as u32;
    }
    if let Some(f) = v.as_f64() {
        if f.is_finite() && f >= 0.0 {
            return (f.round().min(u32::MAX as f64)) as u32;
        }
    }
    default
}

fn estimate_half_extents(n: &NodeDef) -> (f32, f32) {
    match n.kind.as_str() {
        "sdf_circle" => {
            let r = param_f32(n, "r", 0.25);
            (r * n.transform.sx.abs(), r * n.transform.sy.abs())
        }
        "sdf_box" | "sdf_rbox" => {
            let w = param_f32(n, "w", 0.4) * 0.5;
            let h = param_f32(n, "h", 0.25) * 0.5;
            (w * n.transform.sx.abs(), h * n.transform.sy.abs())
        }
        "sdf_ellipse" => (
            param_f32(n, "rx", 0.3) * n.transform.sx.abs(),
            param_f32(n, "ry", 0.2) * n.transform.sy.abs(),
        ),
        "sdf_star" => {
            let r = param_f32(n, "r", 0.25);
            (r * n.transform.sx.abs(), r * n.transform.sy.abs())
        }
        "sdf_ring" | "sdf_arc" => {
            let r = param_f32(n, "r", 0.35).max(1e-4);
            let t = param_f32(n, "thickness", 0.04).max(1e-4);
            let ext = r + t * 0.5;
            (ext * n.transform.sx.abs(), ext * n.transform.sy.abs())
        }
        "gaussian2d" => (
            param_f32(n, "sx", 0.25) * 1.5 * n.transform.sx.abs(),
            param_f32(n, "sy", 0.25) * 1.5 * n.transform.sy.abs(),
        ),
        "text" => {
            let bw = param_f32(n, "box_w", 0.8) * 0.5;
            let bh = param_f32(n, "size", 0.08) * 0.8;
            (bw, bh)
        }
        _ => (0.2 * n.transform.sx.abs(), 0.2 * n.transform.sy.abs()),
    }
}

pub fn resolve_scene(scene: &SceneGraph, width: u32, height: u32) -> Result<ResolvedScene, String> {
    scene.validate(width, height)?;
    let mut warnings = Vec::new();
    let mut working = scene.clone();

    let id_to_idx: HashMap<String, usize> = working
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.clone(), i))
        .collect();

    // Apply polar helpers first
    for n in &mut working.nodes {
        if let (Some(r), Some(theta)) = (n.transform.polar_r, n.transform.polar_theta_deg) {
            let p = polar_to_cartesian(r, theta);
            n.transform.tx += p.x;
            n.transform.ty += p.y;
            n.transform.polar_r = None;
            n.transform.polar_theta_deg = None;
        }
    }

    // Solve relative layout constraints in simple topological passes
    for _pass in 0..4 {
        let mut changed = false;
        let snapshot = working.nodes.clone();
        for i in 0..working.nodes.len() {
            let Some(layout) = snapshot[i].layout.clone() else { continue };
            if layout.relation.is_empty() || layout.target.is_empty() {
                continue;
            }
            let Some(&ti) = id_to_idx.get(&layout.target) else {
                if _pass == 0 {
                    warnings.push(format!(
                        "Node '{}' layout references missing target '{}'.",
                        snapshot[i].id, layout.target
                    ));
                }
                continue;
            };
            if ti == i {
                continue;
            }
            let tgt = &snapshot[ti];
            let (tw, th) = estimate_half_extents(tgt);
            let (sw, sh) = estimate_half_extents(&snapshot[i]);
            let gap = if layout.gap.is_finite() { layout.gap } else { 0.04 };
            let (mut nx, mut ny) = (snapshot[i].transform.tx, snapshot[i].transform.ty);
            match layout.relation.as_str() {
                "below" => {
                    nx = tgt.transform.tx;
                    ny = tgt.transform.ty - th - gap - sh;
                }
                "above" => {
                    nx = tgt.transform.tx;
                    ny = tgt.transform.ty + th + gap + sh;
                }
                "left_of" => {
                    nx = tgt.transform.tx - tw - gap - sw;
                    ny = tgt.transform.ty;
                }
                "right_of" => {
                    nx = tgt.transform.tx + tw + gap + sw;
                    ny = tgt.transform.ty;
                }
                "center_in" => {
                    nx = tgt.transform.tx;
                    ny = tgt.transform.ty;
                }
                other => {
                    if _pass == 0 {
                        warnings.push(format!("Unknown layout relation '{other}' on '{}'.", snapshot[i].id));
                    }
                }
            }
            if (working.nodes[i].transform.tx - nx).abs() > 1e-5
                || (working.nodes[i].transform.ty - ny).abs() > 1e-5
            {
                working.nodes[i].transform.tx = nx;
                working.nodes[i].transform.ty = ny;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Resolve hierarchical world matrices
    let mut world_cache: Vec<Option<Mat3>> = vec![None; working.nodes.len()];
    fn compute_world(
        idx: usize,
        nodes: &[NodeDef],
        id_to_idx: &HashMap<String, usize>,
        cache: &mut [Option<Mat3>],
        visiting: &mut HashSet<usize>,
    ) -> Result<Mat3, String> {
        if let Some(m) = cache[idx] {
            return Ok(m);
        }
        if !visiting.insert(idx) {
            return Err(format!("Cycle detected in parent hierarchy at '{}'.", nodes[idx].id));
        }
        let n = &nodes[idx];
        let local = Mat3::from_trs(
            n.transform.tx,
            n.transform.ty,
            n.transform.rot_deg,
            n.transform.sx,
            n.transform.sy,
        );
        let world = if let Some(ref pid) = n.parent {
            let pidx = id_to_idx[pid];
            let pw = compute_world(pidx, nodes, id_to_idx, cache, visiting)?;
            pw.mul(local)
        } else {
            local
        };
        visiting.remove(&idx);
        cache[idx] = Some(world);
        Ok(world)
    }

    for i in 0..working.nodes.len() {
        let mut visiting = HashSet::new();
        compute_world(i, &working.nodes, &id_to_idx, &mut world_cache, &mut visiting)?;
    }

    const KNOWN_KINDS: &[&str] = &[
        "bg_grad", "sdf_circle", "sdf_box", "sdf_rbox", "sdf_capsule",
        "sdf_ellipse", "sdf_star", "sdf_polygon", "bezier", "gaussian2d",
        "fbm_ridge", "noise_field", "text", "sdf_ring", "sdf_arc", "diffusion_curve",
        "sdf3d_sphere", "sdf3d_box", "sdf3d_rbox", "sdf3d_torus",
        "sdf3d_cylinder", "sdf3d_capsule", "sdf3d_cone", "sdf3d_plane",
    ];

    let mut nodes_out = Vec::with_capacity(working.nodes.len());
    for (idx, n) in working.nodes.iter().enumerate() {
        let mut node_visible = n.visible > 0.0;
        if !KNOWN_KINDS.contains(&n.kind.as_str()) {
            warnings.push(format!(
                "Node '{}' has unknown primitive type '{}'; skipped. Valid primitives: bg_grad, sdf_circle, sdf_box, sdf_rbox, sdf_capsule, sdf_ellipse, sdf_star, sdf_polygon, bezier, gaussian2d, fbm_ridge, noise_field, text, sdf_ring, sdf_arc, diffusion_curve, sdf3d_sphere, sdf3d_box, sdf3d_rbox, sdf3d_torus, sdf3d_cylinder, sdf3d_capsule, sdf3d_cone, sdf3d_plane.",
                n.id, n.kind
            ));
            node_visible = false;
        }
        let world = world_cache[idx].unwrap_or(Mat3::IDENTITY);
        let inv_world = match world.inverse() {
            Some(inv) => inv,
            None => {
                warnings.push(format!("Node '{}' has degenerate/zero-scale transform; hidden.", n.id));
                node_visible = false;
                Mat3::IDENTITY
            }
        };
        let scale_est = world.min_scale();
        if let Some(ref fspec) = n.fill {
            if let Ok(pidx) = fspec.trim().parse::<usize>() {
                if pidx >= working.palette.len() {
                    warnings.push(format!("Node '{}' references out-of-bounds palette index {pidx}.", n.id));
                }
            }
        }
        let fill = resolve_color(n.fill.as_deref(), &working.palette, [0.9, 0.9, 0.95, 1.0]);
        let has_fill2 = n.fill2.as_deref().map(|s| !s.trim().is_empty()).unwrap_or(false);
        let fill2 = resolve_color(n.fill2.as_deref(), &working.palette, fill);
        if let Some(mi) = n.material {
            if mi >= working.materials.len() {
                warnings.push(format!("Node '{}' references out-of-bounds material index {mi}.", n.id));
            }
        }
        let material = n
            .material
            .and_then(|mi| working.materials.get(mi))
            .cloned()
            .unwrap_or_default();

        let (csg_op, csg_k, csg_target_mask, mirror_x, repeat_x, repeat_y) = if let Some(ref c) = n.csg {
            let mut op_code = match c.op.as_str() {
                "smooth_union" | "smin" => 1,
                "subtract" | "diff" => 2,
                "intersect" => 3,
                "union" => 4,
                _ => 0,
            };
            let t_mask = if c.target.as_deref() == Some(n.id.as_str()) {
                warnings.push(format!("Node '{}' references itself as csg.target; ignoring CSG op.", n.id));
                op_code = 0;
                0
            } else {
                c.target
                    .as_ref()
                    .and_then(|tid| id_to_idx.get(tid))
                    .map(|&ti| (ti + 1) as u32)
                    .unwrap_or(0)
            };
            (op_code, c.k.max(0.0), t_mask, c.mirror_x, c.repeat_x.max(0.0), c.repeat_y.max(0.0))
        } else {
            (0, 0.0, 0, false, 0.0, 0.0)
        };

        let mut p = [0.0f32; 8];
        let mut poly_verts = Vec::new();
        match n.kind.as_str() {
            "bg_grad" => {
                p[0] = n.grad_angle_deg.to_radians();
            }
            "sdf_circle" => {
                p[0] = param_f32(n, "r", 0.25).max(1e-4);
            }
            "sdf_ring" => {
                p[0] = param_f32(n, "r", 0.35).max(1e-4);
                p[1] = param_f32(n, "thickness", 0.04).max(1e-4) * 0.5;
            }
            "sdf_arc" => {
                let ra = param_f32(n, "r", 0.35).max(1e-4);
                let rb = param_f32(n, "thickness", 0.04).max(1e-4) * 0.5;
                let start_deg = param_f32(n, "start_deg", 0.0);
                let end_deg = param_f32(n, "end_deg", 180.0);
                let diff = end_deg - start_deg;
                let raw_span = diff.rem_euclid(360.0);
                let span = if raw_span == 0.0 && diff.abs() > 1e-6 {
                    360.0
                } else {
                    raw_span
                };
                let half_span = (span * 0.5).to_radians().clamp(1e-4, std::f32::consts::PI);
                let mid_rad = (start_deg + span * 0.5).to_radians();
                let rot_rad = mid_rad - std::f32::consts::FRAC_PI_2;
                p[0] = ra;
                p[1] = rb;
                p[2] = rot_rad.cos();
                p[3] = rot_rad.sin();
                p[4] = half_span.sin();
                p[5] = half_span.cos();
            }
            "sdf_box" => {
                p[0] = param_f32(n, "w", 0.4).max(1e-4) * 0.5;
                p[1] = param_f32(n, "h", 0.25).max(1e-4) * 0.5;
            }
            "sdf_rbox" => {
                p[0] = param_f32(n, "w", 0.4).max(1e-4) * 0.5;
                p[1] = param_f32(n, "h", 0.25).max(1e-4) * 0.5;
                p[2] = param_f32(n, "corner", 0.05).max(0.0);
            }
            "sdf_capsule" => {
                p[0] = param_f32(n, "ax", -0.2);
                p[1] = param_f32(n, "ay", 0.0);
                p[2] = param_f32(n, "bx", 0.2);
                p[3] = param_f32(n, "by", 0.0);
                p[4] = param_f32(n, "r", 0.04).max(1e-4);
            }
            "sdf_ellipse" => {
                p[0] = param_f32(n, "rx", 0.3).max(1e-4);
                p[1] = param_f32(n, "ry", 0.2).max(1e-4);
            }
            "sdf_star" => {
                p[0] = param_f32(n, "r", 0.25).max(1e-4);
                p[1] = param_f32(n, "inner", 0.45).clamp(0.05, 0.99);
                p[2] = param_u32(n, "points", 5).clamp(3, 24) as f32;
            }
            "sdf_polygon" => {
                if let Some(arr) = n.params.get("points").and_then(|v| v.as_array()) {
                    for pt in arr.iter().take(32) {
                        if let Some(pair) = pt.as_array() {
                            if pair.len() >= 2 {
                                let vx = pair[0].as_f64().unwrap_or(0.0) as f32;
                                let vy = pair[1].as_f64().unwrap_or(0.0) as f32;
                                if vx.is_finite() && vy.is_finite() {
                                    poly_verts.push([vx, vy]);
                                }
                            }
                        }
                    }
                }
            }
            "bezier" => {
                p[0] = param_f32(n, "ax", -0.3);
                p[1] = param_f32(n, "ay", -0.1);
                p[2] = param_f32(n, "bx", 0.0);
                p[3] = param_f32(n, "by", 0.25);
                p[4] = param_f32(n, "cx", 0.3);
                p[5] = param_f32(n, "cy", -0.1);
                p[6] = param_f32(n, "width", 0.03).max(1e-4);
            }
            "diffusion_curve" => {
                p[0] = param_f32(n, "ax", -0.4);
                p[1] = param_f32(n, "ay", 0.0);
                p[2] = param_f32(n, "bx", 0.0);
                p[3] = param_f32(n, "by", 0.35);
                p[4] = param_f32(n, "cx", 0.4);
                p[5] = param_f32(n, "cy", 0.0);
                p[6] = param_f32(n, "blur", 0.28).clamp(0.02, 2.0);
            }
            "gaussian2d" => {
                p[0] = param_f32(n, "sx", 0.25).max(1e-3);
                p[1] = param_f32(n, "sy", 0.25).max(1e-3);
                p[2] = param_f32(n, "rot_deg", 0.0).to_radians();
                p[3] = param_f32(n, "amplitude", 1.0).clamp(0.0, 4.0);
            }
            "fbm_ridge" => {
                p[0] = param_f32(n, "base_y", -0.2);
                p[1] = param_f32(n, "amp", 0.3).max(0.0);
                p[2] = param_f32(n, "freq", 2.2).max(0.1);
                p[3] = param_u32(n, "octaves", 5).clamp(1, 7) as f32;
                p[4] = param_f32(n, "seed", working.meta.seed as f32);
                p[5] = if n.params.get("ridge").and_then(|v| v.as_bool()).unwrap_or(true) {
                    1.0
                } else {
                    0.0
                };
                p[6] = param_f32(n, "bottom_y", -1.5);
            }
            "noise_field" => {
                p[0] = param_f32(n, "freq", 3.5).max(0.1);
                p[1] = param_u32(n, "octaves", 4).clamp(1, 6) as f32;
                p[2] = param_f32(n, "seed", working.meta.seed as f32);
                p[3] = param_f32(n, "threshold", 0.45);
                p[4] = param_f32(n, "scale_alpha", 0.65).clamp(0.0, 1.0);
                let mode = n.params.get("mode").and_then(|v| v.as_str()).unwrap_or("mist");
                p[5] = match mode {
                    "ripple" => 1.0,
                    "grain" => 2.0,
                    _ => 0.0,
                };
                p[6] = param_f32(n, "y_min", -10.0);
                p[7] = param_f32(n, "y_max", 10.0);
            }
            _ => {}
        }

        let angle = if n.kind == "bg_grad" {
            param_f32(n, "angle", n.grad_angle_deg)
        } else {
            n.grad_angle_deg
        };

        let blend_mode = match n.blend.trim().to_ascii_lowercase().as_str() {
            "multiply" => 1,
            "screen" => 2,
            "overlay" => 3,
            "add" | "linear_dodge" => 4,
            "soft_light" => 5,
            _ => 0,
        };
        let tex_id = match material.texture.trim().to_ascii_lowercase().as_str() {
            "leather" => 1,
            "metal" => 2,
            "marble" => 3,
            "carbon" => 4,
            "water" => 5,
            "wood" => 6,
            "fabric" => 7,
            _ => 0,
        };

        nodes_out.push(ResolvedNode {
            mask_id: (idx + 1) as u32,
            id: n.id.clone(),
            kind: n.kind.clone(),
            z: n.z,
            world,
            inv_world,
            scale_est,
            fill,
            fill2,
            has_fill2,
            grad_angle_rad: angle.to_radians(),
            material,
            softness: n.softness.max(0.0005),
            mirror_x,
            repeat_x,
            repeat_y,
            csg_op,
            csg_k,
            csg_target_mask: csg_target_mask,
            p,
            poly_verts,
            visible: node_visible,
            blend_mode,
            tex_id,
        });
    }

    // Painter's order ascending by z, tie-break by mask_id (declaration order)
    nodes_out.sort_by(|a, b| {
        a.z.partial_cmp(&b.z)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.mask_id.cmp(&b.mask_id))
    });

    Ok(ResolvedScene {
        scene: working,
        nodes: nodes_out,
        warnings,
    })
}

#[allow(dead_code)]
pub fn _keep_vec2(_v: Vec2) {}
