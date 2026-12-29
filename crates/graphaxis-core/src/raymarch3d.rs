//! Zero-diffusion 3D SDF Raymarching + Cook-Torrance GGX PBR + Studio IBL +
//! IQ Soft Shadows + SDF AO + 1-Bounce Reflection & Fresnel Glass Refraction.

use crate::color::parse_color;
use crate::coords::Vec2;
use crate::ir::{Camera3D, MaterialDef, NodeDef, SceneGraph};
use crate::layout::resolve_color;
use crate::lighting::resolve_lights;
use crate::postfx;
use crate::primitives::eval_procedural_surface;
use crate::RenderOutput;
use rayon::prelude::*;
use std::collections::HashMap;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
struct V3 {
    x: f32,
    y: f32,
    z: f32,
}

impl V3 {
    #[inline]
    fn new(x: f32, y: f32, z: f32) -> Self { Self { x, y, z } }
    #[inline]
    fn add(self, o: Self) -> Self { Self::new(self.x + o.x, self.y + o.y, self.z + o.z) }
    #[inline]
    fn sub(self, o: Self) -> Self { Self::new(self.x - o.x, self.y - o.y, self.z - o.z) }
    #[inline]
    fn mul(self, s: f32) -> Self { Self::new(self.x * s, self.y * s, self.z * s) }
    #[inline]
    fn dot(self, o: Self) -> f32 { self.x * o.x + self.y * o.y + self.z * o.z }
    #[inline]
    fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }
    #[inline]
    fn len(self) -> f32 { self.dot(self).sqrt() }
    #[inline]
    fn norm(self) -> Self {
        let l = self.len().max(1e-6);
        Self::new(self.x / l, self.y / l, self.z / l)
    }
    #[inline]
    fn reflect(self, n: Self) -> Self {
        self.sub(n.mul(2.0 * self.dot(n)))
    }
    #[inline]
    fn refract(self, n: Self, eta: f32) -> Option<Self> {
        let cosi = (-self.dot(n)).clamp(-1.0, 1.0);
        let k = 1.0 - eta * eta * (1.0 - cosi * cosi);
        if k < 0.0 {
            None
        } else {
            Some(self.mul(eta).add(n.mul(eta * cosi - k.sqrt())).norm())
        }
    }
    #[inline]
    fn clamp01(self) -> Self {
        Self::new(self.x.clamp(0.0, 1.0), self.y.clamp(0.0, 1.0), self.z.clamp(0.0, 1.0))
    }
    #[inline]
    fn to_arr(self) -> [f32; 3] { [self.x, self.y, self.z] }
}

#[derive(Clone, Debug)]
struct Node3D {
    mask_id: u32,
    kind: String,
    pos: V3,
    rot_rad: V3, // Euler XYZ (radians)
    scale: f32,
    p: [f32; 8],
    color: [f32; 3],
    color2: [f32; 3],
    has_color2: bool,
    mat: MaterialDef,
    tex_id: u8,
    pattern_id: u8, // 0=none, 1=soccer, 2=checker, 3=stripes, 4=grid
    csg_op: u8,     // 0=none, 1=smooth_union, 2=subtract, 3=intersect, 4=union
    csg_k: f32,
    csg_target_idx: Option<usize>,
    is_csg_consumed: bool,
}

#[inline]
fn pf32(n: &NodeDef, k: &str, d: f32) -> f32 {
    n.params
        .get(k)
        .and_then(|v| v.as_f64())
        .map(|v| v as f32)
        .filter(|v| v.is_finite())
        .unwrap_or(d)
}

#[inline]
fn rotate_inv_xyz(mut p: V3, rot: V3) -> V3 {
    if rot.z.abs() > 1e-6 {
        let (s, c) = (-rot.z).sin_cos();
        let x = p.x * c - p.y * s;
        let y = p.x * s + p.y * c;
        p.x = x;
        p.y = y;
    }
    if rot.y.abs() > 1e-6 {
        let (s, c) = (-rot.y).sin_cos();
        let x = p.x * c + p.z * s;
        let z = -p.x * s + p.z * c;
        p.x = x;
        p.z = z;
    }
    if rot.x.abs() > 1e-6 {
        let (s, c) = (-rot.x).sin_cos();
        let y = p.y * c - p.z * s;
        let z = p.y * s + p.z * c;
        p.y = y;
        p.z = z;
    }
    p
}

#[inline]
fn smin(a: f32, b: f32, k: f32) -> f32 {
    let kk = k.max(1e-5);
    let h = (kk - (a - b).abs()).max(0.0) / kk;
    a.min(b) - h * h * kk * 0.25
}

#[inline]
fn smoothstep_f(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0).max(1e-6)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Exact 12-vertex normalized icosahedron for authentic soccer-ball Voronoi seams & pentagons.
fn icosahedron_dirs() -> [V3; 12] {
    let phi = 1.618_034f32;
    let inv = 1.0 / (1.0 + phi * phi).sqrt();
    let a = inv;
    let b = phi * inv;
    [
        V3::new(0.0, a, b),   V3::new(0.0, -a, b),  V3::new(0.0, a, -b),  V3::new(0.0, -a, -b),
        V3::new(a, b, 0.0),   V3::new(-a, b, 0.0),  V3::new(a, -b, 0.0),  V3::new(-a, -b, 0.0),
        V3::new(b, 0.0, a),   V3::new(-b, 0.0, a),  V3::new(b, 0.0, -a),  V3::new(-b, 0.0, -a),
    ]
}

/// Returns `(is_pentagon_blend, seam_groove_0_to_1, pillow_bulge_0_to_1)` on the unit sphere normal `dir`.
/// Uses the exact angular margin to the nearest icosahedron Voronoi bisector calibrated for the
/// equal-edge-length FIFA truncated icosahedron (12 regular black pentagons + 20 regular white hexagons)
/// with realistic cushion pillowing and stitched seam grooves.
#[inline]
fn eval_soccer_sphere(dir: V3, ico: &[V3; 12]) -> (f32, f32, f32) {
    let mut best1 = -2.0f32;
    let mut best2 = -2.0f32;
    for v in ico.iter() {
        let d = dir.dot(*v);
        if d > best1 {
            best2 = best1;
            best1 = d;
        } else if d > best2 {
            best2 = d;
        }
    }
    let margin = (best1 - best2).max(0.0);
    // Classic FIFA Telstar balance: regular black pentagons framed by wide plush white hexagons
    let pent_band = 0.268f32;
    let pent_blend = smoothstep_f(pent_band - 0.006, pent_band + 0.006, margin);
    let pent_edge_d = (margin - pent_band).abs();
    let pent_seam = 1.0 - smoothstep_f(0.0025, 0.0095, pent_edge_d);
    let hex_seam = if margin < pent_band {
        1.0 - smoothstep_f(0.0025, 0.010, margin)
    } else {
        0.0
    };
    let seam = pent_seam.max(hex_seam);
    let seam_d = if margin < pent_band {
        pent_edge_d.min(margin)
    } else {
        pent_edge_d
    };
    let pillow = smoothstep_f(0.0, 0.036, seam_d);
    (pent_blend, seam, pillow)
}

#[inline]
fn hash21_f(x: f32, y: f32) -> f32 {
    let n = (x * 127.1 + y * 311.7).sin() * 43_758.547;
    n - n.floor()
}

/// Fast deterministic procedural grass blade field for outdoor pitch rendering.
/// Returns `(height_01, tip_01, patch_var_01)`.
#[inline]
fn eval_grass_field(x: f32, z: f32, seed: f32) -> (f32, f32, f32) {
    // Organic field mottling (sunlit vs shaded turf patches)
    let p1 = (x * 0.95 + seed * 0.13).sin() * (z * 0.90 - seed * 0.07).cos();
    let p2 = (x * 2.1 - z * 1.6 + seed * 0.31).sin() * 0.5;
    let patch = (0.5 + 0.34 * p1 + 0.16 * p2).clamp(0.0, 1.0);

    // Layer 1: dense slender sunlit grass blades
    let wx1 = x * 46.0 + (z * 11.0).sin() * 1.4;
    let wz1 = z * 42.0 + (x * 9.0).cos() * 1.2;
    let gx1 = wx1.floor();
    let gz1 = wz1.floor();
    let fx1 = wx1 - gx1;
    let fz1 = wz1 - gz1;
    let h1 = hash21_f(gx1 + seed, gz1 - seed);
    let lean1 = (h1 - 0.5) * 0.9;
    let d1 = ((fx1 - 0.5 - lean1 * (fz1 - 0.5)).abs() * 3.1).clamp(0.0, 1.0);
    let b1 = (1.0 - d1).powf(1.5) * (0.35 + 0.65 * h1);

    // Layer 2: cross-angled mid tufts for natural layered turf texture
    let rx = (x * 0.78 + z * 0.62) * 29.0 + (z * 7.5).sin() * 0.9;
    let rz = (-x * 0.62 + z * 0.78) * 27.0 + (x * 6.5).cos() * 0.9;
    let gx2 = rx.floor();
    let gz2 = rz.floor();
    let fx2 = rx - gx2;
    let fz2 = rz - gz2;
    let h2 = hash21_f(gx2 * 1.3 + 7.1 + seed, gz2 * 1.7 + 3.3);
    let d2 = ((fx2 - 0.5).abs() * 3.2 + (fz2 - 0.5).abs() * 0.85).clamp(0.0, 1.0);
    let b2 = (1.0 - d2).powf(1.4) * (0.30 + 0.70 * h2);

    // Layer 3: fine micro-stipple to break up any geometric regularity
    let h3 = hash21_f((x * 84.0).floor() + seed * 0.5, (z * 84.0).floor() - seed * 0.5);
    let height = (b1 * 0.56 + b2 * 0.48 + h3 * 0.14).clamp(0.0, 1.0);
    let tip = (height * (0.50 + 0.50 * patch) + (h1 * 0.22 - 0.10)).clamp(0.0, 1.0);
    (height, tip, patch)
}

#[inline]
fn eval_prim_local(n: &Node3D, lp: V3, ico: &[V3; 12]) -> f32 {
    let d_raw = match n.kind.as_str() {
        "sdf3d_sphere" => {
            let mut d = lp.len() - n.p[0];
            if n.pattern_id == 1 && d.abs() < 0.075 {
                let dir = lp.norm();
                let (_, seam, pillow) = eval_soccer_sphere(dir, ico);
                d = d - pillow * 0.008 + seam * 0.007;
            }
            d
        }
        "sdf3d_box" => {
            let qx = lp.x.abs() - n.p[0];
            let qy = lp.y.abs() - n.p[1];
            let qz = lp.z.abs() - n.p[2];
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            let oz = qz.max(0.0);
            (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy.max(qz)).min(0.0)
        }
        "sdf3d_rbox" => {
            let r = n.p[3];
            let qx = lp.x.abs() - (n.p[0] - r).max(0.0);
            let qy = lp.y.abs() - (n.p[1] - r).max(0.0);
            let qz = lp.z.abs() - (n.p[2] - r).max(0.0);
            let ox = qx.max(0.0);
            let oy = qy.max(0.0);
            let oz = qz.max(0.0);
            (ox * ox + oy * oy + oz * oz).sqrt() + qx.max(qy.max(qz)).min(0.0) - r
        }
        "sdf3d_torus" => {
            let qx = (lp.x * lp.x + lp.z * lp.z).sqrt() - n.p[0];
            let qy = lp.y;
            (qx * qx + qy * qy).sqrt() - n.p[1]
        }
        "sdf3d_cylinder" => {
            let r = n.p[0];
            let h = n.p[1];
            let corner = n.p[2];
            let dx = (lp.x * lp.x + lp.z * lp.z).sqrt() - (r - corner).max(0.0);
            let dy = lp.y.abs() - (h - corner).max(0.0);
            dx.max(dy).min(0.0) + (dx.max(0.0).powi(2) + dy.max(0.0).powi(2)).sqrt() - corner
        }
        "sdf3d_capsule" => {
            let a = V3::new(n.p[0], n.p[1], n.p[2]);
            let b = V3::new(n.p[3], n.p[4], n.p[5]);
            let pa = lp.sub(a);
            let ba = b.sub(a);
            let h = (pa.dot(ba) / ba.dot(ba).max(1e-6)).clamp(0.0, 1.0);
            pa.sub(ba.mul(h)).len() - n.p[6]
        }
        "sdf3d_cone" => {
            let r = n.p[0];
            let h = n.p[1];
            let qx = (lp.x * lp.x + lp.z * lp.z).sqrt();
            let qy = lp.y - h * 0.5;
            let k1x = r;
            let k1y = -h;
            let t = ((qx * k1x + qy * k1y) / (k1x * k1x + k1y * k1y).max(1e-6)).clamp(0.0, 1.0);
            let cx = qx - k1x * t;
            let cy = qy - k1y * t;
            let base_x = (qx - r).max(0.0);
            let base_y = qy + h;
            let d_side = (cx * cx + cy * cy).sqrt();
            let d_base = (base_x * base_x + base_y * base_y).sqrt();
            let s = if cx > 0.0 || qy < -h { 1.0 } else { -1.0 };
            d_side.min(d_base) * s
        }
        "sdf3d_plane" => {
            let ny = n.p[0];
            let offset = n.p[1];
            let mut d = lp.y * ny - offset;
            if n.pattern_id == 5 && d.abs() < 0.14 {
                let r = (lp.x * lp.x + lp.z * lp.z).sqrt();
                let fade = (1.0 - smoothstep_f(1.6, 4.4, r)).clamp(0.0, 1.0);
                if fade > 0.01 {
                    let (gh, _, _) = eval_grass_field(lp.x, lp.z, n.p[2]);
                    d -= gh * 0.024 * fade;
                }
            }
            d
        }
        _ => 1e5,
    };
    d_raw * n.scale
}

#[inline]
fn eval_node_dist(n: &Node3D, wp: V3, all: &[Node3D], ico: &[V3; 12]) -> f32 {
    let lp = rotate_inv_xyz(wp.sub(n.pos), n.rot_rad).mul(1.0 / n.scale.max(1e-4));
    let mut d = eval_prim_local(n, lp, ico);
    if n.csg_op > 0 {
        if let Some(ti) = n.csg_target_idx {
            let tn = &all[ti];
            let tlp = rotate_inv_xyz(wp.sub(tn.pos), tn.rot_rad).mul(1.0 / tn.scale.max(1e-4));
            let td = eval_prim_local(tn, tlp, ico);
            d = match n.csg_op {
                1 => smin(d, td, n.csg_k),
                2 => td.max(-d), // subtract this node from target
                3 => d.max(td),
                4 => d.min(td),
                _ => d,
            };
        }
    }
    d
}

/// Returns `(min_dist, node_idx)`.
#[inline]
fn map_scene(wp: V3, nodes: &[Node3D], ico: &[V3; 12]) -> (f32, Option<usize>) {
    let mut best_d = 1e5f32;
    let mut best_i: Option<usize> = None;
    for (i, n) in nodes.iter().enumerate() {
        if n.is_csg_consumed {
            continue;
        }
        let d = eval_node_dist(n, wp, nodes, ico);
        if d < best_d {
            best_d = d;
            best_i = Some(i);
        }
    }
    (best_d, best_i)
}

#[inline]
fn calc_normal(wp: V3, nodes: &[Node3D], ico: &[V3; 12]) -> V3 {
    let e = 0.0012f32;
    let k0 = V3::new(1.0, -1.0, -1.0);
    let k1 = V3::new(-1.0, -1.0, 1.0);
    let k2 = V3::new(-1.0, 1.0, -1.0);
    let k3 = V3::new(1.0, 1.0, 1.0);
    k0.mul(map_scene(wp.add(k0.mul(e)), nodes, ico).0)
        .add(k1.mul(map_scene(wp.add(k1.mul(e)), nodes, ico).0))
        .add(k2.mul(map_scene(wp.add(k2.mul(e)), nodes, ico).0))
        .add(k3.mul(map_scene(wp.add(k3.mul(e)), nodes, ico).0))
        .norm()
}

#[inline]
fn calc_soft_shadow(ro: V3, rd: V3, t_min: f32, t_max: f32, k: f32, nodes: &[Node3D], ico: &[V3; 12]) -> f32 {
    let mut res = 1.0f32;
    let mut t = t_min;
    for _ in 0..24 {
        let (h, _) = map_scene(ro.add(rd.mul(t)), nodes, ico);
        if h < 0.001 {
            return 0.0;
        }
        res = res.min((k * h / t).clamp(0.0, 1.0));
        t += h.clamp(0.02, 0.45);
        if t > t_max {
            break;
        }
    }
    res.clamp(0.0, 1.0)
}

#[inline]
fn calc_ao(pos: V3, n: V3, nodes: &[Node3D], ico: &[V3; 12], samples: usize) -> f32 {
    let mut occ = 0.0f32;
    let mut sca = 1.0f32;
    let n_s = samples.clamp(1, 8);
    let step = if n_s <= 3 { 0.135 } else if n_s == 4 { 0.11 } else { 0.095 };
    for i in 0..n_s {
        let h = 0.02 + step * i as f32;
        let (d, _) = map_scene(pos.add(n.mul(h)), nodes, ico);
        occ += (h - d) * sca;
        sca *= 0.72;
    }
    (1.0 - 2.6 * occ).clamp(0.08, 1.0)
}

/// Analytic closed-form HDR Studio / Sky IBL (0 MB HDRI files).
#[inline]
fn sample_sky_ibl(rd: V3, sky: &str, bg: [f32; 3]) -> V3 {
    let up = rd.y.clamp(-1.0, 1.0);
    let t = (up * 0.5 + 0.5).clamp(0.0, 1.0);
    match sky {
        "white_studio" => {
            let base = V3::new(0.86, 0.89, 0.94).mul(1.0 - t).add(V3::new(1.0, 1.0, 1.0).mul(t));
            let key = rd.dot(V3::new(-0.55, 0.72, 0.42).norm()).max(0.0).powf(18.0) * 1.4;
            let rim = rd.dot(V3::new(0.75, 0.35, -0.55).norm()).max(0.0).powf(24.0) * 0.9;
            base.add(V3::new(key + rim, key + rim, key + rim))
        }
        "sunset" => {
            let horiz = V3::new(1.15, 0.48, 0.24);
            let zenith = V3::new(0.10, 0.16, 0.38);
            let mut col = horiz.mul((1.0 - t).powf(1.2)).add(zenith.mul(t));
            let sun = rd.dot(V3::new(-0.45, 0.26, -0.85).norm()).max(0.0);
            col = col.add(V3::new(2.2, 1.35, 0.65).mul(sun.powf(48.0)));
            col = col.add(V3::new(0.9, 0.45, 0.2).mul(sun.powf(6.0) * 0.45));
            col
        }
        "cyber" => {
            let base = V3::new(0.04, 0.06, 0.14).mul(1.0 - t).add(V3::new(0.01, 0.02, 0.08).mul(t));
            let neon_l = rd.dot(V3::new(-0.8, 0.25, 0.5).norm()).max(0.0).powf(12.0);
            let neon_r = rd.dot(V3::new(0.8, 0.2, 0.5).norm()).max(0.0).powf(12.0);
            base.add(V3::new(0.15, 1.4, 2.0).mul(neon_l * 0.85))
                .add(V3::new(1.8, 0.25, 1.35).mul(neon_r * 0.75))
        }
        "night" => {
            let base = V3::new(0.02, 0.04, 0.09).mul(1.0 - t).add(V3::new(0.01, 0.02, 0.04).mul(t));
            let moon = rd.dot(V3::new(0.45, 0.62, -0.64).norm()).max(0.0).powf(32.0);
            base.add(V3::new(0.85, 1.0, 1.3).mul(moon * 1.1))
        }
        "daylight" | "stadium" | "meadow" => {
            // Seamless warm sunlit green bokeh backdrop matching the outdoor turf (zero hard horizon line)
            let t_s = ((up + 0.18) / 1.18).clamp(0.0, 1.0);
            let low = V3::new(0.11, 0.17, 0.045);
            let mid = V3::new(0.24, 0.30, 0.105);
            let high = V3::new(0.38, 0.42, 0.17);
            let mut col = if t_s < 0.48 {
                let k = t_s / 0.48;
                low.mul(1.0 - k).add(mid.mul(k))
            } else {
                let k = (t_s - 0.48) / 0.52;
                mid.mul(1.0 - k).add(high.mul(k))
            };
            let sun = rd.dot(V3::new(-0.48, 0.58, 0.66).norm()).max(0.0);
            col = col.add(V3::new(1.15, 1.02, 0.65).mul(sun.powf(18.0) * 0.45));
            col
        }
        "none" => V3::new(bg[0], bg[1], bg[2]),
        _ => {
            // "studio": dark cinema backdrop + crisp overhead & side softboxes
            let horizon = V3::new(0.09, 0.18, 0.22);
            let top = V3::new(0.02, 0.05, 0.09);
            let mut col = horizon.mul((1.0 - t).powf(1.4)).add(top.mul(t));
            let sb1 = rd.dot(V3::new(-0.52, 0.72, 0.45).norm()).max(0.0).powf(14.0);
            let sb2 = rd.dot(V3::new(0.76, 0.30, 0.55).norm()).max(0.0).powf(20.0);
            let sb3 = rd.dot(V3::new(0.0, 0.88, -0.45).norm()).max(0.0).powf(10.0);
            col = col
                .add(V3::new(1.65, 1.62, 1.55).mul(sb1 * 0.95))
                .add(V3::new(0.55, 1.05, 1.45).mul(sb2 * 0.75))
                .add(V3::new(0.95, 1.05, 1.15).mul(sb3 * 0.45));
            col
        }
    }
}

/// Cook-Torrance GGX direct BRDF term.
#[inline]
fn ggx_brdf(n: V3, v: V3, l: V3, albedo: V3, rough: f32, metal: f32) -> V3 {
    let ndl = n.dot(l).max(0.0);
    if ndl <= 1e-4 {
        return V3::new(0.0, 0.0, 0.0);
    }
    let ndv = n.dot(v).max(1e-4);
    let h = v.add(l).norm();
    let ndh = n.dot(h).max(0.0);
    let hdv = h.dot(v).max(0.0);

    let a = (rough * rough).max(0.02);
    let a2 = a * a;
    let denom_d = ndh * ndh * (a2 - 1.0) + 1.0;
    let d_ggx = a2 / (std::f32::consts::PI * denom_d * denom_d).max(1e-5);

    let k = ((rough + 1.0) * (rough + 1.0)) * 0.125;
    let g_v = ndv / (ndv * (1.0 - k) + k).max(1e-5);
    let g_l = ndl / (ndl * (1.0 - k) + k).max(1e-5);
    let g = g_v * g_l;

    let f0 = V3::new(
        0.04 * (1.0 - metal) + albedo.x * metal,
        0.04 * (1.0 - metal) + albedo.y * metal,
        0.04 * (1.0 - metal) + albedo.z * metal,
    );
    let sch = (1.0 - hdv).clamp(0.0, 1.0).powi(5);
    let f = V3::new(
        f0.x + (1.0 - f0.x) * sch,
        f0.y + (1.0 - f0.y) * sch,
        f0.z + (1.0 - f0.z) * sch,
    );

    let spec = f.mul((d_ggx * g) / (4.0 * ndv * ndl).max(1e-4));
    let kd = V3::new((1.0 - f.x) * (1.0 - metal), (1.0 - f.y) * (1.0 - metal), (1.0 - f.z) * (1.0 - metal));
    let diff = V3::new(
        albedo.x * kd.x / std::f32::consts::PI,
        albedo.y * kd.y / std::f32::consts::PI,
        albedo.z * kd.z / std::f32::consts::PI,
    );
    diff.add(spec).mul(ndl * std::f32::consts::PI)
}

#[inline]
fn eval_triplanar_tex(tex_id: u8, lp: V3, n: V3, scale: f32, seed: f32) -> (f32, f32, f32) {
    let ax = n.x.abs().powi(2);
    let ay = n.y.abs().powi(2);
    let az = n.z.abs().powi(2);
    let wsum = (ax + ay + az).max(1e-5);
    let wx = ax / wsum;
    let wy = ay / wsum;
    let wz = az / wsum;
    let (ax_m, rx_d, hx) = eval_procedural_surface(tex_id, Vec2::new(lp.z, lp.y), scale, seed);
    let (ay_m, ry_d, hy) = eval_procedural_surface(tex_id, Vec2::new(lp.x, lp.z), scale, seed);
    let (az_m, rz_d, hz) = eval_procedural_surface(tex_id, Vec2::new(lp.x, lp.y), scale, seed);
    (
        ax_m * wx + ay_m * wy + az_m * wz,
        rx_d * wx + ry_d * wy + rz_d * wz,
        hx * wx + hy * wy + hz * wz,
    )
}

pub fn should_use_raymarch3d(scene: &SceneGraph) -> bool {
    scene.meta.mode.trim().eq_ignore_ascii_case("3d")
        || scene.nodes.iter().any(|n| n.kind.starts_with("sdf3d_"))
}

fn build_nodes_3d(scene: &SceneGraph) -> Vec<Node3D> {
    let id_to_idx: HashMap<&str, usize> = scene
        .nodes
        .iter()
        .enumerate()
        .map(|(i, n)| (n.id.as_str(), i))
        .collect();
    let mut consumed = vec![false; scene.nodes.len()];
    let mut out = Vec::with_capacity(scene.nodes.len());

    for (idx, n) in scene.nodes.iter().enumerate() {
        if !n.kind.starts_with("sdf3d_") || n.visible <= 0.0 {
            continue;
        }
        let mat = n
            .material
            .and_then(|mi| scene.materials.get(mi))
            .cloned()
            .unwrap_or_default();
        let c1 = resolve_color(n.fill.as_deref(), &scene.palette, [0.92, 0.94, 0.97, 1.0]);
        let has_c2 = n.fill2.as_ref().map(|s| !s.trim().is_empty()).unwrap_or(false);
        let c2 = resolve_color(n.fill2.as_deref(), &scene.palette, [0.06, 0.09, 0.14, 1.0]);

        let pos = V3::new(
            pf32(n, "px", n.transform.tx),
            pf32(n, "py", n.transform.ty),
            pf32(n, "pz", n.z),
        );
        let rot_rad = V3::new(
            pf32(n, "rot_x", 0.0).to_radians(),
            pf32(n, "rot_y", n.transform.rot_deg).to_radians(),
            pf32(n, "rot_z", 0.0).to_radians(),
        );
        let scale = pf32(n, "scale", n.transform.sx.abs()).max(0.05);

        let mut p = [0.0f32; 8];
        match n.kind.as_str() {
            "sdf3d_sphere" => {
                p[0] = pf32(n, "r", 0.45).max(1e-3);
            }
            "sdf3d_box" => {
                p[0] = pf32(n, "sx", pf32(n, "w", 0.6)).max(1e-3) * 0.5;
                p[1] = pf32(n, "sy", pf32(n, "h", 0.6)).max(1e-3) * 0.5;
                p[2] = pf32(n, "sz", pf32(n, "d", 0.6)).max(1e-3) * 0.5;
            }
            "sdf3d_rbox" => {
                p[0] = pf32(n, "sx", pf32(n, "w", 0.6)).max(1e-3) * 0.5;
                p[1] = pf32(n, "sy", pf32(n, "h", 0.6)).max(1e-3) * 0.5;
                p[2] = pf32(n, "sz", pf32(n, "d", 0.6)).max(1e-3) * 0.5;
                p[3] = pf32(n, "corner", 0.06).max(0.0);
            }
            "sdf3d_torus" => {
                p[0] = pf32(n, "r", 0.38).max(1e-3);
                p[1] = pf32(n, "tube", 0.12).max(1e-3);
            }
            "sdf3d_cylinder" => {
                p[0] = pf32(n, "r", 0.35).max(1e-3);
                p[1] = pf32(n, "h", 0.7).max(1e-3) * 0.5;
                p[2] = pf32(n, "corner", 0.02).max(0.0);
            }
            "sdf3d_capsule" => {
                p[0] = pf32(n, "ax", 0.0);
                p[1] = pf32(n, "ay", -0.3);
                p[2] = pf32(n, "az", 0.0);
                p[3] = pf32(n, "bx", 0.0);
                p[4] = pf32(n, "by", 0.3);
                p[5] = pf32(n, "bz", 0.0);
                p[6] = pf32(n, "r", 0.14).max(1e-3);
            }
            "sdf3d_cone" => {
                p[0] = pf32(n, "r", 0.38).max(1e-3);
                p[1] = pf32(n, "h", 0.75).max(1e-3);
            }
            "sdf3d_plane" => {
                p[0] = pf32(n, "ny", 1.0);
                p[1] = pf32(n, "offset", pos.y);
                p[2] = scene.meta.seed as f32;
                // Keep plane anchored at origin so offset is exact world height
            }
            _ => {}
        }

        let (csg_op, csg_k, csg_target_raw) = if let Some(ref c) = n.csg {
            let op = match c.op.to_ascii_lowercase().as_str() {
                "smooth_union" | "smin" => 1,
                "subtract" | "diff" => 2,
                "intersect" => 3,
                "union" => 4,
                _ => 0,
            };
            let tidx = c.target.as_deref().and_then(|t| id_to_idx.get(t).copied());
            (op, c.k.max(0.02), tidx)
        } else {
            (0, 0.0, None)
        };
        if csg_op > 0 {
            if let Some(ti) = csg_target_raw {
                consumed[ti] = true;
            }
        }

        let tex_id = match mat.texture.trim().to_ascii_lowercase().as_str() {
            "leather" => 1,
            "metal" => 2,
            "marble" => 3,
            "carbon" => 4,
            "water" => 5,
            "wood" => 6,
            "fabric" => 7,
            _ => 0,
        };
        let pattern_id = match mat.pattern.trim().to_ascii_lowercase().as_str() {
            "soccer" => 1,
            "checker" => 2,
            "stripes" => 3,
            "grid" => 4,
            "grass" | "turf" | "meadow" => 5,
            _ => 0,
        };

        out.push(Node3D {
            mask_id: (idx + 1) as u32,
            kind: n.kind.clone(),
            pos: if n.kind == "sdf3d_plane" { V3::new(0.0, 0.0, 0.0) } else { pos },
            rot_rad,
            scale,
            p,
            color: [c1[0], c1[1], c1[2]],
            color2: [c2[0], c2[1], c2[2]],
            has_color2: has_c2,
            mat,
            tex_id,
            pattern_id,
            csg_op,
            csg_k,
            csg_target_idx: csg_target_raw,
            is_csg_consumed: false,
        });
    }

    // Remap csg_target_idx from scene index to compact `out` index
    let mut mask_to_out: HashMap<u32, usize> = HashMap::new();
    for (oi, n3) in out.iter().enumerate() {
        mask_to_out.insert(n3.mask_id, oi);
    }
    for n3 in &mut out {
        if let Some(orig_ti) = n3.csg_target_idx {
            let t_mask = (orig_ti + 1) as u32;
            n3.csg_target_idx = mask_to_out.get(&t_mask).copied();
        }
    }
    for n3 in &mut out {
        let orig_i = (n3.mask_id - 1) as usize;
        if consumed.get(orig_i).copied().unwrap_or(false) {
            n3.is_csg_consumed = true;
        }
    }
    out
}

const MAX_3D_NODES: usize = 128;
const MAX_3D_DIM: u32 = 2048;

pub fn render_3d(
    scene: &SceneGraph,
    width: u32,
    height: u32,
) -> Result<RenderOutput, String> {
    let start = Instant::now();
    scene.validate(width, height)?;
    if width > MAX_3D_DIM || height > MAX_3D_DIM {
        return Err(format!(
            "3D raymarching dimensions {width}x{height} exceed safe limit {MAX_3D_DIM}x{MAX_3D_DIM}."
        ));
    }
    let nodes = build_nodes_3d(scene);
    if nodes.len() > MAX_3D_NODES {
        return Err(format!(
            "Too many 3D nodes ({} > {MAX_3D_NODES}).",
            nodes.len()
        ));
    }
    let ico = icosahedron_dirs();
    let lights = resolve_lights(scene);
    let bg = parse_color(&scene.meta.background).unwrap_or([0.04, 0.07, 0.12, 1.0]);
    let sky = scene.meta.sky.trim().to_ascii_lowercase();
    let ambient = scene.meta.ambient.clamp(0.05, 1.5);
    let seed = scene.meta.seed as f32;
    let gi_strength = if scene.meta.gi.is_finite() { scene.meta.gi.clamp(0.0, 2.0) } else { 0.0 };
    let (march_steps, refl_steps, refr_steps, ao_samples, gi_rays): (usize, usize, usize, usize, usize) =
        match scene.meta.quality.trim().to_ascii_lowercase().as_str() {
            "ultra_fast" | "fast" | "draft" => (72, 16, 12, 3, 4),
            "studio_max" | "max" | "cinema" | "studio" => (160, 36, 24, 5, 6),
            _ => (108, 24, 18, 4, 6),
        };

    let cam: Camera3D = scene.camera.clone().unwrap_or_default();
    let ro = V3::new(cam.pos[0], cam.pos[1], cam.pos[2]);
    let look = V3::new(cam.look_at[0], cam.look_at[1], cam.look_at[2]);
    let diff = look.sub(ro);
    let forward = if diff.len() > 1e-5 { diff.norm() } else { V3::new(0.0, 0.0, -1.0) };
    let world_up = if forward.y.abs() > 0.99 { V3::new(0.0, 0.0, 1.0) } else { V3::new(0.0, 1.0, 0.0) };
    let right = forward.cross(world_up).norm();
    let up = right.cross(forward).norm();
    let fov_rad = cam.fov_deg.clamp(15.0, 95.0).to_radians();
    let focal = 1.0 / (fov_rad * 0.5).tan();

    let w = width as usize;
    let h = height as usize;
    let total = w
        .checked_mul(h)
        .filter(|&t| t > 0)
        .ok_or_else(|| format!("Invalid 3D render dimensions {width}x{height}."))?;
    let aspect = width as f32 / height as f32;
    let t_max = 28.0f32;

    let shade_surface = |hit_pos: V3, hit_idx: usize, rd: V3, allow_bounce: bool| -> (V3, V3) {
        let node = &nodes[hit_idx];
        let mut n = calc_normal(hit_pos, &nodes, &ico);
        let lp = rotate_inv_xyz(hit_pos.sub(node.pos), node.rot_rad).mul(1.0 / node.scale.max(1e-4));

        let mut albedo = V3::new(node.color[0], node.color[1], node.color[2]);
        let mut rough = node.mat.roughness.clamp(0.05, 1.0);
        let metal = node.mat.metallic.clamp(0.0, 1.0);
        let c2 = if node.has_color2 {
            V3::new(node.color2[0], node.color2[1], node.color2[2])
        } else {
            V3::new(0.05, 0.07, 0.11)
        };

        // 3D Surface Patterns
        if node.pattern_id == 1 {
            // FIFA truncated icosahedron pentagons + pillowed leather panels + crisp stitching
            let dir = lp.norm();
            let (pent_b, seam, _) = eval_soccer_sphere(dir, &ico);
            albedo = albedo.mul(1.0 - pent_b).add(c2.mul(pent_b));
            albedo = albedo.mul(1.0 - seam * 0.80);
            let white_r = (rough + 0.06).clamp(0.26, 0.58);
            let black_r = (rough - 0.04).clamp(0.22, 0.40);
            rough = (white_r * (1.0 - pent_b) + black_r * pent_b + seam * 0.28).clamp(0.10, 1.0);
        } else if node.pattern_id == 5 {
            // Rich sunlit outdoor grass field (deep soil roots -> emerald turf -> golden-green tips)
            let (gh, tip, patch) = eval_grass_field(lp.x, lp.z, seed);
            let root = V3::new(0.012, 0.036, 0.006);
            let lush = albedo;
            let sunlit_tip = V3::new(
                (c2.x * 1.18).clamp(0.0, 1.0),
                (c2.y * 1.14).clamp(0.0, 1.0),
                (c2.z * 0.82).clamp(0.0, 1.0),
            );
            let mid = root.mul(1.0 - gh).add(lush.mul(gh));
            albedo = mid.mul(1.0 - tip * 0.58).add(sunlit_tip.mul(tip * 0.58));
            albedo = albedo.mul(0.76 + 0.36 * patch).clamp01();
            rough = (0.68 + (1.0 - tip) * 0.22).clamp(0.46, 0.96);
            // Subtle grass blade micro-normal perturbation
            let eps = 0.010f32;
            let (hx, _, _) = eval_grass_field(lp.x + eps, lp.z, seed);
            let (hz, _, _) = eval_grass_field(lp.x, lp.z + eps, seed);
            n = n.sub(V3::new((hx - gh) * 0.95, 0.0, (hz - gh) * 0.95)).norm();
        } else if node.pattern_id == 2 {
            let ck = ((lp.x * 2.5).floor() as i32 + (lp.z * 2.5).floor() as i32 + (lp.y * 2.5).floor() as i32) & 1;
            if ck != 0 {
                albedo = c2;
            }
        } else if node.pattern_id == 3 {
            let st = ((lp.y * 6.0).sin() * 0.5 + 0.5).clamp(0.0, 1.0);
            albedo = albedo.mul(1.0 - st).add(c2.mul(st));
        } else if node.pattern_id == 4 {
            let gx = (lp.x * 3.0).fract().abs();
            let gz = (lp.z * 3.0).fract().abs();
            let line = if gx < 0.04 || gx > 0.96 || gz < 0.04 || gz > 0.96 { 1.0 } else { 0.0 };
            albedo = albedo.mul(1.0 - line * 0.65).add(c2.mul(line * 0.65));
        }

        // Triplanar procedural PBR surface & bump
        if node.tex_id > 0 {
            let ts = node.mat.tex_scale.max(0.5);
            let (amul, rd_t, hc) = eval_triplanar_tex(node.tex_id, lp, n, ts, seed);
            albedo = albedo.mul(amul).clamp01();
            rough = (rough + rd_t).clamp(0.05, 1.0);
            let bump = node.mat.bump.clamp(0.0, 2.0);
            if bump > 0.001 {
                let eps = 0.015 / ts.max(1.0);
                let (_, _, hx) = eval_triplanar_tex(node.tex_id, V3::new(lp.x + eps, lp.y, lp.z), n, ts, seed);
                let (_, _, hy) = eval_triplanar_tex(node.tex_id, V3::new(lp.x, lp.y + eps, lp.z), n, ts, seed);
                let (_, _, hz) = eval_triplanar_tex(node.tex_id, V3::new(lp.x, lp.y, lp.z + eps), n, ts, seed);
                n = n
                    .sub(V3::new(hx - hc, hy - hc, hz - hc).mul(bump * 1.1))
                    .norm();
            }
        }

        let v = rd.mul(-1.0);
        let ao = calc_ao(hit_pos, n, &nodes, &ico, ao_samples);
        let refl_dir = rd.reflect(n).norm();
        let ibl_spec = sample_sky_ibl(refl_dir, &sky, [bg[0], bg[1], bg[2]]);
        let ibl_diff = sample_sky_ibl(n, &sky, [bg[0], bg[1], bg[2]]);

        let mut col = albedo
            .mul(ambient * ao * 0.65)
            .add(V3::new(
                albedo.x * ibl_diff.x,
                albedo.y * ibl_diff.y,
                albedo.z * ibl_diff.z,
            ).mul(0.28 * ao * (1.0 - metal * 0.7)));

        for l in &lights {
            let (ldir, atten, max_st) = if l.directional {
                (V3::new(l.pos[0], l.pos[1], l.pos[2]).norm(), 1.0, 10.0)
            } else {
                let dvec = V3::new(l.pos[0], l.pos[1], l.pos[2]).sub(hit_pos);
                let dist = dvec.len().max(1e-4);
                let a = (1.0 / (1.0 + (dist / l.radius).powi(2))).clamp(0.0, 1.0);
                (dvec.mul(1.0 / dist), a, dist.min(10.0))
            };
            let sh = if n.dot(ldir) > 0.0 {
                calc_soft_shadow(hit_pos.add(n.mul(0.015)), ldir, 0.02, max_st, 14.0, &nodes, &ico)
            } else {
                0.0
            };
            let brdf = ggx_brdf(n, v, ldir, albedo, rough, metal);
            let e = l.intensity * atten * (0.12 + 0.88 * sh);
            col = col.add(V3::new(
                brdf.x * l.color[0] * e,
                brdf.y * l.color[1] * e,
                brdf.z * l.color[2] * e,
            ));
        }

        // Emissive contribution
        if node.mat.emissive > 0.001 {
            col = col.add(albedo.mul(node.mat.emissive * 1.15));
        }

        // Deterministic hemisphere Radiance GI colored light bounce (0 noise)
        if allow_bounce && gi_strength > 0.001 && gi_rays > 0 {
            let up_ref = if n.y.abs() > 0.9 { V3::new(1.0, 0.0, 0.0) } else { V3::new(0.0, 1.0, 0.0) };
            let tan_u = n.cross(up_ref).norm();
            let tan_v = n.cross(tan_u).norm();
            let mut gi_acc = V3::new(0.0, 0.0, 0.0);
            let tilt_c = 0.669f32; // cos(48 deg)
            let tilt_s = 0.743f32; // sin(48 deg)
            let dirs = [
                n,
                n.mul(tilt_c).add(tan_u.mul(tilt_s)).norm(),
                n.mul(tilt_c).add(tan_u.mul(0.309 * tilt_s)).add(tan_v.mul(0.951 * tilt_s)).norm(),
                n.mul(tilt_c).add(tan_u.mul(-0.809 * tilt_s)).add(tan_v.mul(0.588 * tilt_s)).norm(),
                n.mul(tilt_c).add(tan_u.mul(-0.809 * tilt_s)).add(tan_v.mul(-0.588 * tilt_s)).norm(),
                n.mul(tilt_c).add(tan_u.mul(0.309 * tilt_s)).add(tan_v.mul(-0.951 * tilt_s)).norm(),
            ];
            let active_rays = gi_rays.min(dirs.len());
            let gi_ro = hit_pos.add(n.mul(0.025));
            for &gdir in &dirs[..active_rays] {
                let mut gt = 0.03f32;
                let mut hit_gi = false;
                for _ in 0..14 {
                    let gp = gi_ro.add(gdir.mul(gt));
                    let (gd, gi_i) = map_scene(gp, &nodes, &ico);
                    if gd < 0.008 {
                        if let Some(gidx) = gi_i {
                            if gidx != hit_idx {
                                let gn = &nodes[gidx];
                                let falloff = 1.0 / (1.0 + 0.35 * gt * gt);
                                let rad_scale = (0.45 + gn.mat.emissive * 2.2) * falloff;
                                gi_acc = gi_acc.add(V3::new(
                                    gn.color[0] * rad_scale,
                                    gn.color[1] * rad_scale,
                                    gn.color[2] * rad_scale,
                                ));
                                hit_gi = true;
                            }
                        }
                        break;
                    }
                    gt += gd.max(0.06);
                    if gt > 5.0 {
                        break;
                    }
                }
                if !hit_gi {
                    let s_ibl = sample_sky_ibl(gdir, &sky, [bg[0], bg[1], bg[2]]);
                    gi_acc = gi_acc.add(s_ibl.mul(0.28));
                }
            }
            let gi_avg = gi_acc.mul((1.0 / active_rays.max(1) as f32) * gi_strength * 1.15 * (1.0 - metal * 0.75));
            col = col.add(V3::new(albedo.x * gi_avg.x, albedo.y * gi_avg.y, albedo.z * gi_avg.z));
            // Add soft proximity radiance bounce from emissive scene spheres/objects
            for (ei, en) in nodes.iter().enumerate() {
                if ei == hit_idx || en.is_csg_consumed || en.mat.emissive <= 0.15 {
                    continue;
                }
                let to_e = en.pos.sub(hit_pos);
                let dist = to_e.len().max(0.12);
                if dist < 4.5 {
                    let edir = to_e.mul(1.0 / dist);
                    let wrap = (n.dot(edir) * 0.5 + 0.5).max(0.0).powf(1.2);
                    if wrap > 0.02 {
                        let atten = en.mat.emissive * gi_strength * 0.85 / (1.0 + 1.35 * dist * dist);
                        col = col.add(V3::new(
                            albedo.x * en.color[0] * atten * wrap,
                            albedo.y * en.color[1] * atten * wrap,
                            albedo.z * en.color[2] * atten * wrap,
                        ));
                    }
                }
            }
        }

        // Specular IBL + 1-bounce deterministic reflection
        let ndv = n.dot(v).max(0.0);
        let f0 = 0.04 * (1.0 - metal) + 0.96 * metal;
        let fresnel = f0 + (1.0 - f0) * (1.0 - ndv).clamp(0.0, 1.0).powi(5);
        let refl_strength = (fresnel * (1.0 - rough * 0.78)).clamp(0.0, 0.92);

        if allow_bounce && (metal > 0.25 || rough < 0.42 || node.mat.transmission > 0.01) {
            let mut refl_col = ibl_spec;
            let b_ro = hit_pos.add(n.mul(0.016));
            let mut bt = 0.02f32;
            for _ in 0..refl_steps {
                let bp = b_ro.add(refl_dir.mul(bt));
                let (bd, bi) = map_scene(bp, &nodes, &ico);
                if bd < 0.002 {
                    if let Some(bidx) = bi {
                        let bn = &nodes[bidx];
                        let bnorm = calc_normal(bp, &nodes, &ico);
                        let bl = V3::new(0.4, 0.75, 0.5).norm();
                        let bdiff = bnorm.dot(bl).max(0.18);
                        refl_col = V3::new(bn.color[0], bn.color[1], bn.color[2])
                            .mul(bdiff * 0.9 + bn.mat.emissive * 0.9);
                    }
                    break;
                }
                bt += bd.max(0.01);
                if bt > 14.0 {
                    break;
                }
            }
            let tint = V3::new(
                1.0 - metal + albedo.x * metal,
                1.0 - metal + albedo.y * metal,
                1.0 - metal + albedo.z * metal,
            );
            col = col.add(V3::new(
                refl_col.x * tint.x * refl_strength,
                refl_col.y * tint.y * refl_strength,
                refl_col.z * tint.z * refl_strength,
            ));

            // Fresnel glass refraction (transmission > 0.01)
            let trans = node.mat.transmission.clamp(0.0, 1.0);
            if trans > 0.01 {
                let ior = node.mat.ior.clamp(1.05, 2.5);
                if let Some(refr_dir) = rd.refract(n, 1.0 / ior) {
                    let mut bg_col = sample_sky_ibl(refr_dir, &sky, [bg[0], bg[1], bg[2]]);
                    let r_ro = hit_pos.sub(n.mul(0.03));
                    let mut rt = 0.05f32;
                    for _ in 0..refr_steps {
                        let rp = r_ro.add(refr_dir.mul(rt));
                        let (rdst, ri) = map_scene(rp, &nodes, &ico);
                        if rdst < 0.004 {
                            if let Some(ridx) = ri {
                                if ridx != hit_idx {
                                    let rn = &nodes[ridx];
                                    let rnorm = calc_normal(rp, &nodes, &ico);
                                    bg_col = V3::new(rn.color[0], rn.color[1], rn.color[2])
                                        .mul(rnorm.dot(V3::new(0.4, 0.7, 0.5).norm()).max(0.25));
                                    break;
                                }
                            }
                        }
                        rt += rdst.abs().max(0.03);
                        if rt > 12.0 {
                            break;
                        }
                    }
                    let glass_tint = V3::new(
                        albedo.x * 0.55 + 0.45,
                        albedo.y * 0.55 + 0.45,
                        albedo.z * 0.55 + 0.45,
                    );
                    let refr_col = V3::new(bg_col.x * glass_tint.x, bg_col.y * glass_tint.y, bg_col.z * glass_tint.z);
                    let mix_t = trans * (1.0 - fresnel * 0.75);
                    col = col.mul(1.0 - mix_t).add(refr_col.mul(mix_t));
                }
            }
        } else {
            col = col.add(ibl_spec.mul(refl_strength * 0.35));
        }

        (col, n)
    };

    let rows: Vec<_> = (0..h)
        .into_par_iter()
        .map(|py| {
            let mut row_hdr = vec![[0.0f32; 3]; w];
            let mut row_depth = vec![0.0f32; w];
            let mut row_norm = vec![0u8; w * 3];
            let mut row_mask = vec![0u32; w];

            let uv_y = 1.0 - ((py as f32 + 0.5) / h as f32) * 2.0;
            for px in 0..w {
                let uv_x = (((px as f32 + 0.5) / w as f32) * 2.0 - 1.0) * aspect;
                let rd = forward
                    .mul(focal)
                    .add(right.mul(uv_x))
                    .add(up.mul(uv_y))
                    .norm();

                let mut t = 0.0f32;
                let mut hit: Option<(V3, usize)> = None;
                for _ in 0..march_steps {
                    let wp = ro.add(rd.mul(t));
                    let (d, ni) = map_scene(wp, &nodes, &ico);
                    let hit_eps = 0.0008 + 0.0005 * t;
                    if d < hit_eps {
                        if let Some(idx) = ni {
                            hit = Some((wp, idx));
                        }
                        break;
                    }
                    t += d.max(0.0035);
                    if t > t_max {
                        break;
                    }
                }

                if let Some((hp, hidx)) = hit {
                    let (mut col, nrm) = shade_surface(hp, hidx, rd, true);
                    // Smooth distance fog into sky so ground planes blend seamlessly to horizon
                    let (fog_s, fog_e) = if matches!(sky.as_str(), "daylight" | "stadium" | "meadow") {
                        (3.6, 11.5)
                    } else {
                        (5.5, 22.0)
                    };
                    let fog_t = smoothstep_f(fog_s, fog_e, t);
                    let sky_c = sample_sky_ibl(rd, &sky, [bg[0], bg[1], bg[2]]);
                    col = col.mul(1.0 - fog_t).add(sky_c.mul(fog_t));

                    row_hdr[px] = col.to_arr();
                    row_depth[px] = (1.0 - (t / t_max).clamp(0.0, 1.0)).clamp(0.01, 1.0);
                    let ni = px * 3;
                    row_norm[ni] = ((nrm.x * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    row_norm[ni + 1] = ((nrm.y * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    row_norm[ni + 2] = ((nrm.z * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
                    row_mask[px] = nodes[hidx].mask_id;
                } else {
                    let sky_c = sample_sky_ibl(rd, &sky, [bg[0], bg[1], bg[2]]);
                    row_hdr[px] = sky_c.to_arr();
                    row_depth[px] = 0.0;
                    let ni = px * 3;
                    row_norm[ni] = 128;
                    row_norm[ni + 1] = 128;
                    row_norm[ni + 2] = 255;
                    row_mask[px] = 0;
                }
            }
            (row_hdr, row_depth, row_norm, row_mask)
        })
        .collect();

    let mut hdr_rgb = Vec::with_capacity(total);
    let mut depth = Vec::with_capacity(total);
    let mut normals = Vec::with_capacity(total * 3);
    let mut masks = Vec::with_capacity(total);
    let mut node_pixel_counts = vec![0u32; scene.nodes.len()];
    for (rh, rd, rn, rm) in rows {
        hdr_rgb.extend_from_slice(&rh);
        depth.extend_from_slice(&rd);
        normals.extend_from_slice(&rn);
        for &m in &rm {
            if m > 0 && (m as usize) <= node_pixel_counts.len() {
                node_pixel_counts[(m - 1) as usize] += 1;
            }
        }
        masks.extend_from_slice(&rm);
    }

    // Fast deterministic distance-gated DSLR bokeh for outdoor daylight/stadium scenes
    // Keeps the hero object & foreground grass 100% razor sharp while softening far turf smoothly.
    if matches!(sky.as_str(), "daylight" | "stadium" | "meadow") && w >= 64 && h >= 64 {
        let focal_dist = ro.sub(look).len().max(0.5);
        let focal_d_norm = (1.0 - (focal_dist / t_max).clamp(0.0, 1.0)).clamp(0.01, 1.0);
        let far_thresh = (focal_d_norm - 0.022).max(0.05);
        let max_rad = ((w.min(h) as f32) * 0.022).round().clamp(5.0, 17.0) as isize;
        let blur_h: Vec<[f32; 3]> = (0..h)
            .into_par_iter()
            .flat_map(|py| {
                let mut row = vec![[0.0f32; 3]; w];
                for px in 0..w {
                    let idx = py * w + px;
                    let dp = depth[idx];
                    if dp >= far_thresh || dp <= 0.0 {
                        row[px] = hdr_rgb[idx];
                        continue;
                    }
                    let coc = smoothstep_f(far_thresh, (far_thresh - 0.16).max(0.01), dp);
                    let rad = (coc * max_rad as f32).round() as isize;
                    if rad <= 0 {
                        row[px] = hdr_rgb[idx];
                        continue;
                    }
                    let (mut sr, mut sg, mut sb, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    let step = (rad / 4).max(1);
                    let mut ox = -rad;
                    while ox <= rad {
                        let sx = (px as isize + ox).clamp(0, w as isize - 1) as usize;
                        let sidx = py * w + sx;
                        if depth[sidx] < far_thresh {
                            let c = hdr_rgb[sidx];
                            sr += c[0];
                            sg += c[1];
                            sb += c[2];
                            sw += 1.0;
                        }
                        ox += step;
                    }
                    if sw > 0.0 {
                        row[px] = [sr / sw, sg / sw, sb / sw];
                    } else {
                        row[px] = hdr_rgb[idx];
                    }
                }
                row
            })
            .collect();
        let blur_v: Vec<[f32; 3]> = (0..h)
            .into_par_iter()
            .flat_map(|py| {
                let mut row = vec![[0.0f32; 3]; w];
                for px in 0..w {
                    let idx = py * w + px;
                    let dp = depth[idx];
                    if dp >= far_thresh || dp <= 0.0 {
                        row[px] = hdr_rgb[idx];
                        continue;
                    }
                    let coc = smoothstep_f(far_thresh, (far_thresh - 0.16).max(0.01), dp);
                    let rad = (coc * max_rad as f32).round() as isize;
                    if rad <= 0 {
                        row[px] = blur_h[idx];
                        continue;
                    }
                    let (mut sr, mut sg, mut sb, mut sw) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
                    let step = (rad / 4).max(1);
                    let mut oy = -rad;
                    while oy <= rad {
                        let sy = (py as isize + oy).clamp(0, h as isize - 1) as usize;
                        let sidx = sy * w + px;
                        if depth[sidx] < far_thresh {
                            let c = blur_h[sidx];
                            sr += c[0];
                            sg += c[1];
                            sb += c[2];
                            sw += 1.0;
                        }
                        oy += step;
                    }
                    if sw > 0.0 {
                        row[px] = [sr / sw, sg / sw, sb / sw];
                    } else {
                        row[px] = blur_h[idx];
                    }
                }
                row
            })
            .collect();
        hdr_rgb = blur_v;
    }

    // Apply Vignette + Film Grain + Cinema HDR Post-FX (default ACES in 3D mode if unspecified)
    let mut post_meta = scene.meta.clone();
    if post_meta.tonemap.trim().eq_ignore_ascii_case("none") {
        post_meta.tonemap = "aces".to_string();
    }
    postfx::apply_cinema_postfx(&mut hdr_rgb, &depth, w, h, &post_meta);

    let vig_amt = scene.meta.vignette.clamp(0.0, 1.0);
    let mut rgba = Vec::with_capacity(total * 4);
    for py in 0..h {
        let ny = 1.0 - (py as f32 + 0.5) / h as f32 * 2.0;
        for px in 0..w {
            let idx = py * w + px;
            let mut c = hdr_rgb[idx];
            if vig_amt > 0.001 {
                let nx = (px as f32 + 0.5) / w as f32 * 2.0 - 1.0;
                let d = (nx * nx + ny * ny).sqrt();
                let vig = 1.0 - (d * 0.65).clamp(0.0, 1.0).powf(1.8) * vig_amt;
                c[0] *= vig;
                c[1] *= vig;
                c[2] *= vig;
            }
            rgba.push((c[0].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba.push((c[1].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba.push((c[2].clamp(0.0, 1.0) * 255.0 + 0.5) as u8);
            rgba.push(255);
        }
    }

    let render_ms = start.elapsed().as_secs_f64() * 1000.0;
    Ok(RenderOutput {
        width,
        height,
        rgba,
        depth,
        normals,
        masks,
        backend_used: "rust-raymarch3d".to_string(),
        render_ms,
        warnings: Vec::new(),
        node_pixel_counts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raymarch3d_degenerate_cameras_and_tiny_dims() {
        let mut sc = SceneGraph::default();
        sc.meta.mode = "3d".to_string();
        sc.camera = Some(Camera3D {
            pos: [0.0, 2.5, 0.0],
            look_at: [0.0, 0.0, 0.0], // straight down — previously collapsed right=(0,0,0)!
            fov_deg: 45.0,
        });
        let out_top = render_3d(&sc, 32, 16).expect("top-down ok");
        assert_eq!(out_top.rgba.len(), 32 * 16 * 4);

        sc.camera = Some(Camera3D {
            pos: [0.0, 1.0, 1.0],
            look_at: [0.0, 1.0, 1.0], // ro == look_at
            fov_deg: 45.0,
        });
        let out_same = render_3d(&sc, 16, 16).expect("degenerate cam ok");
        assert_eq!(out_same.rgba.len(), 16 * 16 * 4);
    }
}
