//! 2.5D shading (SDF normals, multi-light Blinn-Phong + rim, glow, post-process).

use crate::color::parse_color;
use crate::coords::Vec2;
use crate::ir::SceneGraph;
use crate::layout::ResolvedNode;
use crate::primitives::hash21;

#[derive(Debug, Clone, Copy)]
pub struct ResolvedLight {
    pub pos: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
    pub radius: f32,
    pub directional: bool,
}

pub fn resolve_lights(scene: &SceneGraph) -> Vec<ResolvedLight> {
    if scene.lights.is_empty() {
        return vec![ResolvedLight {
            pos: [0.35, 0.55, 0.9],
            color: [1.0, 0.98, 0.95],
            intensity: 0.95,
            radius: 1.5,
            directional: true,
        }];
    }
    scene
        .lights
        .iter()
        .map(|l| {
            let c = crate::layout::resolve_color(Some(&l.color), &scene.palette, [1.0, 1.0, 1.0, 1.0]);
            let lx = if l.x.is_finite() { l.x } else { 0.35 };
            let ly = if l.y.is_finite() { l.y } else { 0.55 };
            let lz = if l.z.is_finite() { l.z.max(0.05) } else { 0.9 };
            let intensity = if l.intensity.is_finite() { l.intensity.clamp(0.0, 4.0) } else { 1.0 };
            let radius = if l.radius.is_finite() { l.radius.max(0.1) } else { 1.2 };
            ResolvedLight {
                pos: [lx, ly, lz],
                color: [c[0], c[1], c[2]],
                intensity,
                radius,
                directional: l.kind == "directional",
            }
        })
        .collect()
}

pub fn resolve_background(scene: &SceneGraph) -> [f32; 4] {
    parse_color(&scene.meta.background).unwrap_or([0.043, 0.063, 0.125, 1.0])
}

#[inline]
pub fn node_gradient_color(node: &ResolvedNode, wp: Vec2) -> [f32; 4] {
    if !node.has_fill2 {
        return node.fill;
    }
    let (s, c) = node.grad_angle_rad.sin_cos();
    let t = ((wp.x * c + wp.y * s) * 0.5 + 0.5).clamp(0.0, 1.0);
    [
        node.fill[0] + (node.fill2[0] - node.fill[0]) * t,
        node.fill[1] + (node.fill2[1] - node.fill[1]) * t,
        node.fill[2] + (node.fill2[2] - node.fill[2]) * t,
        node.fill[3] + (node.fill2[3] - node.fill[3]) * t,
    ]
}

#[inline]
pub fn blend_rgb(dst: [f32; 3], src: [f32; 3], a: f32, mode: u8) -> [f32; 3] {
    let alpha = a.clamp(0.0, 1.0);
    if alpha <= 0.0001 {
        return dst;
    }
    let mut out = [0.0f32; 3];
    for c in 0..3 {
        let d = dst[c].max(0.0);
        let s = src[c].max(0.0);
        let blended = match mode {
            1 => d * s.clamp(0.0, 1.0), // multiply
            2 => 1.0 - (1.0 - d.clamp(0.0, 1.0)) * (1.0 - s.clamp(0.0, 1.0)), // screen
            3 => {
                // overlay
                let dc = d.clamp(0.0, 1.0);
                let sc = s.clamp(0.0, 1.0);
                if dc < 0.5 { 2.0 * dc * sc } else { 1.0 - 2.0 * (1.0 - dc) * (1.0 - sc) }
            }
            4 => d + s, // add (HDR-preserving)
            5 => {
                // soft_light (Pegtop formula)
                let dc = d.clamp(0.0, 1.0);
                let sc = s.clamp(0.0, 1.0);
                (1.0 - 2.0 * sc) * dc * dc + 2.0 * sc * dc
            }
            _ => s, // normal
        };
        out[c] = d + (blended - d) * alpha;
    }
    out
}

#[inline]
pub fn shade_25d(
    base: [f32; 3],
    normal: [f32; 3],
    wp: Vec2,
    node: &ResolvedNode,
    lights: &[ResolvedLight],
    ambient: f32,
) -> [f32; 3] {
    shade_25d_hdr(base, normal, wp, node, lights, ambient, 0.0, false)
}

#[inline]
pub fn shade_25d_hdr(
    base: [f32; 3],
    normal: [f32; 3],
    wp: Vec2,
    node: &ResolvedNode,
    lights: &[ResolvedLight],
    ambient: f32,
    rough_delta: f32,
    allow_hdr: bool,
) -> [f32; 3] {
    let mat = &node.material;
    if mat.elevation <= 0.001 && mat.emissive <= 0.001 {
        return base;
    }
    let rough = (mat.roughness + rough_delta).clamp(0.05, 1.0);
    let metal = mat.metallic.clamp(0.0, 1.0);
    let spec_pow = (2.0 / (rough * rough) - 1.5).clamp(4.0, 96.0);

    let mut r = base[0] * ambient;
    let mut g = base[1] * ambient;
    let mut b = base[2] * ambient;

    let nx = normal[0];
    let ny = normal[1];
    let nz = normal[2];

    for l in lights {
        let (lx, ly, lz, atten) = if l.directional {
            let len = (l.pos[0] * l.pos[0] + l.pos[1] * l.pos[1] + l.pos[2] * l.pos[2]).sqrt().max(1e-5);
            (l.pos[0] / len, l.pos[1] / len, l.pos[2] / len, 1.0)
        } else {
            let dx = l.pos[0] - wp.x;
            let dy = l.pos[1] - wp.y;
            let dz = l.pos[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(1e-5);
            let a = (1.0 / (1.0 + (dist / l.radius).powi(2))).clamp(0.0, 1.0);
            (dx / dist, dy / dist, dz / dist, a)
        };
        let ndl = (nx * lx + ny * ly + nz * lz).max(0.0);
        // Half-vector with view = (0, 0, 1)
        let hx = lx;
        let hy = ly;
        let hz = lz + 1.0;
        let hlen = (hx * hx + hy * hy + hz * hz).sqrt().max(1e-5);
        let ndh = ((nx * hx + ny * hy + nz * hz) / hlen).max(0.0);
        let spec_strength = (0.18 + 0.65 * metal) * (1.0 - rough * 0.65);
        let spec = ndh.powf(spec_pow) * spec_strength;
        let energy = l.intensity * atten;

        let diff_scale = 1.0 - 0.55 * metal;
        r += (base[0] * ndl * diff_scale + (base[0] * metal + (1.0 - metal)) * spec) * l.color[0] * energy;
        g += (base[1] * ndl * diff_scale + (base[1] * metal + (1.0 - metal)) * spec) * l.color[1] * energy;
        b += (base[2] * ndl * diff_scale + (base[2] * metal + (1.0 - metal)) * spec) * l.color[2] * energy;
    }

    // Subtle rim highlight on beveled edges
    let rim = (1.0 - nz.max(0.0)).powf(2.4) * 0.22 * mat.elevation.min(1.0);
    r += base[0] * rim + base[0] * mat.emissive * 0.65;
    g += base[1] * rim + base[1] * mat.emissive * 0.65;
    b += base[2] * rim + base[2] * mat.emissive * 0.65;

    let cap = if allow_hdr { 4.0 } else { 1.0 };
    [r.clamp(0.0, cap), g.clamp(0.0, cap), b.clamp(0.0, cap)]
}

#[inline]
pub fn apply_post_process(
    mut rgb: [f32; 3],
    wp: Vec2,
    aspect: f32,
    vignette: f32,
    grain: f32,
    seed: u64,
) -> [f32; 3] {
    let vig_amt = if vignette.is_finite() { vignette.clamp(0.0, 1.0) } else { 0.0 };
    if vig_amt > 0.001 {
        let nx = wp.x / aspect.max(1e-4);
        let ny = wp.y;
        let d = (nx * nx + ny * ny).sqrt();
        let vig = 1.0 - (d * 0.68).clamp(0.0, 1.0).powf(1.8) * vig_amt;
        rgb[0] *= vig;
        rgb[1] *= vig;
        rgb[2] *= vig;
    }
    let grain_amt = if grain.is_finite() { grain.clamp(0.0, 0.25) } else { 0.0 };
    if grain_amt > 0.001 {
        let g = (hash21(wp.x * 512.0, wp.y * 512.0, seed as f32) - 0.5) * grain_amt;
        rgb[0] = (rgb[0] + g).clamp(0.0, 1.0);
        rgb[1] = (rgb[1] + g).clamp(0.0, 1.0);
        rgb[2] = (rgb[2] + g).clamp(0.0, 1.0);
    }
    rgb
}
