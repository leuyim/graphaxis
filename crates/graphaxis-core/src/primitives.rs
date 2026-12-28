//! Analytical SDFs, CSG operations, quadratic Bézier, 2D Gaussians, and seeded fBM noise.

use crate::coords::Vec2;
use crate::layout::ResolvedNode;

#[inline]
fn pcg_u32(mut v: u32) -> u32 {
    v = v.wrapping_mul(747796405u32).wrapping_add(2891336453u32);
    let shift = (v >> 28) + 4;
    let word = ((v >> shift) ^ v).wrapping_mul(277803737u32);
    (word >> 22) ^ word
}

#[inline]
pub fn hash21(x: f32, y: f32, seed: f32) -> f32 {
    if !x.is_finite() || !y.is_finite() || !seed.is_finite() {
        return 0.0;
    }
    let xi = x.floor() as i32 as u32;
    let yi = y.floor() as i32 as u32;
    let si = seed.floor() as i32 as u32;
    let h = pcg_u32(xi ^ pcg_u32(yi.wrapping_add(pcg_u32(si))));
    (h & 0x00FF_FFFFu32) as f32 / 16777216.0
}

#[inline]
pub fn hash11(x: f32, seed: f32) -> f32 {
    if !x.is_finite() || !seed.is_finite() {
        return 0.0;
    }
    let xi = x.floor() as i32 as u32;
    let si = seed.floor() as i32 as u32;
    let h = pcg_u32(xi.wrapping_add(pcg_u32(si)));
    (h & 0x00FF_FFFFu32) as f32 / 16777216.0
}

#[inline]
pub fn value_noise1d(x: f32, seed: f32) -> f32 {
    let i = x.floor();
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash11(i, seed);
    let b = hash11(i + 1.0, seed);
    a + (b - a) * u
}

#[inline]
pub fn value_noise2d(x: f32, y: f32, seed: f32) -> f32 {
    let ix = x.floor();
    let iy = y.floor();
    let fx = x - ix;
    let fy = y - iy;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let a = hash21(ix, iy, seed);
    let b = hash21(ix + 1.0, iy, seed);
    let c = hash21(ix, iy + 1.0, seed);
    let d = hash21(ix + 1.0, iy + 1.0, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
}

#[inline]
pub fn fbm1d(x: f32, octaves: u32, seed: f32, ridge: bool) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for _ in 0..octaves.clamp(1, 7) {
        let mut v = value_noise1d(x * freq, seed);
        if ridge {
            v = 1.0 - (v * 2.0 - 1.0).abs();
            v = v * v;
        }
        sum += v * amp;
        norm += amp;
        freq *= 2.03;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

#[inline]
pub fn fbm2d(x: f32, y: f32, octaves: u32, seed: f32) -> f32 {
    let mut sum = 0.0f32;
    let mut amp = 0.5f32;
    let mut freq = 1.0f32;
    let mut norm = 0.0f32;
    for _ in 0..octaves.clamp(1, 6) {
        sum += value_noise2d(x * freq, y * freq, seed) * amp;
        norm += amp;
        freq *= 2.02;
        amp *= 0.5;
    }
    if norm > 0.0 { sum / norm } else { 0.0 }
}

#[inline]
pub fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if k <= 1e-6 {
        return a.min(b);
    }
    let h = (k - (a - b).abs()).max(0.0) / k;
    a.min(b) - h * h * k * 0.25
}

#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let d = (e1 - e0).max(1e-6);
    let t = ((x - e0) / d).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn apply_domain_ops(mut p: Vec2, node: &ResolvedNode) -> Vec2 {
    if node.repeat_x > 1e-4 {
        let r = node.repeat_x;
        p.x = (p.x + 0.5 * r).rem_euclid(r) - 0.5 * r;
    }
    if node.repeat_y > 1e-4 {
        let r = node.repeat_y;
        p.y = (p.y + 0.5 * r).rem_euclid(r) - 0.5 * r;
    }
    p
}

#[inline]
pub fn world_to_local(node: &ResolvedNode, wp: Vec2) -> Vec2 {
    let mp = if node.mirror_x { Vec2::new(wp.x.abs(), wp.y) } else { wp };
    apply_domain_ops(node.inv_world.apply(mp), node)
}

#[inline]
fn sd_box(p: Vec2, bx: f32, by: f32) -> f32 {
    let dx = p.x.abs() - bx;
    let dy = p.y.abs() - by;
    let out = Vec2::new(dx.max(0.0), dy.max(0.0)).length();
    let inside = dx.max(dy).min(0.0);
    out + inside
}

#[inline]
fn sd_capsule(p: Vec2, ax: f32, ay: f32, bx: f32, by: f32, r: f32) -> f32 {
    let pax = p.x - ax;
    let pay = p.y - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = (bax * bax + bay * bay).max(1e-6);
    let h = ((pax * bax + pay * bay) / denom).clamp(0.0, 1.0);
    let dx = pax - bax * h;
    let dy = pay - bay * h;
    (dx * dx + dy * dy).sqrt() - r
}

#[inline]
fn sd_ellipse(p: Vec2, rx: f32, ry: f32) -> f32 {
    let rx = rx.max(1e-4);
    let ry = ry.max(1e-4);
    let qx = p.x / rx;
    let qy = p.y / ry;
    let k0 = (qx * qx + qy * qy).sqrt();
    let q2x = p.x / (rx * rx);
    let q2y = p.y / (ry * ry);
    let k1 = (q2x * q2x + q2y * q2y).sqrt().max(1e-6);
    k0 * (k0 - 1.0) / k1
}

#[inline]
fn sd_star(p: Vec2, r: f32, inner: f32, points: f32) -> f32 {
    let r = r.max(1e-4);
    let inner = inner.clamp(0.05, 0.99);
    let n = points.clamp(3.0, 24.0);
    let an = std::f32::consts::PI / n;
    let mut ang = p.y.atan2(p.x);
    ang = (ang + an).rem_euclid(2.0 * an) - an;
    let rad = p.length();
    let px = rad * ang.cos();
    let py = rad * ang.sin().abs();

    let ax = r;
    let ay = 0.0;
    let bx = r * inner * an.cos();
    let by = r * inner * an.sin();

    // Distance to segment a-b + winding sign
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let h = ((apx * abx + apy * aby) / (abx * abx + aby * aby).max(1e-6)).clamp(0.0, 1.0);
    let dx = apx - abx * h;
    let dy = apy - aby * h;
    let dist = (dx * dx + dy * dy).sqrt();
    let cross = abx * apy - aby * apx;
    if cross < 0.0 { dist } else { -dist }
}

#[inline]
fn sd_polygon(p: Vec2, verts: &[[f32; 2]]) -> f32 {
    let n = verts.len();
    if n < 3 {
        return 1e5;
    }
    let mut d = {
        let dx = p.x - verts[0][0];
        let dy = p.y - verts[0][1];
        dx * dx + dy * dy
    };
    let mut s = 1.0f32;
    let mut j = n - 1;
    for i in 0..n {
        let ex = verts[j][0] - verts[i][0];
        let ey = verts[j][1] - verts[i][1];
        let wx = p.x - verts[i][0];
        let wy = p.y - verts[i][1];
        let denom = (ex * ex + ey * ey).max(1e-8);
        let t = ((wx * ex + wy * ey) / denom).clamp(0.0, 1.0);
        let bx = wx - ex * t;
        let by = wy - ey * t;
        d = d.min(bx * bx + by * by);
        let c1 = p.y >= verts[i][1];
        let c2 = p.y < verts[j][1];
        let c3 = ex * wy > ey * wx;
        if (c1 && c2 && c3) || (!c1 && !c2 && !c3) {
            s = -s;
        }
        j = i;
    }
    s * d.sqrt()
}

/// Piecewise-sampled quadratic Bézier distance (matches WGSL + NumPy identically).
#[inline]
fn sd_bezier_quad(p: Vec2, ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, width: f32) -> f32 {
    const SEGMENTS: usize = 16;
    let mut min_d = 1e6f32;
    let mut px = ax;
    let mut py = ay;
    for i in 1..=SEGMENTS {
        let t = i as f32 / SEGMENTS as f32;
        let u = 1.0 - t;
        let nx = u * u * ax + 2.0 * u * t * bx + t * t * cx;
        let ny = u * u * ay + 2.0 * u * t * by + t * t * cy;
        let d = sd_capsule(p, px, py, nx, ny, 0.0);
        if d < min_d {
            min_d = d;
        }
        px = nx;
        py = ny;
    }
    min_d - width * 0.5
}

#[inline]
fn sd_ring(p: Vec2, r: f32, half_thick: f32) -> f32 {
    (p.length() - r).abs() - half_thick
}

#[inline]
fn sd_arc(p: Vec2, ra: f32, rb: f32, c_rot: f32, s_rot: f32, sc_x: f32, sc_y: f32) -> f32 {
    let qx = (p.x * c_rot + p.y * s_rot).abs();
    let qy = -p.x * s_rot + p.y * c_rot;
    if sc_y * qx > sc_x * qy {
        let dx = qx - ra * sc_x;
        let dy = qy - ra * sc_y;
        (dx * dx + dy * dy).sqrt() - rb
    } else {
        ((qx * qx + qy * qy).sqrt() - ra).abs() - rb
    }
}

/// Returns signed distance in world-scaled Cartesian units (`< 0` inside).
/// Returns `None` for non-SDF primitives (`bg_grad`, `gaussian2d`, `noise_field`, `text`).
pub fn eval_sdf_world(node: &ResolvedNode, wp: Vec2) -> Option<f32> {
    let lp = world_to_local(node, wp);
    let d_local = match node.kind.as_str() {
        "sdf_circle" => lp.length() - node.p[0],
        "sdf_ring" => sd_ring(lp, node.p[0], node.p[1]),
        "sdf_arc" => sd_arc(lp, node.p[0], node.p[1], node.p[2], node.p[3], node.p[4], node.p[5]),
        "sdf_box" => sd_box(lp, node.p[0], node.p[1]),
        "sdf_rbox" => {
            let r = node.p[2].min(node.p[0]).min(node.p[1]);
            sd_box(lp, (node.p[0] - r).max(0.0), (node.p[1] - r).max(0.0)) - r
        }
        "sdf_capsule" => sd_capsule(lp, node.p[0], node.p[1], node.p[2], node.p[3], node.p[4]),
        "sdf_ellipse" => sd_ellipse(lp, node.p[0], node.p[1]),
        "sdf_star" => sd_star(lp, node.p[0], node.p[1], node.p[2]),
        "sdf_polygon" => sd_polygon(lp, &node.poly_verts),
        "bezier" => sd_bezier_quad(
            lp, node.p[0], node.p[1], node.p[2], node.p[3], node.p[4], node.p[5], node.p[6],
        ),
        "fbm_ridge" => {
            let base_y = node.p[0];
            let amp = node.p[1];
            let freq = node.p[2];
            let octaves = node.p[3] as u32;
            let seed = node.p[4];
            let ridge = node.p[5] > 0.5;
            let bottom_y = node.p[6];
            let h = base_y + (fbm1d(lp.x * freq + seed * 0.13, octaves, seed, ridge) - 0.5) * 2.0 * amp;
            let d_top = lp.y - h;
            let d_bot = bottom_y - lp.y;
            d_top.max(d_bot)
        }
        _ => return None,
    };
    Some(d_local * node.scale_est)
}

#[inline]
pub fn eval_gaussian2d(node: &ResolvedNode, wp: Vec2) -> f32 {
    let lp = world_to_local(node, wp);
    let sx = node.p[0].max(1e-3);
    let sy = node.p[1].max(1e-3);
    let (s, c) = node.p[2].sin_cos();
    let rx = lp.x * c + lp.y * s;
    let ry = -lp.x * s + lp.y * c;
    let e = -0.5 * ((rx * rx) / (sx * sx) + (ry * ry) / (sy * sy));
    if !e.is_finite() || e < -12.0 {
        return 0.0;
    }
    (node.p[3] * e.exp()).clamp(0.0, 1.0)
}

#[inline]
pub fn eval_noise_field(node: &ResolvedNode, wp: Vec2) -> f32 {
    if wp.y < node.p[6] || wp.y > node.p[7] {
        return 0.0;
    }
    let lp = world_to_local(node, wp);
    let freq = node.p[0];
    let octaves = node.p[1] as u32;
    let seed = node.p[2];
    let thresh = node.p[3];
    let scale_alpha = node.p[4];
    let mode = node.p[5] as u32;
    let v = match mode {
        1 => {
            // water ripple
            let n = fbm2d(lp.x * freq, lp.y * freq * 3.0, octaves, seed);
            let wave = ((lp.y * freq * 9.0 + n * 4.0).sin() * 0.5 + 0.5).powf(2.0);
            smoothstep(thresh - 0.15, thresh + 0.25, wave) * scale_alpha
        }
        2 => {
            // subtle grain
            hash21(lp.x * freq * 120.0, lp.y * freq * 120.0, seed) * scale_alpha
        }
        _ => {
            // soft mist / cloud field
            let n = fbm2d(lp.x * freq, lp.y * freq, octaves, seed);
            smoothstep(thresh - 0.18, thresh + 0.22, n) * scale_alpha
        }
    };
    v.clamp(0.0, 1.0)
}

/// Evaluates procedural PBR surface modulation: returns `(albedo_mul, rough_delta, height)`.
#[inline]
pub fn eval_procedural_surface(tex_id: u8, lp: Vec2, scale: f32, seed: f32) -> (f32, f32, f32) {
    let s = scale.max(0.5);
    let x = lp.x * s;
    let y = lp.y * s;
    match tex_id {
        1 => {
            // Leather: pebbled cellular relief
            let ix = x.floor();
            let iy = y.floor();
            let fx = x - ix;
            let fy = y - iy;
            let mut min_d = 2.0f32;
            for oy in -1..=1 {
                for ox in -1..=1 {
                    let cx = ix + ox as f32;
                    let cy = iy + oy as f32;
                    let jx = hash21(cx, cy, seed) * 0.72 + 0.14;
                    let jy = hash21(cx + 19.3, cy + 7.1, seed) * 0.72 + 0.14;
                    let dx = ox as f32 + jx - fx;
                    let dy = oy as f32 + jy - fy;
                    let d = (dx * dx + dy * dy).sqrt();
                    if d < min_d {
                        min_d = d;
                    }
                }
            }
            let grain = fbm2d(x * 2.2, y * 2.2, 2, seed + 3.0) * 0.15;
            let h = (1.0 - min_d.clamp(0.0, 1.0)).powf(0.65) + grain;
            (0.86 + h * 0.22, (0.5 - h) * 0.18, h)
        }
        2 => {
            // Brushed metal: anisotropic horizontal streaks
            let streak = fbm2d(x * 0.35, y * 14.0, 3, seed);
            let micro = hash21(x * 2.0, y * 26.0, seed) * 0.18;
            let h = streak * 0.8 + micro;
            (0.88 + h * 0.24, (0.5 - h) * 0.22, h)
        }
        3 => {
            // Marble: domain-warped FBM veins
            let warp = fbm2d(x * 0.65, y * 0.65, 4, seed) * 3.2;
            let vein = ((x * 1.15 + y * 0.55 + warp).sin() * 0.5 + 0.5).powf(0.45);
            let h = vein;
            (0.76 + vein * 0.30, (1.0 - vein) * 0.14, h)
        }
        4 => {
            // Carbon fiber: diagonal twill weave
            let u = (x + y * 0.12).fract().abs();
            let v = (y - x * 0.12).fract().abs();
            let checker = ((x.floor() as i32 + y.floor() as i32) & 1) == 0;
            let h = if checker {
                (u * std::f32::consts::PI).sin().clamp(0.0, 1.0)
            } else {
                (v * std::f32::consts::PI).sin().clamp(0.0, 1.0)
            };
            (0.78 + h * 0.32, (0.5 - h) * 0.24, h)
        }
        5 => {
            // Water: multi-frequency caustic ripples
            let w1 = fbm2d(x * 0.85, y * 0.85, 3, seed);
            let w2 = ((x * 2.2 + w1 * 4.5).sin() * (y * 2.0 - w1 * 3.8).cos()) * 0.5 + 0.5;
            let h = w1 * 0.55 + w2 * 0.45;
            (0.88 + h * 0.26, -0.10 * h, h)
        }
        6 => {
            // Wood: concentric warped rings
            let warp = fbm2d(x * 0.45, y * 0.18, 3, seed) * 2.4;
            let rings = ((x * 1.8 + warp) * std::f32::consts::PI).sin() * 0.5 + 0.5;
            let h = rings;
            (0.72 + rings * 0.36, (0.5 - rings) * 0.16, h)
        }
        7 => {
            // Fabric: crosshatch linen weave
            let wx = (x * std::f32::consts::PI * 2.0).sin() * 0.5 + 0.5;
            let wy = (y * std::f32::consts::PI * 2.0).sin() * 0.5 + 0.5;
            let h = (wx * 0.55 + wy * 0.45).clamp(0.0, 1.0);
            (0.84 + h * 0.24, 0.12 + (1.0 - h) * 0.10, h)
        }
        _ => (1.0, 0.0, 0.0),
    }
}

/// Evaluates a Rustorizer-style diffusion curve returning `(influence, side_t)`.
/// `side_t` smoothly interpolates from `0.0` (fill / left side) to `1.0` (fill2 / right side).
#[inline]
pub fn eval_diffusion_curve(node: &ResolvedNode, wp: Vec2) -> (f32, f32) {
    let lp = world_to_local(node, wp);
    let ax = node.p[0];
    let ay = node.p[1];
    let bx = node.p[2];
    let by = node.p[3];
    let cx = node.p[4];
    let cy = node.p[5];
    let blur = node.p[6].max(0.02);

    const SEGMENTS: usize = 16;
    let mut min_d = 1e6f32;
    let mut best_signed = 0.0f32;
    let mut px = ax;
    let mut py = ay;
    for i in 1..=SEGMENTS {
        let t = i as f32 / SEGMENTS as f32;
        let u = 1.0 - t;
        let nx = u * u * ax + 2.0 * u * t * bx + t * t * cx;
        let ny = u * u * ay + 2.0 * u * t * by + t * t * cy;
        let ex = nx - px;
        let ey = ny - py;
        let apx = lp.x - px;
        let apy = lp.y - py;
        let denom = (ex * ex + ey * ey).max(1e-8);
        let h = ((apx * ex + apy * ey) / denom).clamp(0.0, 1.0);
        let dx = apx - ex * h;
        let dy = apy - ey * h;
        let d = (dx * dx + dy * dy).sqrt();
        if d < min_d {
            min_d = d;
            let cross = ex * apy - ey * apx;
            best_signed = if cross >= 0.0 { d } else { -d };
        }
        px = nx;
        py = ny;
    }
    let w_dist = min_d * node.scale_est;
    let influence = (-(w_dist * w_dist) / (blur * blur)).exp().clamp(0.0, 1.0);
    let side_t = smoothstep(-blur * 0.45, blur * 0.45, best_signed * node.scale_est);
    (influence, side_t)
}
