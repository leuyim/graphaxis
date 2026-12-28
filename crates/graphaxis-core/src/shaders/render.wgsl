// GraphAxis unified 2.5D Cartesian compute shader (WGSL).
// Matches cpu_backend.rs and numpy_backend.py coordinate mapping and math.

struct Params {
    width: u32,
    height: u32,
    node_count: u32,
    light_count: u32,
    aspect: f32,
    ambient: f32,
    vignette: f32,
    grain: f32,
    bloom: f32,
    seed: f32,
    bg_r: f32,
    bg_g: f32,
    bg_b: f32,
    exposure: f32,
    tonemap_id: f32,
    _pad2: f32,
};

// Packed node representation: 12 vec4<f32> = 192 bytes per node
struct GpuNode {
    // inv0: m00, m01, tx, scale_est
    inv0: vec4<f32>,
    // inv1: m10, m11, ty, z
    inv1: vec4<f32>,
    // nmeta: kind_id, mask_id, visible, softness
    nmeta: vec4<f32>,
    // fill: r, g, b, a
    fill: vec4<f32>,
    // fill2: r, g, b, has_fill2
    fill2: vec4<f32>,
    // mat: roughness, metallic, elevation, emissive
    mat: vec4<f32>,
    // mat2: opacity, bevel, grad_angle_rad, mirror_x (0/1)
    mat2: vec4<f32>,
    // csg: op, k, target_pos_plus1 (0=none), repeat_x
    csg: vec4<f32>,
    // dom: repeat_y, poly_offset, poly_count, _pad
    dom: vec4<f32>,
    // p0..p3, p4..p7
    p0: vec4<f32>,
    p1: vec4<f32>,
    // tex: tex_id, bump, tex_scale, blend_mode
    tex: vec4<f32>,
};

struct GpuLight {
    pos_dir: vec4<f32>, // xyz, is_directional (0/1)
    col_int: vec4<f32>, // rgb, intensity
    extra: vec4<f32>,   // radius, 0, 0, 0
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> nodes: array<GpuNode>;
@group(0) @binding(2) var<storage, read> lights: array<GpuLight>;
@group(0) @binding(3) var<storage, read> poly_verts: array<vec2<f32>>;
@group(0) @binding(4) var<storage, read_write> out_rgba: array<u32>;
@group(0) @binding(5) var<storage, read_write> out_depth: array<f32>;
@group(0) @binding(6) var<storage, read_write> out_normals: array<u32>;
@group(0) @binding(7) var<storage, read_write> out_masks: array<u32>;

const PI: f32 = 3.14159265359;

fn pcg_u32(v_in: u32) -> u32 {
    let v = v_in * 747796405u + 2891336453u;
    let shift = (v >> 28u) + 4u;
    let word = ((v >> shift) ^ v) * 277803737u;
    return (word >> 22u) ^ word;
}

fn hash21(x: f32, y: f32, seed: f32) -> f32 {
    let xi = bitcast<u32>(i32(floor(x)));
    let yi = bitcast<u32>(i32(floor(y)));
    let si = bitcast<u32>(i32(floor(seed)));
    let h = pcg_u32(xi ^ pcg_u32(yi + pcg_u32(si)));
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn hash11(x: f32, seed: f32) -> f32 {
    let xi = bitcast<u32>(i32(floor(x)));
    let si = bitcast<u32>(i32(floor(seed)));
    let h = pcg_u32(xi + pcg_u32(si));
    return f32(h & 0x00FFFFFFu) / 16777216.0;
}

fn value_noise1d(x: f32, seed: f32) -> f32 {
    let i = floor(x);
    let f = x - i;
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash11(i, seed);
    let b = hash11(i + 1.0, seed);
    return a + (b - a) * u;
}

fn value_noise2d(x: f32, y: f32, seed: f32) -> f32 {
    let ix = floor(x);
    let iy = floor(y);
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
    return ab + (cd - ab) * uy;
}

fn fbm1d(x: f32, octaves: u32, seed: f32, ridge: bool) -> f32 {
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    let oct = clamp(octaves, 1u, 7u);
    for (var i: u32 = 0u; i < oct; i = i + 1u) {
        var v = value_noise1d(x * freq, seed);
        if (ridge) {
            v = 1.0 - abs(v * 2.0 - 1.0);
            v = v * v;
        }
        sum = sum + v * amp;
        norm = norm + amp;
        freq = freq * 2.03;
        amp = amp * 0.5;
    }
    return select(0.0, sum / norm, norm > 0.0);
}

fn fbm2d(x: f32, y: f32, octaves: u32, seed: f32) -> f32 {
    var sum: f32 = 0.0;
    var amp: f32 = 0.5;
    var freq: f32 = 1.0;
    var norm: f32 = 0.0;
    let oct = clamp(octaves, 1u, 6u);
    for (var i: u32 = 0u; i < oct; i = i + 1u) {
        sum = sum + value_noise2d(x * freq, y * freq, seed) * amp;
        norm = norm + amp;
        freq = freq * 2.02;
        amp = amp * 0.5;
    }
    return select(0.0, sum / norm, norm > 0.0);
}

fn smooth_min(a: f32, b: f32, k: f32) -> f32 {
    if (k <= 1e-6) {
        return min(a, b);
    }
    let h = max(k - abs(a - b), 0.0) / k;
    return min(a, b) - h * h * k * 0.25;
}

fn sstep(e0: f32, e1: f32, x: f32) -> f32 {
    let d = max(e1 - e0, 1e-6);
    let t = clamp((x - e0) / d, 0.0, 1.0);
    return t * t * (3.0 - 2.0 * t);
}

fn rem_euclid_f(a: f32, b: f32) -> f32 {
    return a - b * floor(a / b);
}

fn to_local(n: GpuNode, wp: vec2<f32>) -> vec2<f32> {
    let mx = select(wp.x, abs(wp.x), n.mat2.w > 0.5);
    var lp = vec2<f32>(
        n.inv0.x * mx + n.inv0.y * wp.y + n.inv0.z,
        n.inv1.x * mx + n.inv1.y * wp.y + n.inv1.z
    );
    if (n.csg.w > 1e-4) {
        let r = n.csg.w;
        lp.x = rem_euclid_f(lp.x + 0.5 * r, r) - 0.5 * r;
    }
    if (n.dom.x > 1e-4) {
        let r = n.dom.x;
        lp.y = rem_euclid_f(lp.y + 0.5 * r, r) - 0.5 * r;
    }
    return lp;
}

fn sd_box(p: vec2<f32>, bx: f32, by: f32) -> f32 {
    let dx = abs(p.x) - bx;
    let dy = abs(p.y) - by;
    return length(vec2<f32>(max(dx, 0.0), max(dy, 0.0))) + min(max(dx, dy), 0.0);
}

fn sd_capsule(p: vec2<f32>, ax: f32, ay: f32, bx: f32, by: f32, r: f32) -> f32 {
    let pax = p.x - ax;
    let pay = p.y - ay;
    let bax = bx - ax;
    let bay = by - ay;
    let denom = max(bax * bax + bay * bay, 1e-6);
    let h = clamp((pax * bax + pay * bay) / denom, 0.0, 1.0);
    return length(vec2<f32>(pax - bax * h, pay - bay * h)) - r;
}

fn sd_ellipse(p: vec2<f32>, rx: f32, ry: f32) -> f32 {
    let k0 = length(vec2<f32>(p.x / rx, p.y / ry));
    let k1 = max(length(vec2<f32>(p.x / (rx * rx), p.y / (ry * ry))), 1e-6);
    return k0 * (k0 - 1.0) / k1;
}

fn sd_star(p: vec2<f32>, r: f32, inner: f32, points: f32) -> f32 {
    let np = max(points, 3.0);
    let an = PI / np;
    var ang = atan2(p.y, p.x);
    ang = rem_euclid_f(ang + an, 2.0 * an) - an;
    let rad = length(p);
    let px = rad * cos(ang);
    let py = rad * abs(sin(ang));
    let ax = r;
    let ay = 0.0;
    let bx = r * inner * cos(an);
    let by = r * inner * sin(an);
    let abx = bx - ax;
    let aby = by - ay;
    let apx = px - ax;
    let apy = py - ay;
    let h = clamp((apx * abx + apy * aby) / max(abx * abx + aby * aby, 1e-6), 0.0, 1.0);
    let dist = length(vec2<f32>(apx - abx * h, apy - aby * h));
    let cross_v = abx * apy - aby * apx;
    return select(-dist, dist, cross_v < 0.0);
}

fn sd_polygon(p: vec2<f32>, offset: u32, count: u32) -> f32 {
    if (count < 3u) {
        return 1e5;
    }
    let v0 = poly_verts[offset];
    var d = (p.x - v0.x) * (p.x - v0.x) + (p.y - v0.y) * (p.y - v0.y);
    var s: f32 = 1.0;
    var j: u32 = count - 1u;
    for (var i: u32 = 0u; i < count; i = i + 1u) {
        let vi = poly_verts[offset + i];
        let vj = poly_verts[offset + j];
        let ex = vj.x - vi.x;
        let ey = vj.y - vi.y;
        let wx = p.x - vi.x;
        let wy = p.y - vi.y;
        let denom = max(ex * ex + ey * ey, 1e-8);
        let t = clamp((wx * ex + wy * ey) / denom, 0.0, 1.0);
        let bx = wx - ex * t;
        let by = wy - ey * t;
        d = min(d, bx * bx + by * by);
        let c1 = p.y >= vi.y;
        let c2 = p.y < vj.y;
        let c3 = ex * wy > ey * wx;
        if ((c1 && c2 && c3) || (!c1 && !c2 && !c3)) {
            s = -s;
        }
        j = i;
    }
    return s * sqrt(d);
}

fn sd_bezier_quad(p: vec2<f32>, ax: f32, ay: f32, bx: f32, by: f32, cx: f32, cy: f32, w: f32) -> f32 {
    var min_d: f32 = 1e6;
    var px = ax;
    var py = ay;
    for (var i: u32 = 1u; i <= 16u; i = i + 1u) {
        let t = f32(i) / 16.0;
        let u = 1.0 - t;
        let nx = u * u * ax + 2.0 * u * t * bx + t * t * cx;
        let ny = u * u * ay + 2.0 * u * t * by + t * t * cy;
        let d = sd_capsule(p, px, py, nx, ny, 0.0);
        min_d = min(min_d, d);
        px = nx;
        py = ny;
    }
    return min_d - w * 0.5;
}

fn sd_ring(p: vec2<f32>, r: f32, half_thick: f32) -> f32 {
    return abs(length(p) - r) - half_thick;
}

fn sd_arc(p: vec2<f32>, ra: f32, rb: f32, c_rot: f32, s_rot: f32, sc_x: f32, sc_y: f32) -> f32 {
    let qx = abs(p.x * c_rot + p.y * s_rot);
    let qy = -p.x * s_rot + p.y * c_rot;
    if (sc_y * qx > sc_x * qy) {
        return length(vec2<f32>(qx - ra * sc_x, qy - ra * sc_y)) - rb;
    }
    return abs(length(vec2<f32>(qx, qy)) - ra) - rb;
}

fn blend_rgb(dst: vec3<f32>, src: vec3<f32>, a: f32, mode: u32) -> vec3<f32> {
    let alpha = clamp(a, 0.0, 1.0);
    if (alpha <= 0.0001) {
        return dst;
    }
    var out = dst;
    let d = max(dst, vec3<f32>(0.0));
    let s = max(src, vec3<f32>(0.0));
    var b = s;
    if (mode == 1u) {
        b = d * clamp(s, vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (mode == 2u) {
        b = vec3<f32>(1.0) - (vec3<f32>(1.0) - clamp(d, vec3<f32>(0.0), vec3<f32>(1.0))) * (vec3<f32>(1.0) - clamp(s, vec3<f32>(0.0), vec3<f32>(1.0)));
    } else if (mode == 3u) {
        let dc = clamp(d, vec3<f32>(0.0), vec3<f32>(1.0));
        let sc = clamp(s, vec3<f32>(0.0), vec3<f32>(1.0));
        b = vec3<f32>(
            select(1.0 - 2.0 * (1.0 - dc.x) * (1.0 - sc.x), 2.0 * dc.x * sc.x, dc.x < 0.5),
            select(1.0 - 2.0 * (1.0 - dc.y) * (1.0 - sc.y), 2.0 * dc.y * sc.y, dc.y < 0.5),
            select(1.0 - 2.0 * (1.0 - dc.z) * (1.0 - sc.z), 2.0 * dc.z * sc.z, dc.z < 0.5),
        );
    } else if (mode == 4u) {
        b = d + s;
    } else if (mode == 5u) {
        let dc = clamp(d, vec3<f32>(0.0), vec3<f32>(1.0));
        let sc = clamp(s, vec3<f32>(0.0), vec3<f32>(1.0));
        b = (vec3<f32>(1.0) - 2.0 * sc) * dc * dc + 2.0 * sc * dc;
    }
    out = d + (b - d) * alpha;
    return out;
}

fn eval_proc_surface(tex_id: u32, lp: vec2<f32>, scale: f32, seed: f32) -> vec3<f32> {
    let s = max(scale, 0.5);
    let x = lp.x * s;
    let y = lp.y * s;
    if (tex_id == 1u) {
        let ix = floor(x);
        let iy = floor(y);
        let fx = x - ix;
        let fy = y - iy;
        var min_d: f32 = 2.0;
        for (var oy: i32 = -1; oy <= 1; oy = oy + 1) {
            for (var ox: i32 = -1; ox <= 1; ox = ox + 1) {
                let cx = ix + f32(ox);
                let cy = iy + f32(oy);
                let jx = hash21(cx, cy, seed) * 0.72 + 0.14;
                let jy = hash21(cx + 19.3, cy + 7.1, seed) * 0.72 + 0.14;
                let d = length(vec2<f32>(f32(ox) + jx - fx, f32(oy) + jy - fy));
                min_d = min(min_d, d);
            }
        }
        let h = pow(1.0 - clamp(min_d, 0.0, 1.0), 0.65) + fbm2d(x * 2.2, y * 2.2, 2u, seed + 3.0) * 0.15;
        return vec3<f32>(0.86 + h * 0.22, (0.5 - h) * 0.18, h);
    } else if (tex_id == 2u) {
        let h = fbm2d(x * 0.35, y * 14.0, 3u, seed) * 0.8 + hash21(x * 2.0, y * 26.0, seed) * 0.18;
        return vec3<f32>(0.88 + h * 0.24, (0.5 - h) * 0.22, h);
    } else if (tex_id == 3u) {
        let warp = fbm2d(x * 0.65, y * 0.65, 4u, seed) * 3.2;
        let vein = pow(sin(x * 1.15 + y * 0.55 + warp) * 0.5 + 0.5, 0.45);
        return vec3<f32>(0.76 + vein * 0.30, (1.0 - vein) * 0.14, vein);
    } else if (tex_id == 4u) {
        let checker = ((i32(floor(x)) + i32(floor(y))) & 1) == 0;
        let uv = select(abs(fract(y - x * 0.12)), abs(fract(x + y * 0.12)), checker);
        let h = clamp(sin(uv * PI), 0.0, 1.0);
        return vec3<f32>(0.78 + h * 0.32, (0.5 - h) * 0.24, h);
    } else if (tex_id == 5u) {
        let w1 = fbm2d(x * 0.85, y * 0.85, 3u, seed);
        let w2 = (sin(x * 2.2 + w1 * 4.5) * cos(y * 2.0 - w1 * 3.8)) * 0.5 + 0.5;
        let h = w1 * 0.55 + w2 * 0.45;
        return vec3<f32>(0.88 + h * 0.26, -0.10 * h, h);
    } else if (tex_id == 6u) {
        let warp = fbm2d(x * 0.45, y * 0.18, 3u, seed) * 2.4;
        let rings = sin((x * 1.8 + warp) * PI) * 0.5 + 0.5;
        return vec3<f32>(0.72 + rings * 0.36, (0.5 - rings) * 0.16, rings);
    } else if (tex_id == 7u) {
        let wx = sin(x * PI * 2.0) * 0.5 + 0.5;
        let wy = sin(y * PI * 2.0) * 0.5 + 0.5;
        let h = clamp(wx * 0.55 + wy * 0.45, 0.0, 1.0);
        return vec3<f32>(0.84 + h * 0.24, 0.12 + (1.0 - h) * 0.10, h);
    }
    return vec3<f32>(1.0, 0.0, 0.0);
}

fn eval_diffusion_curve(n: GpuNode, wp: vec2<f32>) -> vec2<f32> {
    let lp = to_local(n, wp);
    let ax = n.p0.x;
    let ay = n.p0.y;
    let bx = n.p0.z;
    let by = n.p0.w;
    let cx = n.p1.x;
    let cy = n.p1.y;
    let blur = max(n.p1.z, 0.02);
    var min_d: f32 = 1e6;
    var best_s: f32 = 0.0;
    var px = ax;
    var py = ay;
    for (var i: u32 = 1u; i <= 16u; i = i + 1u) {
        let t = f32(i) / 16.0;
        let u = 1.0 - t;
        let nx = u * u * ax + 2.0 * u * t * bx + t * t * cx;
        let ny = u * u * ay + 2.0 * u * t * by + t * t * cy;
        let ex = nx - px;
        let ey = ny - py;
        let apx = lp.x - px;
        let apy = lp.y - py;
        let denom = max(ex * ex + ey * ey, 1e-8);
        let h = clamp((apx * ex + apy * ey) / denom, 0.0, 1.0);
        let dx = apx - ex * h;
        let dy = apy - ey * h;
        let d = sqrt(dx * dx + dy * dy);
        if (d < min_d) {
            min_d = d;
            best_s = select(-d, d, ex * apy - ey * apx >= 0.0);
        }
        px = nx;
        py = ny;
    }
    let w_dist = min_d * n.inv0.w;
    let inf = clamp(exp(-(w_dist * w_dist) / (blur * blur)), 0.0, 1.0);
    let side_t = sstep(-blur * 0.45, blur * 0.45, best_s * n.inv0.w);
    return vec2<f32>(inf, side_t);
}

// kind IDs:
// 0=bg_grad, 1=sdf_circle, 2=sdf_box, 3=sdf_rbox, 4=sdf_capsule, 5=sdf_ellipse,
// 6=sdf_star, 7=sdf_polygon, 8=bezier, 9=gaussian2d, 10=fbm_ridge, 11=noise_field,
// 12=text, 13=sdf_ring, 14=sdf_arc, 15=diffusion_curve
fn eval_sdf_world(n: GpuNode, wp: vec2<f32>) -> f32 {
    let kind = u32(n.nmeta.x + 0.5);
    let lp = to_local(n, wp);
    var d: f32 = 1e5;
    if (kind == 1u) {
        d = length(lp) - n.p0.x;
    } else if (kind == 2u) {
        d = sd_box(lp, n.p0.x, n.p0.y);
    } else if (kind == 3u) {
        let r = min(n.p0.z, min(n.p0.x, n.p0.y));
        d = sd_box(lp, max(n.p0.x - r, 0.0), max(n.p0.y - r, 0.0)) - r;
    } else if (kind == 4u) {
        d = sd_capsule(lp, n.p0.x, n.p0.y, n.p0.z, n.p0.w, n.p1.x);
    } else if (kind == 5u) {
        d = sd_ellipse(lp, n.p0.x, n.p0.y);
    } else if (kind == 6u) {
        d = sd_star(lp, n.p0.x, n.p0.y, n.p0.z);
    } else if (kind == 7u) {
        d = sd_polygon(lp, u32(n.dom.y + 0.5), u32(n.dom.z + 0.5));
    } else if (kind == 8u) {
        d = sd_bezier_quad(lp, n.p0.x, n.p0.y, n.p0.z, n.p0.w, n.p1.x, n.p1.y, n.p1.z);
    } else if (kind == 10u) {
        let h = n.p0.x + (fbm1d(lp.x * n.p0.z + n.p1.x * 0.13, u32(n.p0.w + 0.5), n.p1.x, n.p1.y > 0.5) - 0.5) * 2.0 * n.p0.y;
        d = max(lp.y - h, n.p1.z - lp.y);
    } else if (kind == 13u) {
        d = sd_ring(lp, n.p0.x, n.p0.y);
    } else if (kind == 14u) {
        d = sd_arc(lp, n.p0.x, n.p0.y, n.p0.z, n.p0.w, n.p1.x, n.p1.y);
    }
    return d * n.inv0.w;
}

fn eval_sdf_csg(n: GpuNode, wp: vec2<f32>) -> f32 {
    var d = eval_sdf_world(n, wp);
    let op = u32(n.csg.x + 0.5);
    let t_plus1 = u32(n.csg.z + 0.5);
    if (op > 0u && t_plus1 > 0u && (t_plus1 - 1u) < params.node_count) {
        let tn = nodes[t_plus1 - 1u];
        let td = eval_sdf_world(tn, wp);
        if (op == 1u) {
            d = smooth_min(d, td, n.csg.y);
        } else if (op == 2u) {
            d = max(d, -td);
        } else if (op == 3u) {
            d = max(d, td);
        } else if (op == 4u) {
            d = min(d, td);
        }
    }
    return d;
}

fn grad_color(n: GpuNode, wp: vec2<f32>) -> vec4<f32> {
    if (n.fill2.w < 0.5) {
        return n.fill;
    }
    let ang = n.mat2.z;
    let t = clamp((wp.x * cos(ang) + wp.y * sin(ang)) * 0.5 + 0.5, 0.0, 1.0);
    let rgb = mix(n.fill.rgb, n.fill2.rgb, t);
    return vec4<f32>(rgb, n.fill.a);
}

fn shade_25d(base: vec3<f32>, norm: vec3<f32>, wp: vec2<f32>, n: GpuNode) -> vec3<f32> {
    let elev = n.mat.z;
    let emis = n.mat.w;
    if (elev <= 0.001 && emis <= 0.001) {
        return base;
    }
    let rough = clamp(n.mat.x, 0.05, 1.0);
    let metal = clamp(n.mat.y, 0.0, 1.0);
    let spec_pow = clamp(2.0 / (rough * rough) - 1.5, 4.0, 96.0);
    var col = base * params.ambient;

    for (var i: u32 = 0u; i < params.light_count; i = i + 1u) {
        let l = lights[i];
        var ldir: vec3<f32>;
        var atten: f32 = 1.0;
        if (l.pos_dir.w > 0.5) {
            let ldist = max(length(l.pos_dir.xyz), 1e-5);
            ldir = l.pos_dir.xyz / ldist;
        } else {
            let dvec = vec3<f32>(l.pos_dir.x - wp.x, l.pos_dir.y - wp.y, l.pos_dir.z);
            let dist = max(length(dvec), 1e-5);
            ldir = dvec / dist;
            let rad = max(l.extra.x, 0.1);
            atten = clamp(1.0 / (1.0 + (dist / rad) * (dist / rad)), 0.0, 1.0);
        }
        let ndl = max(dot(norm, ldir), 0.0);
        let hvec = normalize(ldir + vec3<f32>(0.0, 0.0, 1.0));
        let ndh = max(dot(norm, hvec), 0.0);
        let spec_s = (0.18 + 0.65 * metal) * (1.0 - rough * 0.65);
        let spec = pow(ndh, spec_pow) * spec_s;
        let energy = l.col_int.w * atten;
        let diff_s = 1.0 - 0.55 * metal;
        let spec_col = base * metal + vec3<f32>(1.0 - metal);
        col = col + (base * ndl * diff_s + spec_col * spec) * l.col_int.rgb * energy;
    }

    let rim = pow(1.0 - max(norm.z, 0.0), 2.4) * 0.22 * min(elev, 1.0);
    col = col + base * rim + base * emis * 0.65;
    return clamp(col, vec3<f32>(0.0), vec3<f32>(1.0));
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    let idx = gid.y * params.width + gid.x;
    let wp = vec2<f32>(
        ((f32(gid.x) + 0.5) / f32(params.width) * 2.0 - 1.0) * params.aspect,
        1.0 - (f32(gid.y) + 0.5) / f32(params.height) * 2.0
    );

    var rgb = vec3<f32>(params.bg_r, params.bg_g, params.bg_b);
    var depth: f32 = 0.0;
    var norm = vec3<f32>(0.0, 0.0, 1.0);
    var mask: u32 = 0u;

    for (var i: u32 = 0u; i < params.node_count; i = i + 1u) {
        let n = nodes[i];
        let kind = u32(n.nmeta.x + 0.5);
        if (n.nmeta.z < 0.5 || kind == 12u) {
            continue;
        }
        let base_rgba = grad_color(n, wp);
        let opacity = clamp(base_rgba.a * n.mat2.x, 0.0, 1.0);
        if (opacity <= 0.001) {
            continue;
        }
        let nz = n.inv1.w;

        if (kind == 0u) {
            rgb = blend_rgb(rgb, base_rgba.rgb, opacity, u32(n.tex.w + 0.5));
            if (opacity > 0.5) {
                depth = max(depth, clamp(nz, 0.0, 1.0) * 0.05);
                mask = u32(n.nmeta.y + 0.5);
            }
        } else if (kind == 15u) {
            let dc = eval_diffusion_curve(n, wp);
            let a = clamp(dc.x * opacity, 0.0, 1.0);
            if (a > 0.002) {
                let dcol = mix(n.fill.rgb, n.fill2.rgb, dc.y);
                rgb = blend_rgb(rgb, dcol, a, u32(n.tex.w + 0.5));
                if (a > 0.35) {
                    depth = max(depth, clamp(nz, 0.0, 1.0));
                    mask = u32(n.nmeta.y + 0.5);
                    norm = vec3<f32>(0.0, 0.0, 1.0);
                }
            }
        } else if (kind == 9u) {
            let lp = to_local(n, wp);
            let s = sin(n.p0.z);
            let c = cos(n.p0.z);
            let rx = lp.x * c + lp.y * s;
            let ry = -lp.x * s + lp.y * c;
            let e = -0.5 * ((rx * rx) / (n.p0.x * n.p0.x) + (ry * ry) / (n.p0.y * n.p0.y));
            if (e > -12.0) {
                let g = clamp(n.p0.w * exp(e), 0.0, 1.0);
                let a = clamp(g * opacity, 0.0, 1.0);
                if (a > 0.002) {
                    let add_e = max(n.mat.w, 0.0) * 0.35;
                    rgb = clamp(rgb * (1.0 - a) + base_rgba.rgb * (a + add_e * g), vec3<f32>(0.0), vec3<f32>(1.0));
                    if (a > 0.25) {
                        depth = max(depth, clamp(nz, 0.0, 1.0));
                        mask = u32(n.nmeta.y + 0.5);
                        norm = vec3<f32>(0.0, 0.0, 1.0);
                    }
                }
            }
        } else if (kind == 11u) {
            if (wp.y < n.p1.z || wp.y > n.p1.w) {
                continue;
            }
            let lp = to_local(n, wp);
            let freq = n.p0.x;
            let oct = u32(n.p0.y + 0.5);
            let sd = n.p0.z;
            let thresh = n.p0.w;
            let sa = n.p1.x;
            let mode = u32(n.p1.y + 0.5);
            var nf: f32 = 0.0;
            if (mode == 1u) {
                let v = fbm2d(lp.x * freq, lp.y * freq * 3.0, oct, sd);
                let wave = pow(sin(lp.y * freq * 9.0 + v * 4.0) * 0.5 + 0.5, 2.0);
                nf = sstep(thresh - 0.15, thresh + 0.25, wave) * sa;
            } else if (mode == 2u) {
                nf = hash21(lp.x * freq * 120.0, lp.y * freq * 120.0, sd) * sa;
            } else {
                let v = fbm2d(lp.x * freq, lp.y * freq, oct, sd);
                nf = sstep(thresh - 0.18, thresh + 0.22, v) * sa;
            }
            let a = clamp(nf * opacity, 0.0, 1.0);
            if (a > 0.002) {
                rgb = mix(rgb, base_rgba.rgb, a);
                if (a > 0.35) {
                    depth = max(depth, clamp(nz, 0.0, 1.0));
                    mask = u32(n.nmeta.y + 0.5);
                }
            }
        } else {
            let d = eval_sdf_csg(n, wp);
            let elev = max(n.mat.z, 0.0);
            if (elev > 0.01 && d > 0.0) {
                let sd = eval_sdf_world(n, vec2<f32>(wp.x - 0.025 * elev, wp.y + 0.032 * elev));
                let sh_w = 0.04 + 0.14 * elev;
                let sh = (1.0 - sstep(0.0, sh_w, sd)) * 0.36 * elev * opacity;
                rgb = rgb * (1.0 - sh);
            }
            if (n.mat.w > 0.01 && d > 0.0) {
                let glow_r = max(0.12 + 0.16 * (n.mat.w + params.bloom * 0.5), 0.05);
                let g = exp(-d / glow_r) * n.mat.w * 0.42 * opacity;
                if (g > 0.002) {
                    rgb = clamp(rgb + base_rgba.rgb * g, vec3<f32>(0.0), vec3<f32>(1.0));
                }
            }
            let soft = max(n.nmeta.w, 1.5 / f32(params.height));
            let cov = 1.0 - sstep(-soft * 0.5, soft * 0.5, d);
            if (cov > 0.002) {
                var nvec = vec3<f32>(0.0, 0.0, 1.0);
                if (elev > 0.001) {
                    let eps: f32 = 0.006;
                    let gx = (eval_sdf_csg(n, vec2<f32>(wp.x + eps, wp.y)) - eval_sdf_csg(n, vec2<f32>(wp.x - eps, wp.y))) / (2.0 * eps);
                    let gy = (eval_sdf_csg(n, vec2<f32>(wp.x, wp.y + eps)) - eval_sdf_csg(n, vec2<f32>(wp.x, wp.y - eps))) / (2.0 * eps);
                    let bevel = max(n.mat2.y, 0.015);
                    let slope = pow(abs(clamp(-d / bevel, 0.0, 1.0) - 1.0), 0.7) * elev * 2.2;
                    nvec = normalize(vec3<f32>(gx * slope, gy * slope, 1.0));
                }
                var albedo = base_rgba.rgb;
                let tid = u32(n.tex.x + 0.5);
                if (tid > 0u) {
                    let lp = to_local(n, wp);
                    let ts = max(n.tex.z, 0.5);
                    let surf = eval_proc_surface(tid, lp, ts, params.seed);
                    albedo = clamp(albedo * surf.x, vec3<f32>(0.0), vec3<f32>(1.5));
                    let bump = clamp(n.tex.y, 0.0, 2.0);
                    if (bump > 0.001) {
                        let beps = 0.012 / max(ts, 1.0);
                        let hx = eval_proc_surface(tid, vec2<f32>(lp.x + beps, lp.y), ts, params.seed).z;
                        let hy = eval_proc_surface(tid, vec2<f32>(lp.x, lp.y + beps), ts, params.seed).z;
                        nvec = normalize(vec3<f32>(nvec.x - (hx - surf.z) * bump * 1.6, nvec.y - (hy - surf.z) * bump * 1.6, nvec.z));
                    }
                }
                let shaded = shade_25d(albedo, nvec, wp, n);
                let a = clamp(cov * opacity, 0.0, 1.0);
                rgb = blend_rgb(rgb, shaded, a, u32(n.tex.w + 0.5));
                if (cov > 0.5 && opacity > 0.05) {
                    depth = clamp(nz, 0.0, 1.0);
                    norm = nvec;
                    mask = u32(n.nmeta.y + 0.5);
                }
            }
        }
    }

    if (params.vignette > 0.001) {
        let nx = wp.x / max(params.aspect, 1e-4);
        let d = length(vec2<f32>(nx, wp.y));
        let vig = 1.0 - pow(clamp(d * 0.68, 0.0, 1.0), 1.8) * clamp(params.vignette, 0.0, 1.0);
        rgb = rgb * vig;
    }
    if (params.grain > 0.001) {
        let g = (hash21(wp.x * 512.0, wp.y * 512.0, params.seed) - 0.5) * clamp(params.grain, 0.0, 0.25);
        rgb = clamp(rgb + vec3<f32>(g), vec3<f32>(0.0), vec3<f32>(1.0));
    }
    rgb = rgb * clamp(params.exposure, 0.05, 8.0);
    let tmid = u32(params.tonemap_id + 0.5);
    if (tmid == 1u) {
        let v = max(rgb, vec3<f32>(0.0));
        rgb = clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3<f32>(0.0), vec3<f32>(1.0));
    } else if (tmid == 2u) {
        let v = max(rgb, vec3<f32>(0.0));
        rgb = clamp(v / (vec3<f32>(1.0) + v), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    let r = u32(clamp(rgb.r, 0.0, 1.0) * 255.0 + 0.5);
    let g = u32(clamp(rgb.g, 0.0, 1.0) * 255.0 + 0.5);
    let b = u32(clamp(rgb.b, 0.0, 1.0) * 255.0 + 0.5);
    out_rgba[idx] = r | (g << 8u) | (b << 16u) | (255u << 24u);
    out_depth[idx] = depth;
    let nr = u32(clamp(norm.x * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    let ng = u32(clamp(norm.y * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    let nb = u32(clamp(norm.z * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5);
    out_normals[idx] = nr | (ng << 8u) | (nb << 16u);
    out_masks[idx] = mask;
}
