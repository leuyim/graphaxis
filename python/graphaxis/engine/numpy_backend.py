"""Vectorized pure-NumPy fallback renderer matching Rust CPU/GPU math."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from ..ir.schema import LightDef, MaterialDef, NodeDef, SceneGraph


def parse_color_rgba(spec: str | None, palette: list[str], default: tuple[float, float, float, float]) -> np.ndarray:
    if spec is None or not str(spec).strip():
        return np.array(default, dtype=np.float32)
    s = str(spec).strip()
    if s.isdigit():
        idx = int(s)
        if 0 <= idx < len(palette):
            s = palette[idx].strip()
        else:
            return np.array(default, dtype=np.float32)
    if s.lower().startswith("oklch(") and s.endswith(")"):
        inner = s[6:-1].replace(",", " ")
        parts = [p for p in inner.split() if p]
        if len(parts) >= 3:
            try:
                l_raw = parts[0]
                l_val = float(l_raw[:-1]) / 100.0 if l_raw.endswith("%") else float(l_raw)
                c_val = float(parts[1])
                h_rad = math.radians(float(parts[2]))
                alpha = float(parts[3].lstrip("/")) if len(parts) >= 4 else 1.0
                if not all(math.isfinite(v) for v in (l_val, c_val, h_rad, alpha)):
                    return np.array(default, dtype=np.float32)
            except ValueError:
                return np.array(default, dtype=np.float32)
            a = c_val * math.cos(h_rad)
            b = c_val * math.sin(h_rad)
            l_ = l_val + 0.3963377774 * a + 0.2158037573 * b
            m_ = l_val - 0.1055613458 * a - 0.0638541728 * b
            s_ = l_val - 0.0894841775 * a - 1.2914855480 * b
            r = 4.0767416621 * l_**3 - 3.3077115913 * m_**3 + 0.2309699292 * s_**3
            g = -1.2684380046 * l_**3 + 2.6097574011 * m_**3 - 0.3413193965 * s_**3
            bl = -0.0041960863 * l_**3 - 0.7034186147 * m_**3 + 1.7076147010 * s_**3

            def lin2srgb(x: float) -> float:
                x = min(max(x, 0.0), 1.0)
                return 12.92 * x if x <= 0.0031308 else 1.055 * (x ** (1.0 / 2.4)) - 0.055

            return np.array([lin2srgb(r), lin2srgb(g), lin2srgb(bl), min(max(alpha, 0.0), 1.0)], dtype=np.float32)

    h = s.lstrip("#")
    try:
        if len(h) == 3:
            r, g, b, a = int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), 255
        elif len(h) == 4:
            r, g, b, a = int(h[0] * 2, 16), int(h[1] * 2, 16), int(h[2] * 2, 16), int(h[3] * 2, 16)
        elif len(h) == 6:
            r, g, b, a = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), 255
        elif len(h) == 8:
            r, g, b, a = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), int(h[6:8], 16)
        else:
            return np.array(default, dtype=np.float32)
        return np.array([r / 255.0, g / 255.0, b / 255.0, a / 255.0], dtype=np.float32)
    except ValueError:
        return np.array(default, dtype=np.float32)


def _smoothstep(e0: float, e1: float, x: np.ndarray) -> np.ndarray:
    t = np.clip((x - e0) / max(e1 - e0, 1e-6), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _pcg_u32(v: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):
        v = (v.astype(np.uint32) * np.uint32(747796405) + np.uint32(2891336453)).astype(np.uint32)
        shift = (v >> np.uint32(28)) + np.uint32(4)
        word = (((v >> shift) ^ v) * np.uint32(277803737)).astype(np.uint32)
        return ((word >> np.uint32(22)) ^ word).astype(np.uint32)


def _hash11(x: np.ndarray, seed: float) -> np.ndarray:
    xi = np.floor(x).astype(np.int32).view(np.uint32)
    si = np.uint32(int(math.floor(seed)) & 0xFFFFFFFF)
    s_hash = _pcg_u32(np.array([si], dtype=np.uint32))[0]
    with np.errstate(over="ignore"):
        h = _pcg_u32(xi + s_hash)
    return ((h & np.uint32(0x00FFFFFF)).astype(np.float32) / 16777216.0)


def _hash21(x: np.ndarray, y: np.ndarray, seed: float) -> np.ndarray:
    xi = np.floor(x).astype(np.int32).view(np.uint32)
    yi = np.floor(y).astype(np.int32).view(np.uint32)
    si = np.uint32(int(math.floor(seed)) & 0xFFFFFFFF)
    s_hash = _pcg_u32(np.array([si], dtype=np.uint32))[0]
    with np.errstate(over="ignore"):
        h = _pcg_u32(xi ^ _pcg_u32(yi + s_hash))
    return ((h & np.uint32(0x00FFFFFF)).astype(np.float32) / 16777216.0)


def _vnoise1d(x: np.ndarray, seed: float) -> np.ndarray:
    i = np.floor(x)
    f = x - i
    u = f * f * (3.0 - 2.0 * f)
    a = _hash11(i, seed)
    b = _hash11(i + 1.0, seed)
    return a + (b - a) * u


def _vnoise2d(x: np.ndarray, y: np.ndarray, seed: float) -> np.ndarray:
    ix = np.floor(x)
    iy = np.floor(y)
    fx = x - ix
    fy = y - iy
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    a = _hash21(ix, iy, seed)
    b = _hash21(ix + 1.0, iy, seed)
    c = _hash21(ix, iy + 1.0, seed)
    d = _hash21(ix + 1.0, iy + 1.0, seed)
    ab = a + (b - a) * ux
    cd = c + (d - c) * ux
    return ab + (cd - ab) * uy


def _fbm1d(x: np.ndarray, octaves: int, seed: float, ridge: bool) -> np.ndarray:
    s = np.zeros_like(x, dtype=np.float32)
    amp, freq, norm = 0.5, 1.0, 0.0
    for _ in range(max(1, min(7, octaves))):
        v = _vnoise1d(x * freq, seed)
        if ridge:
            v = 1.0 - np.abs(v * 2.0 - 1.0)
            v = v * v
        s += v * amp
        norm += amp
        freq *= 2.03
        amp *= 0.5
    return s / max(norm, 1e-6)


def _fbm2d(x: np.ndarray, y: np.ndarray, octaves: int, seed: float) -> np.ndarray:
    s = np.zeros_like(x, dtype=np.float32)
    amp, freq, norm = 0.5, 1.0, 0.0
    for _ in range(max(1, min(6, octaves))):
        s += _vnoise2d(x * freq, y * freq, seed) * amp
        norm += amp
        freq *= 2.02
        amp *= 0.5
    return s / max(norm, 1e-6)


def _mat3_trs(tx: float, ty: float, rot_deg: float, sx: float, sy: float) -> np.ndarray:
    rad = math.radians(rot_deg)
    c, s = math.cos(rad), math.sin(rad)
    return np.array(
        [[c * sx, -s * sy, tx], [s * sx, c * sy, ty], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )


def _estimate_half_extents(n: NodeDef) -> tuple[float, float]:
    p = n.params
    t = n.transform
    if n.type == "sdf_circle":
        r = float(p.get("r", 0.25))
        return abs(r * t.sx), abs(r * t.sy)
    if n.type in ("sdf_box", "sdf_rbox"):
        return abs(float(p.get("w", 0.4)) * 0.5 * t.sx), abs(float(p.get("h", 0.25)) * 0.5 * t.sy)
    if n.type == "sdf_ellipse":
        return abs(float(p.get("rx", 0.3)) * t.sx), abs(float(p.get("ry", 0.2)) * t.sy)
    if n.type == "sdf_star":
        r = float(p.get("r", 0.25))
        return abs(r * t.sx), abs(r * t.sy)
    if n.type in ("sdf_ring", "sdf_arc"):
        r = max(float(p.get("r", 0.35)), 1e-4)
        thick = max(float(p.get("thickness", 0.04)), 1e-4)
        ext = r + thick * 0.5
        return abs(ext * t.sx), abs(ext * t.sy)
    if n.type == "gaussian2d":
        return abs(float(p.get("sx", 0.25)) * 1.5 * t.sx), abs(float(p.get("sy", 0.25)) * 1.5 * t.sy)
    if n.type == "text":
        return float(p.get("box_w", 0.8)) * 0.5, float(p.get("size", 0.08)) * 0.8
    return abs(0.2 * t.sx), abs(0.2 * t.sy)


def resolve_layout_transforms(scene: SceneGraph) -> tuple[SceneGraph, list[np.ndarray]]:
    """Resolve polar coords, relative layouts, and hierarchical world Mat3x3s."""
    sc = scene.model_copy(deep=True)
    id_to_idx = {n.id: i for i, n in enumerate(sc.nodes)}

    for n in sc.nodes:
        if n.transform.polar_r is not None and n.transform.polar_theta_deg is not None:
            rad = math.radians(n.transform.polar_theta_deg)
            n.transform.tx += n.transform.polar_r * math.cos(rad)
            n.transform.ty += n.transform.polar_r * math.sin(rad)
            n.transform.polar_r = None
            n.transform.polar_theta_deg = None

    for _ in range(4):
        changed = False
        snap = [n.model_copy(deep=True) for n in sc.nodes]
        for i, sn in enumerate(snap):
            if not sn.layout or not sn.layout.relation or sn.layout.target not in id_to_idx:
                continue
            ti = id_to_idx[sn.layout.target]
            if ti == i:
                continue
            tgt = snap[ti]
            tw, th = _estimate_half_extents(tgt)
            sw, sh = _estimate_half_extents(sn)
            gap = sn.layout.gap
            nx, ny = sn.transform.tx, sn.transform.ty
            rel = sn.layout.relation
            if rel == "below":
                nx, ny = tgt.transform.tx, tgt.transform.ty - th - gap - sh
            elif rel == "above":
                nx, ny = tgt.transform.tx, tgt.transform.ty + th + gap + sh
            elif rel == "left_of":
                nx, ny = tgt.transform.tx - tw - gap - sw, tgt.transform.ty
            elif rel == "right_of":
                nx, ny = tgt.transform.tx + tw + gap + sw, tgt.transform.ty
            elif rel == "center_in":
                nx, ny = tgt.transform.tx, tgt.transform.ty
            if abs(sc.nodes[i].transform.tx - nx) > 1e-5 or abs(sc.nodes[i].transform.ty - ny) > 1e-5:
                sc.nodes[i].transform.tx = nx
                sc.nodes[i].transform.ty = ny
                changed = True
        if not changed:
            break

    cache: list[np.ndarray | None] = [None] * len(sc.nodes)

    def get_world(idx: int) -> np.ndarray:
        if cache[idx] is not None:
            return cache[idx]  # type: ignore[return-value]
        n = sc.nodes[idx]
        loc = _mat3_trs(n.transform.tx, n.transform.ty, n.transform.rot_deg, n.transform.sx, n.transform.sy)
        world = get_world(id_to_idx[n.parent]) @ loc if n.parent else loc
        cache[idx] = world
        return world

    worlds = [get_world(i) for i in range(len(sc.nodes))]
    return sc, worlds


def _to_local(wx: np.ndarray, wy: np.ndarray, inv: np.ndarray, node: NodeDef) -> tuple[np.ndarray, np.ndarray]:
    mx = np.abs(wx) if (node.csg and node.csg.mirror_x) else wx
    lx = inv[0, 0] * mx + inv[0, 1] * wy + inv[0, 2]
    ly = inv[1, 0] * mx + inv[1, 1] * wy + inv[1, 2]
    if node.csg:
        if node.csg.repeat_x > 1e-4:
            r = node.csg.repeat_x
            lx = (lx + 0.5 * r) % r - 0.5 * r
        if node.csg.repeat_y > 1e-4:
            r = node.csg.repeat_y
            ly = (ly + 0.5 * r) % r - 0.5 * r
    return lx, ly


def _sd_box(lx: np.ndarray, ly: np.ndarray, bx: float, by: float) -> np.ndarray:
    dx = np.abs(lx) - bx
    dy = np.abs(ly) - by
    return np.hypot(np.maximum(dx, 0.0), np.maximum(dy, 0.0)) + np.minimum(np.maximum(dx, dy), 0.0)


def _sd_capsule(lx: np.ndarray, ly: np.ndarray, ax: float, ay: float, bx: float, by: float, r: float) -> np.ndarray:
    pax, pay = lx - ax, ly - ay
    bax, bay = bx - ax, by - ay
    denom = max(bax * bax + bay * bay, 1e-6)
    h = np.clip((pax * bax + pay * bay) / denom, 0.0, 1.0)
    return np.hypot(pax - bax * h, pay - bay * h) - r


def _eval_sdf_world(
    node: NodeDef,
    inv: np.ndarray,
    scale_est: float,
    wx: np.ndarray,
    wy: np.ndarray,
    seed: float,
) -> np.ndarray | None:
    lx, ly = _to_local(wx, wy, inv, node)
    p = node.params
    t = node.type
    if t == "sdf_circle":
        d = np.hypot(lx, ly) - max(float(p.get("r", 0.25)), 1e-4)
    elif t == "sdf_ring":
        ra = max(float(p.get("r", 0.35)), 1e-4)
        rb = max(float(p.get("thickness", 0.04)), 1e-4) * 0.5
        d = np.abs(np.hypot(lx, ly) - ra) - rb
    elif t == "sdf_arc":
        ra = max(float(p.get("r", 0.35)), 1e-4)
        rb = max(float(p.get("thickness", 0.04)), 1e-4) * 0.5
        start_deg = float(p.get("start_deg", 0.0))
        end_deg = float(p.get("end_deg", 180.0))
        diff = end_deg - start_deg
        raw_span = diff % 360.0
        span = 360.0 if (raw_span == 0.0 and abs(diff) > 1e-6) else raw_span
        half_span = min(max(math.radians(span * 0.5), 1e-4), math.pi)
        mid_rad = math.radians(start_deg + span * 0.5)
        rot_rad = mid_rad - math.pi * 0.5
        c_rot, s_rot = math.cos(rot_rad), math.sin(rot_rad)
        sc_x, sc_y = math.sin(half_span), math.cos(half_span)
        qx = np.abs(lx * c_rot + ly * s_rot)
        qy = -lx * s_rot + ly * c_rot
        d_cap = np.hypot(qx - ra * sc_x, qy - ra * sc_y) - rb
        d_band = np.abs(np.hypot(qx, qy) - ra) - rb
        d = np.where(sc_y * qx > sc_x * qy, d_cap, d_band)
    elif t == "sdf_box":
        d = _sd_box(lx, ly, max(float(p.get("w", 0.4)), 1e-4) * 0.5, max(float(p.get("h", 0.25)), 1e-4) * 0.5)
    elif t == "sdf_rbox":
        bx = max(float(p.get("w", 0.4)), 1e-4) * 0.5
        by = max(float(p.get("h", 0.25)), 1e-4) * 0.5
        r = min(max(float(p.get("corner", 0.05)), 0.0), bx, by)
        d = _sd_box(lx, ly, max(bx - r, 0.0), max(by - r, 0.0)) - r
    elif t == "sdf_capsule":
        d = _sd_capsule(
            lx,
            ly,
            float(p.get("ax", -0.2)),
            float(p.get("ay", 0.0)),
            float(p.get("bx", 0.2)),
            float(p.get("by", 0.0)),
            max(float(p.get("r", 0.04)), 1e-4),
        )
    elif t == "sdf_ellipse":
        rx = max(float(p.get("rx", 0.3)), 1e-4)
        ry = max(float(p.get("ry", 0.2)), 1e-4)
        k0 = np.hypot(lx / rx, ly / ry)
        k1 = np.maximum(np.hypot(lx / (rx * rx), ly / (ry * ry)), 1e-6)
        d = k0 * (k0 - 1.0) / k1
    elif t == "sdf_star":
        r = max(float(p.get("r", 0.25)), 1e-4)
        inner = min(max(float(p.get("inner", 0.45)), 0.05), 0.99)
        pts = max(float(p.get("points", 5)), 3.0)
        an = math.pi / pts
        ang = (np.arctan2(ly, lx) + an) % (2.0 * an) - an
        rad = np.hypot(lx, ly)
        px = rad * np.cos(ang)
        py = rad * np.abs(np.sin(ang))
        ax, ay = r, 0.0
        bx, by = r * inner * math.cos(an), r * inner * math.sin(an)
        abx, aby = bx - ax, by - ay
        apx, apy = px - ax, py - ay
        h = np.clip((apx * abx + apy * aby) / max(abx * abx + aby * aby, 1e-6), 0.0, 1.0)
        dist = np.hypot(apx - abx * h, apy - aby * h)
        cross = abx * apy - aby * apx
        d = np.where(cross < 0.0, dist, -dist)
    elif t == "sdf_polygon":
        verts = p.get("points", [])
        if not isinstance(verts, list) or len(verts) < 3:
            return None
        v = np.array(verts[:32], dtype=np.float32)
        n = len(v)
        d2 = (lx - v[0, 0]) ** 2 + (ly - v[0, 1]) ** 2
        s = np.ones_like(lx, dtype=np.float32)
        j = n - 1
        for i in range(n):
            ex, ey = v[j, 0] - v[i, 0], v[j, 1] - v[i, 1]
            wx_v, wy_v = lx - v[i, 0], ly - v[i, 1]
            denom = max(ex * ex + ey * ey, 1e-8)
            tt = np.clip((wx_v * ex + wy_v * ey) / denom, 0.0, 1.0)
            bx_v, by_v = wx_v - ex * tt, wy_v - ey * tt
            d2 = np.minimum(d2, bx_v * bx_v + by_v * by_v)
            c1 = ly >= v[i, 1]
            c2 = ly < v[j, 1]
            c3 = ex * wy_v > ey * wx_v
            flip = (c1 & c2 & c3) | (~c1 & ~c2 & ~c3)
            s = np.where(flip, -s, s)
            j = i
        d = s * np.sqrt(d2)
    elif t == "bezier":
        ax, ay = float(p.get("ax", -0.3)), float(p.get("ay", -0.1))
        bx, by = float(p.get("bx", 0.0)), float(p.get("by", 0.25))
        cx, cy = float(p.get("cx", 0.3)), float(p.get("cy", -0.1))
        w = max(float(p.get("width", 0.03)), 1e-4)
        min_d = np.full_like(lx, 1e6, dtype=np.float32)
        px0, py0 = ax, ay
        for i in range(1, 17):
            tt = i / 16.0
            u = 1.0 - tt
            nx = u * u * ax + 2.0 * u * tt * bx + tt * tt * cx
            ny = u * u * ay + 2.0 * u * tt * by + tt * tt * cy
            min_d = np.minimum(min_d, _sd_capsule(lx, ly, px0, py0, nx, ny, 0.0))
            px0, py0 = nx, ny
        d = min_d - w * 0.5
    elif t == "fbm_ridge":
        base_y = float(p.get("base_y", -0.2))
        amp = max(float(p.get("amp", 0.3)), 0.0)
        freq = max(float(p.get("freq", 2.2)), 0.1)
        octaves = int(p.get("octaves", 5))
        n_seed = float(p.get("seed", seed))
        ridge = bool(p.get("ridge", True))
        bot_y = float(p.get("bottom_y", -1.5))
        h_curve = base_y + (_fbm1d(lx * freq + n_seed * 0.13, octaves, n_seed, ridge) - 0.5) * 2.0 * amp
        d = np.maximum(ly - h_curve, bot_y - ly)
    else:
        return None
    return (d * scale_est).astype(np.float32)


def _blend_rgb(dst: np.ndarray, src: np.ndarray, a: np.ndarray | float, mode: str) -> np.ndarray:
    alpha = np.clip(a, 0.0, 1.0)
    if np.ndim(alpha) == 2:
        alpha = alpha[..., None]
    d = np.maximum(dst, 0.0)
    s = np.maximum(src, 0.0)
    m = (mode or "normal").strip().lower()
    if m == "multiply":
        b = d * np.clip(s, 0.0, 1.0)
    elif m == "screen":
        b = 1.0 - (1.0 - np.clip(d, 0.0, 1.0)) * (1.0 - np.clip(s, 0.0, 1.0))
    elif m == "overlay":
        dc = np.clip(d, 0.0, 1.0)
        sc = np.clip(s, 0.0, 1.0)
        b = np.where(dc < 0.5, 2.0 * dc * sc, 1.0 - 2.0 * (1.0 - dc) * (1.0 - sc))
    elif m in ("add", "linear_dodge"):
        b = d + s
    elif m == "soft_light":
        dc = np.clip(d, 0.0, 1.0)
        sc = np.clip(s, 0.0, 1.0)
        b = (1.0 - 2.0 * sc) * dc * dc + 2.0 * sc * dc
    else:
        b = s
    return d + (b - d) * alpha


def _eval_procedural_surface(tex: str, lx: np.ndarray, ly: np.ndarray, scale: float, seed: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s = max(float(scale), 0.5)
    x = lx * s
    y = ly * s
    t = (tex or "none").strip().lower()
    if t == "leather":
        ix, iy = np.floor(x), np.floor(y)
        fx, fy = x - ix, y - iy
        min_d = np.full_like(x, 2.0, dtype=np.float32)
        for oy in (-1, 0, 1):
            for ox in (-1, 0, 1):
                cx, cy = ix + ox, iy + oy
                jx = _hash21(cx, cy, seed) * 0.72 + 0.14
                jy = _hash21(cx + 19.3, cy + 7.1, seed) * 0.72 + 0.14
                d = np.hypot(ox + jx - fx, oy + jy - fy)
                min_d = np.minimum(min_d, d)
        h = (1.0 - np.clip(min_d, 0.0, 1.0)) ** 0.65 + _fbm2d(x * 2.2, y * 2.2, 2, seed + 3.0) * 0.15
        return 0.86 + h * 0.22, (0.5 - h) * 0.18, h
    if t == "metal":
        h = _fbm2d(x * 0.35, y * 14.0, 3, seed) * 0.8 + _hash21(x * 2.0, y * 26.0, seed) * 0.18
        return 0.88 + h * 0.24, (0.5 - h) * 0.22, h
    if t == "marble":
        warp = _fbm2d(x * 0.65, y * 0.65, 4, seed) * 3.2
        vein = (np.sin(x * 1.15 + y * 0.55 + warp) * 0.5 + 0.5) ** 0.45
        return 0.76 + vein * 0.30, (1.0 - vein) * 0.14, vein
    if t == "carbon":
        checker = ((np.floor(x).astype(np.int32) + np.floor(y).astype(np.int32)) & 1) == 0
        uv = np.where(checker, np.abs(np.mod(x + y * 0.12, 1.0)), np.abs(np.mod(y - x * 0.12, 1.0)))
        h = np.clip(np.sin(uv * math.pi), 0.0, 1.0)
        return 0.78 + h * 0.32, (0.5 - h) * 0.24, h
    if t == "water":
        w1 = _fbm2d(x * 0.85, y * 0.85, 3, seed)
        w2 = (np.sin(x * 2.2 + w1 * 4.5) * np.cos(y * 2.0 - w1 * 3.8)) * 0.5 + 0.5
        h = w1 * 0.55 + w2 * 0.45
        return 0.88 + h * 0.26, -0.10 * h, h
    if t == "wood":
        warp = _fbm2d(x * 0.45, y * 0.18, 3, seed) * 2.4
        rings = np.sin((x * 1.8 + warp) * math.pi) * 0.5 + 0.5
        return 0.72 + rings * 0.36, (0.5 - rings) * 0.16, rings
    if t == "fabric":
        wx_f = np.sin(x * math.pi * 2.0) * 0.5 + 0.5
        wy_f = np.sin(y * math.pi * 2.0) * 0.5 + 0.5
        h = np.clip(wx_f * 0.55 + wy_f * 0.45, 0.0, 1.0)
        return 0.84 + h * 0.24, 0.12 + (1.0 - h) * 0.10, h
    ones = np.ones_like(x, dtype=np.float32)
    zeros = np.zeros_like(x, dtype=np.float32)
    return ones, zeros, zeros


def _apply_cinema_postfx_np(rgb: np.ndarray, depth: np.ndarray, sc: SceneGraph) -> np.ndarray:
    h, w, _ = rgb.shape
    out = rgb.astype(np.float32, copy=True)
    dof = min(max(float(sc.meta.dof), 0.0), 1.0)
    if dof > 0.001:
        focus_z = min(max(float(sc.meta.focus_z), 0.0), 1.0)
        coc = np.clip(np.abs(depth - focus_z) * dof * 2.2, 0.0, 1.0)
        max_r = min(max(h * 0.014 * dof, 1.0), 8.0)
        golden = 2.3999632
        acc = out.copy()
        wsum = np.ones((h, w, 1), dtype=np.float32)
        for i in range(1, 9):
            frac = math.sqrt(i / 8.0)
            theta = i * golden
            dx = int(round(math.cos(theta) * max_r * frac))
            dy = int(round(math.sin(theta) * max_r * frac))
            shifted = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            wt = (coc * 0.75)[..., None]
            acc += shifted * wt
            wsum += wt
        out = np.where(coc[..., None] > 0.04, acc / wsum, out)

    bloom = min(max(float(sc.meta.bloom), 0.0), 2.0)
    if bloom > 0.01:
        thresh = min(max(float(sc.meta.bloom_threshold), 0.1), 3.0)
        lum = 0.2126 * out[..., 0] + 0.7152 * out[..., 1] + 0.0722 * out[..., 2]
        knee = 0.25
        soft = np.clip(lum - thresh + knee, 0.0, 2.0 * knee)
        contrib = (soft * soft) / (4.0 * knee + 1e-5)
        bw = np.clip(np.maximum(lum - thresh, contrib) / np.maximum(lum, 1e-4), 0.0, 1.5)
        bright = out * bw[..., None]
        rad = int(min(max(round((h / 128.0) * (1.0 + bloom * 0.45)), 2), 10))
        sigma = max(rad * 0.45, 1.0)
        ks = np.exp(-((np.arange(-rad, rad + 1, dtype=np.float32)) ** 2) / (2.0 * sigma * sigma))
        ks /= ks.sum()
        temp = np.zeros_like(bright)
        for i, kw in enumerate(ks):
            off = i - rad
            temp += np.roll(bright, off, axis=1) * kw
        blurred = np.zeros_like(bright)
        for i, kw in enumerate(ks):
            off = i - rad
            blurred += np.roll(temp, off, axis=0) * kw
        out = out + blurred * (bloom * 0.55)

    exp_v = min(max(float(sc.meta.exposure), 0.05), 8.0)
    tm = (sc.meta.tonemap or "none").strip().lower()
    if tm == "aces":
        v = np.maximum(out * exp_v, 0.0)
        out = np.clip((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), 0.0, 1.0)
    elif tm == "reinhard":
        v = np.maximum(out * exp_v, 0.0)
        out = np.clip(v / (1.0 + v), 0.0, 1.0)
    elif abs(exp_v - 1.0) > 0.001:
        out = np.clip(out * exp_v, 0.0, 1.0)
    else:
        out = np.clip(out, 0.0, 1.0)
    return out


def render_numpy(scene: SceneGraph, width: int, height: int) -> dict[str, Any]:
    start = time.perf_counter()
    sc, worlds = resolve_layout_transforms(scene)
    aspect = float(width) / float(height)

    xs = ((np.arange(width, dtype=np.float32) + 0.5) / width * 2.0 - 1.0) * aspect
    ys = 1.0 - (np.arange(height, dtype=np.float32) + 0.5) / height * 2.0
    wx, wy = np.meshgrid(xs, ys)

    bg = parse_color_rgba(sc.meta.background, sc.palette, (0.043, 0.063, 0.125, 1.0))
    rgb = np.empty((height, width, 3), dtype=np.float32)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = bg[0], bg[1], bg[2]
    depth = np.zeros((height, width), dtype=np.float32)
    normals = np.zeros((height, width, 3), dtype=np.float32)
    normals[..., 2] = 1.0
    masks = np.zeros((height, width), dtype=np.uint32)

    lights: list[LightDef] = sc.lights or [
        LightDef(x=0.35, y=0.55, z=0.9, color="#ffffff", intensity=0.95, radius=1.5, kind="directional")
    ]
    light_cols = [parse_color_rgba(l.color, sc.palette, (1.0, 1.0, 1.0, 1.0))[:3] for l in lights]

    invs = []
    scales = []
    for w_mat in worlds:
        try:
            invs.append(np.linalg.inv(w_mat).astype(np.float32))
        except np.linalg.LinAlgError:
            invs.append(np.eye(3, dtype=np.float32))
        sx = math.hypot(float(w_mat[0, 0]), float(w_mat[1, 0]))
        sy = math.hypot(float(w_mat[0, 1]), float(w_mat[1, 1]))
        scales.append(max(min(sx, sy), 1e-4))

    id_to_orig_idx = {n.id: i for i, n in enumerate(sc.nodes)}
    order = sorted(range(len(sc.nodes)), key=lambda i: (sc.nodes[i].z, i))
    ambient = min(max(sc.meta.ambient, 0.0), 1.5)
    bloom = min(max(sc.meta.bloom, 0.0), 2.0)

    for oi in order:
        n = sc.nodes[oi]
        if n.visible <= 0.0 or n.type == "text":
            continue
        mask_id = oi + 1
        mat = sc.materials[n.material] if (n.material is not None and 0 <= n.material < len(sc.materials)) else MaterialDef()
        fill = parse_color_rgba(n.fill, sc.palette, (0.9, 0.9, 0.95, 1.0))
        has_fill2 = bool(n.fill2 and str(n.fill2).strip())
        fill2 = parse_color_rgba(n.fill2, sc.palette, tuple(fill.tolist())) if has_fill2 else fill
        opacity = min(max(float(fill[3]) * mat.opacity, 0.0), 1.0)
        if opacity <= 0.001:
            continue

        if has_fill2:
            ang = math.radians(float(n.params.get("angle", n.grad_angle_deg)) if n.type == "bg_grad" else n.grad_angle_deg)
            t_g = np.clip((wx * math.cos(ang) + wy * math.sin(ang)) * 0.5 + 0.5, 0.0, 1.0)[..., None]
            base_rgb = fill[:3] * (1.0 - t_g) + fill2[:3] * t_g
        else:
            base_rgb = fill[:3][None, None, :]

        if n.type == "bg_grad":
            rgb = _blend_rgb(rgb, base_rgb, opacity, n.blend)
            if opacity > 0.5:
                depth = np.maximum(depth, min(max(n.z, 0.0), 1.0) * 0.05)
                masks[...] = mask_id
        elif n.type == "diffusion_curve":
            lx, ly = _to_local(wx, wy, invs[oi], n)
            p = n.params
            ax, ay = float(p.get("ax", -0.4)), float(p.get("ay", 0.0))
            bx, by = float(p.get("bx", 0.0)), float(p.get("by", 0.35))
            cx, cy = float(p.get("cx", 0.4)), float(p.get("cy", 0.0))
            blur = min(max(float(p.get("blur", 0.28)), 0.02), 2.0)
            min_d = np.full_like(lx, 1e6, dtype=np.float32)
            best_s = np.zeros_like(lx, dtype=np.float32)
            px0, py0 = ax, ay
            for si in range(1, 17):
                tt = si / 16.0
                u = 1.0 - tt
                nx_b = u * u * ax + 2.0 * u * tt * bx + tt * tt * cx
                ny_b = u * u * ay + 2.0 * u * tt * by + tt * tt * cy
                ex, ey = nx_b - px0, ny_b - py0
                apx, apy = lx - px0, ly - py0
                denom = max(ex * ex + ey * ey, 1e-8)
                hh = np.clip((apx * ex + apy * ey) / denom, 0.0, 1.0)
                dd = np.hypot(apx - ex * hh, apy - ey * hh)
                signed_d = np.where(ex * apy - ey * apx >= 0.0, dd, -dd)
                better = dd < min_d
                min_d = np.where(better, dd, min_d)
                best_s = np.where(better, signed_d, best_s)
                px0, py0 = nx_b, ny_b
            w_dist = min_d * scales[oi]
            inf = np.clip(np.exp(-(w_dist * w_dist) / (blur * blur)), 0.0, 1.0)
            side_t = _smoothstep(-blur * 0.45, blur * 0.45, best_s * scales[oi])[..., None]
            dcol = fill[:3][None, None, :] * (1.0 - side_t) + fill2[:3][None, None, :] * side_t
            a = np.clip(inf * opacity, 0.0, 1.0)
            rgb = _blend_rgb(rgb, dcol, a, n.blend)
            hit = a > 0.35
            depth = np.where(hit, np.maximum(depth, min(max(n.z, 0.0), 1.0)), depth)
            masks = np.where(hit, mask_id, masks)
        elif n.type == "gaussian2d":
            lx, ly = _to_local(wx, wy, invs[oi], n)
            sx = max(float(n.params.get("sx", 0.25)), 1e-3)
            sy = max(float(n.params.get("sy", 0.25)), 1e-3)
            rot = math.radians(float(n.params.get("rot_deg", 0.0)))
            amp = min(max(float(n.params.get("amplitude", 1.0)), 0.0), 4.0)
            c, s = math.cos(rot), math.sin(rot)
            rx = lx * c + ly * s
            ry = -lx * s + ly * c
            e = np.clip(-0.5 * ((rx / sx) ** 2 + (ry / sy) ** 2), -20.0, 0.0)
            g = np.where(e > -12.0, np.clip(amp * np.exp(e), 0.0, 1.0), 0.0)
            a = np.clip(g * opacity, 0.0, 1.0)
            add_e = max(mat.emissive, 0.0) * 0.35
            rgb = np.clip(rgb * (1.0 - a[..., None]) + base_rgb * (a + add_e * g)[..., None], 0.0, 1.0)
            hit = a > 0.25
            depth = np.where(hit, np.maximum(depth, min(max(n.z, 0.0), 1.0)), depth)
            masks = np.where(hit, mask_id, masks)
        elif n.type == "noise_field":
            lx, ly = _to_local(wx, wy, invs[oi], n)
            freq = max(float(n.params.get("freq", 3.5)), 0.1)
            octaves = int(n.params.get("octaves", 4))
            n_seed = float(n.params.get("seed", sc.meta.seed))
            thresh = float(n.params.get("threshold", 0.45))
            sa = min(max(float(n.params.get("scale_alpha", 0.65)), 0.0), 1.0)
            mode = str(n.params.get("mode", "mist"))
            y_min = float(n.params.get("y_min", -10.0))
            y_max = float(n.params.get("y_max", 10.0))
            if mode == "ripple":
                v = _fbm2d(lx * freq, ly * freq * 3.0, octaves, n_seed)
                wave = (np.sin(ly * freq * 9.0 + v * 4.0) * 0.5 + 0.5) ** 2
                nf = _smoothstep(thresh - 0.15, thresh + 0.25, wave) * sa
            elif mode == "grain":
                nf = _hash21(lx * freq * 120.0, ly * freq * 120.0, n_seed) * sa
            else:
                v = _fbm2d(lx * freq, ly * freq, octaves, n_seed)
                nf = _smoothstep(thresh - 0.18, thresh + 0.22, v) * sa
            nf = np.where((wy >= y_min) & (wy <= y_max), nf, 0.0)
            a = np.clip(nf * opacity, 0.0, 1.0)
            rgb = rgb * (1.0 - a[..., None]) + base_rgb * a[..., None]
            hit = a > 0.35
            depth = np.where(hit, np.maximum(depth, min(max(n.z, 0.0), 1.0)), depth)
            masks = np.where(hit, mask_id, masks)
        else:
            d = _eval_sdf_world(n, invs[oi], scales[oi], wx, wy, float(sc.meta.seed))
            if d is None:
                continue
            csg_target = None
            if n.csg and n.csg.target and n.csg.target in id_to_orig_idx and n.csg.op in ("smooth_union", "smin", "subtract", "diff", "intersect", "union"):
                ti = id_to_orig_idx[n.csg.target]
                csg_target = (sc.nodes[ti], invs[ti], scales[ti])
                td = _eval_sdf_world(csg_target[0], csg_target[1], csg_target[2], wx, wy, float(sc.meta.seed))
                if td is not None:
                    if n.csg.op in ("smooth_union", "smin"):
                        k = max(n.csg.k, 1e-6)
                        hh = np.maximum(k - np.abs(d - td), 0.0) / k
                        d = np.minimum(d, td) - hh * hh * k * 0.25
                    elif n.csg.op in ("subtract", "diff"):
                        d = np.maximum(d, -td)
                    elif n.csg.op == "intersect":
                        d = np.maximum(d, td)
                    elif n.csg.op == "union":
                        d = np.minimum(d, td)

            elev = max(mat.elevation, 0.0)
            if elev > 0.01:
                sd = _eval_sdf_world(
                    n, invs[oi], scales[oi], wx - 0.025 * elev, wy + 0.032 * elev, float(sc.meta.seed)
                )
                if sd is not None:
                    sh_w = 0.04 + 0.14 * elev
                    sh = np.where(d > 0.0, (1.0 - _smoothstep(0.0, sh_w, sd)) * 0.36 * elev * opacity, 0.0)
                    rgb *= (1.0 - sh)[..., None]

            if mat.emissive > 0.01:
                glow_r = max(0.12 + 0.16 * (mat.emissive + bloom * 0.5), 0.05)
                glow = np.where(d > 0.0, np.exp(-np.maximum(d, 0.0) / glow_r) * mat.emissive * 0.42 * opacity, 0.0)
                rgb = np.clip(rgb + base_rgb * glow[..., None], 0.0, 1.0)

            soft = max(n.softness, 1.5 / height)
            cov = 1.0 - _smoothstep(-soft * 0.5, soft * 0.5, d)
            active = cov > 0.002
            if not np.any(active):
                continue

            if elev > 0.001:
                eps = 0.006

                def eval_at(qx: np.ndarray, qy: np.ndarray) -> np.ndarray:
                    vd = _eval_sdf_world(n, invs[oi], scales[oi], qx, qy, float(sc.meta.seed))
                    assert vd is not None
                    if csg_target is not None and n.csg is not None:
                        td2 = _eval_sdf_world(csg_target[0], csg_target[1], csg_target[2], qx, qy, float(sc.meta.seed))
                        if td2 is not None:
                            if n.csg.op in ("smooth_union", "smin"):
                                k2 = max(n.csg.k, 1e-6)
                                hh2 = np.maximum(k2 - np.abs(vd - td2), 0.0) / k2
                                vd = np.minimum(vd, td2) - hh2 * hh2 * k2 * 0.25
                            elif n.csg.op in ("subtract", "diff"):
                                vd = np.maximum(vd, -td2)
                            elif n.csg.op == "intersect":
                                vd = np.maximum(vd, td2)
                            elif n.csg.op == "union":
                                vd = np.minimum(vd, td2)
                    return vd

                gx = (eval_at(wx + eps, wy) - eval_at(wx - eps, wy)) / (2.0 * eps)
                gy = (eval_at(wx, wy + eps) - eval_at(wx, wy - eps)) / (2.0 * eps)
                bevel = max(mat.bevel, 0.015)
                slope = np.abs(np.clip(-d / bevel, 0.0, 1.0) - 1.0) ** 0.7 * elev * 2.2
                nx = gx * slope
                ny = gy * slope
                nz = np.ones_like(nx)
                nlen = np.maximum(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-5)
                nvec = np.stack([nx / nlen, ny / nlen, nz / nlen], axis=-1)
            else:
                nvec = np.zeros((height, width, 3), dtype=np.float32)
                nvec[..., 2] = 1.0

            albedo = base_rgb
            rough_delta = 0.0
            if (mat.texture or "none").strip().lower() != "none":
                lx_t, ly_t = _to_local(wx, wy, invs[oi], n)
                ts = max(float(mat.tex_scale), 0.5)
                a_mul, r_d, h_c = _eval_procedural_surface(mat.texture, lx_t, ly_t, ts, float(sc.meta.seed))
                albedo = np.clip(base_rgb * a_mul[..., None], 0.0, 1.5)
                rough_delta = r_d
                bump_amt = min(max(float(mat.bump), 0.0), 2.0)
                if bump_amt > 0.001:
                    beps = 0.012 / max(ts, 1.0)
                    _, _, hx_b = _eval_procedural_surface(mat.texture, lx_t + beps, ly_t, ts, float(sc.meta.seed))
                    _, _, hy_b = _eval_procedural_surface(mat.texture, lx_t, ly_t + beps, ts, float(sc.meta.seed))
                    nx_b = nvec[..., 0] - (hx_b - h_c) * bump_amt * 1.6
                    ny_b = nvec[..., 1] - (hy_b - h_c) * bump_amt * 1.6
                    nz_b = nvec[..., 2]
                    blen = np.maximum(np.sqrt(nx_b * nx_b + ny_b * ny_b + nz_b * nz_b), 1e-5)
                    nvec = np.stack([nx_b / blen, ny_b / blen, nz_b / blen], axis=-1)

            use_hdr = (
                sc.meta.dof > 0.001
                or sc.meta.bloom > 0.01
                or (sc.meta.tonemap or "none").strip().lower() != "none"
                or abs(float(sc.meta.exposure) - 1.0) > 0.001
            )
            if elev > 0.001 or mat.emissive > 0.001:
                rough = np.clip(mat.roughness + rough_delta, 0.05, 1.0)
                metal = min(max(mat.metallic, 0.0), 1.0)
                spec_pow = np.clip(2.0 / (rough * rough) - 1.5, 4.0, 96.0)
                shaded = np.broadcast_to(albedo, (height, width, 3)).copy() * ambient
                for li, ldef in enumerate(lights):
                    lcol = light_cols[li]
                    if ldef.kind == "directional":
                        ll = max(math.sqrt(ldef.x**2 + ldef.y**2 + max(ldef.z, 0.05) ** 2), 1e-5)
                        lx_v, ly_v, lz_v = ldef.x / ll, ldef.y / ll, max(ldef.z, 0.05) / ll
                        atten = 1.0
                    else:
                        dx_v = ldef.x - wx
                        dy_v = ldef.y - wy
                        dz_v = max(ldef.z, 0.05)
                        dist = np.maximum(np.sqrt(dx_v**2 + dy_v**2 + dz_v**2), 1e-5)
                        lx_v, ly_v, lz_v = dx_v / dist, dy_v / dist, dz_v / dist
                        atten = np.clip(1.0 / (1.0 + (dist / max(ldef.radius, 0.1)) ** 2), 0.0, 1.0)
                    ndl = np.maximum(nvec[..., 0] * lx_v + nvec[..., 1] * ly_v + nvec[..., 2] * lz_v, 0.0)
                    hx_v, hy_v, hz_v = lx_v, ly_v, lz_v + 1.0
                    hlen = np.maximum(np.sqrt(hx_v**2 + hy_v**2 + hz_v**2), 1e-5)
                    ndh = np.maximum((nvec[..., 0] * hx_v + nvec[..., 1] * hy_v + nvec[..., 2] * hz_v) / hlen, 0.0)
                    spec = (ndh**spec_pow) * (0.18 + 0.65 * metal) * (1.0 - rough * 0.65)
                    energy = ldef.intensity * atten
                    diff_s = 1.0 - 0.55 * metal
                    spec_col = albedo * metal + (1.0 - metal)
                    if isinstance(energy, np.ndarray):
                        e3 = energy[..., None]
                    else:
                        e3 = energy
                    shaded += (albedo * (ndl * diff_s)[..., None] + spec_col * spec[..., None]) * lcol[None, None, :] * e3
                rim = ((1.0 - np.maximum(nvec[..., 2], 0.0)) ** 2.4) * 0.22 * min(elev, 1.0)
                cap = 4.0 if use_hdr else 1.0
                shaded = np.clip(shaded + albedo * rim[..., None] + albedo * mat.emissive * 0.65, 0.0, cap)
            else:
                shaded = albedo

            a = np.clip(cov * opacity, 0.0, 1.0)
            rgb = _blend_rgb(rgb, shaded, a, n.blend)
            hit = (cov > 0.5) & (opacity > 0.05)
            depth = np.where(hit, min(max(n.z, 0.0), 1.0), depth)
            normals = np.where(hit[..., None], nvec, normals)
            masks = np.where(hit, mask_id, masks)

    if sc.meta.vignette > 0.001:
        nx = wx / max(aspect, 1e-4)
        d_vig = np.hypot(nx, wy)
        vig = 1.0 - (np.clip(d_vig * 0.68, 0.0, 1.0) ** 1.8) * min(max(sc.meta.vignette, 0.0), 1.0)
        rgb *= vig[..., None]
    if sc.meta.grain > 0.001:
        g = (_hash21(wx * 512.0, wy * 512.0, float(sc.meta.seed)) - 0.5) * min(max(sc.meta.grain, 0.0), 0.25)
        rgb = np.clip(rgb + g[..., None], 0.0, 1.0)

    if (
        sc.meta.dof > 0.001
        or sc.meta.bloom > 0.01
        or (sc.meta.tonemap or "none").strip().lower() != "none"
        or abs(float(sc.meta.exposure) - 1.0) > 0.001
    ):
        rgb = _apply_cinema_postfx_np(rgb, depth, sc)

    rgba_out = np.empty((height, width, 4), dtype=np.uint8)
    rgba_out[..., :3] = (np.clip(rgb, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    rgba_out[..., 3] = 255
    normals_out = (np.clip(normals * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)

    counts = [int(np.sum(masks == (i + 1))) for i in range(len(sc.nodes))]
    render_ms = (time.perf_counter() - start) * 1000.0
    return {
        "width": width,
        "height": height,
        "rgba": rgba_out,
        "depth": depth,
        "normals": normals_out,
        "masks": masks,
        "backend_used": "python-numpy",
        "render_ms": render_ms,
        "warnings": [],
        "node_pixel_counts": counts,
    }
