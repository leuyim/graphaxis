"""Secure zero-dependency SVG -> GraphAxis Cartesian IR (`.gax`) importer.

OWASP protections:
- Hard input cap (2 MiB).
- Blocks `<!DOCTYPE`, `<!ENTITY`, `<!ELEMENT` pre-parse (100% immune to XXE / Billion Laughs).
- Strips `<script>`, `<foreignObject>`, `<iframe>`, `<object>`, `<embed>`, `<style>`, event handlers.
- Caps node count (default 512, max 1024) and polygon vertices (max 32 via uniform decimation).
"""

from __future__ import annotations

import math
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from ..ir.parser import scene_to_gax
from ..ir.schema import MAX_POLY_VERTS, MaterialDef, NodeDef, SceneGraph, SceneMeta, Transform2D

_MAX_SVG_BYTES = 2 * 1024 * 1024
_MAX_XML_DEPTH = 64
_DANGEROUS_DTD_RE = re.compile(r"<!\s*(?:DOCTYPE|ENTITY|ELEMENT|ATTLIST)\b", re.IGNORECASE)
_STRIP_TAGS = frozenset({"script", "foreignobject", "iframe", "object", "embed", "style", "image", "feimage", "a"})
_HEX_RE = re.compile(r"^#([0-9a-fA-F]{3}|[0-9a-fA-F]{4}|[0-9a-fA-F]{6}|[0-9a-fA-F]{8})$")
_RGB_RE = re.compile(r"^rgba?\(\s*([0-9.]+%?)\s*,\s*([0-9.]+%?)\s*,\s*([0-9.]+%?)(?:\s*,\s*([0-9.]+))?\s*\)$", re.IGNORECASE)
_URL_REF_RE = re.compile(r"url\(\s*#([^)\s]+)\s*\)", re.IGNORECASE)
_TRANSFORM_RE = re.compile(r"([a-zA-Z]+)\s*\(([^)]*)\)")
_NUM_RE = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")

_NAMED_COLORS: dict[str, str] = {
    "black": "#000000", "white": "#ffffff", "red": "#ef4444", "green": "#22c55e",
    "lime": "#84cc16", "blue": "#3b82f6", "navy": "#1e3a8a", "cyan": "#06b6d4",
    "aqua": "#22d3ee", "teal": "#14b8a6", "yellow": "#eab308", "gold": "#f59e0b",
    "orange": "#f97316", "amber": "#f59e0b", "pink": "#ec4899", "rose": "#f43f5e",
    "magenta": "#d946ef", "purple": "#a855f7", "violet": "#8b5cf6", "indigo": "#6366f1",
    "gray": "#64748b", "grey": "#64748b", "lightgray": "#cbd5e1", "lightgrey": "#cbd5e1",
    "darkgray": "#334155", "darkgrey": "#334155", "silver": "#94a3b8", "slate": "#475569",
    "brown": "#92400e", "sky": "#38bdf8", "emerald": "#10b981", "coral": "#fb7185",
}


@dataclass
class SvgImportResult:
    scene: SceneGraph
    gax: str
    source_elements: int
    imported_nodes: int
    warnings: list[str] = field(default_factory=list)
    import_ms: float = 0.0


def _local_tag(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _parse_len(val: Optional[str], default: float = 0.0) -> float:
    if not val:
        return default
    m = _NUM_RE.search(val.strip())
    if not m:
        return default
    try:
        fv = float(m.group(0))
        return fv if math.isfinite(fv) else default
    except ValueError:
        return default


def _parse_style_attr(style_str: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in (style_str or "").split(";"):
        if ":" in item:
            k, v = item.split(":", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _get_prop(el: ET.Element, style_map: dict[str, str], name: str, inherited: Optional[str] = None) -> Optional[str]:
    if name in style_map:
        return style_map[name]
    if name in el.attrib:
        return el.attrib[name].strip()
    return inherited


def _normalize_color(spec: Optional[str], default_color: str) -> Optional[str]:
    if spec is None:
        return default_color
    s = spec.strip()
    low = s.lower()
    if low in ("none", "transparent"):
        return None
    if low in ("currentcolor", "inherit"):
        return default_color
    if low in _NAMED_COLORS:
        return _NAMED_COLORS[low]
    if _HEX_RE.match(s):
        h = s[1:]
        if len(h) in (3, 4):
            return "#" + "".join(ch * 2 for ch in h[:3]).lower()
        return "#" + h[:6].lower()
    m = _RGB_RE.match(s)
    if m:
        chans: list[int] = []
        for idx in range(3):
            raw = m.group(idx + 1)
            if raw.endswith("%"):
                chans.append(int(round(max(0.0, min(100.0, float(raw[:-1]))) * 2.55)))
            else:
                chans.append(int(round(max(0.0, min(255.0, float(raw))))))
        return f"#{chans[0]:02x}{chans[1]:02x}{chans[2]:02x}"
    if low.startswith("oklch("):
        return s
    return default_color


# 2D affine matrix tuple: (a, b, c, d, e, f) mapping x' = a*x + c*y + e, y' = b*x + d*y + f
Mat2D = tuple[float, float, float, float, float, float]
_IDENTITY: Mat2D = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(m1: Mat2D, m2: Mat2D) -> Mat2D:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _mat_apply(m: Mat2D, x: float, y: float) -> tuple[float, float]:
    return m[0] * x + m[2] * y + m[4], m[1] * x + m[3] * y + m[5]


def _parse_transform(raw: Optional[str]) -> Mat2D:
    if not raw:
        return _IDENTITY
    mat = _IDENTITY
    for name, arg_str in _TRANSFORM_RE.findall(raw):
        fn = name.lower()
        nums = [float(x) for x in _NUM_RE.findall(arg_str)]
        if not nums:
            continue
        if fn == "translate":
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            mat = _mat_mul(mat, (1.0, 0.0, 0.0, 1.0, tx, ty))
        elif fn == "scale":
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            mat = _mat_mul(mat, (sx, 0.0, 0.0, sy, 0.0, 0.0))
        elif fn == "rotate":
            ang = math.radians(nums[0])
            ca, sa = math.cos(ang), math.sin(ang)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                t1 = (1.0, 0.0, 0.0, 1.0, cx, cy)
                r = (ca, sa, -sa, ca, 0.0, 0.0)
                t2 = (1.0, 0.0, 0.0, 1.0, -cx, -cy)
                mat = _mat_mul(mat, _mat_mul(_mat_mul(t1, r), t2))
            else:
                mat = _mat_mul(mat, (ca, sa, -sa, ca, 0.0, 0.0))
        elif fn == "matrix" and len(nums) >= 6:
            mat = _mat_mul(mat, (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5]))
    return mat


def _decimate_points(pts: list[tuple[float, float]], limit: int = MAX_POLY_VERTS) -> list[tuple[float, float]]:
    if len(pts) <= limit:
        return pts
    step = len(pts) / float(limit)
    return [pts[int(i * step)] for i in range(limit)]


def _sample_cubic(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    steps: int = 8,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / float(steps)
        u = 1.0 - t
        x = u**3 * p0[0] + 3 * u**2 * t * p1[0] + 3 * u * t**2 * p2[0] + t**3 * p3[0]
        y = u**3 * p0[1] + 3 * u**2 * t * p1[1] + 3 * u * t**2 * p2[1] + t**3 * p3[1]
        out.append((x, y))
    return out


def _sample_quad(
    p0: tuple[float, float],
    p1: tuple[float, float],
    p2: tuple[float, float],
    steps: int = 6,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for i in range(1, steps + 1):
        t = i / float(steps)
        u = 1.0 - t
        x = u * u * p0[0] + 2 * u * t * p1[0] + t * t * p2[0]
        y = u * u * p0[1] + 2 * u * t * p1[1] + t * t * p2[1]
        out.append((x, y))
    return out


def _parse_path_subpaths(d: str) -> list[tuple[list[tuple[float, float]], bool]]:
    """Parse SVG path `d` into list of `(points, closed)` polylines."""
    tokens = _PATH_TOKEN_RE.findall(d or "")
    subpaths: list[tuple[list[tuple[float, float]], bool]] = []
    cur_pts: list[tuple[float, float]] = []
    cx = cy = sx = sy = 0.0
    last_ctrl: Optional[tuple[float, float]] = None
    last_cmd = ""
    i = 0
    cmd = ""

    def read_nums(count: int) -> Optional[list[float]]:
        nonlocal i
        vals: list[float] = []
        for _ in range(count):
            if i >= len(tokens) or tokens[i].isalpha():
                return None
            try:
                fv = float(tokens[i])
            except ValueError:
                return None
            if not math.isfinite(fv):
                return None
            vals.append(fv)
            i += 1
        return vals

    def flush(closed: bool) -> None:
        nonlocal cur_pts
        if len(cur_pts) >= 2:
            subpaths.append((cur_pts, closed))
        cur_pts = []

    while i < len(tokens):
        if tokens[i].isalpha():
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break

        if cmd in ("M", "m"):
            vals = read_nums(2)
            if vals is None:
                break
            flush(False)
            if cmd == "m":
                cx += vals[0]
                cy += vals[1]
            else:
                cx, cy = vals[0], vals[1]
            sx, sy = cx, cy
            cur_pts = [(cx, cy)]
            last_ctrl = None
            last_cmd = cmd
            cmd = "l" if cmd == "m" else "L"
        elif cmd in ("L", "l"):
            vals = read_nums(2)
            if vals is None:
                break
            if cmd == "l":
                cx += vals[0]
                cy += vals[1]
            else:
                cx, cy = vals[0], vals[1]
            cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("H", "h"):
            vals = read_nums(1)
            if vals is None:
                break
            cx = (cx + vals[0]) if cmd == "h" else vals[0]
            cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("V", "v"):
            vals = read_nums(1)
            if vals is None:
                break
            cy = (cy + vals[0]) if cmd == "v" else vals[0]
            cur_pts.append((cx, cy))
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Q", "q"):
            vals = read_nums(4)
            if vals is None:
                break
            if cmd == "q":
                qx, qy, ex, ey = cx + vals[0], cy + vals[1], cx + vals[2], cy + vals[3]
            else:
                qx, qy, ex, ey = vals[0], vals[1], vals[2], vals[3]
            cur_pts.extend(_sample_quad((cx, cy), (qx, qy), (ex, ey)))
            last_ctrl = (qx, qy)
            cx, cy = ex, ey
            last_cmd = cmd
        elif cmd in ("T", "t"):
            vals = read_nums(2)
            if vals is None:
                break
            if last_cmd in ("Q", "q", "T", "t") and last_ctrl is not None:
                qx, qy = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                qx, qy = cx, cy
            ex, ey = (cx + vals[0], cy + vals[1]) if cmd == "t" else (vals[0], vals[1])
            cur_pts.extend(_sample_quad((cx, cy), (qx, qy), (ex, ey)))
            last_ctrl = (qx, qy)
            cx, cy = ex, ey
            last_cmd = cmd
        elif cmd in ("C", "c"):
            vals = read_nums(6)
            if vals is None:
                break
            if cmd == "c":
                x1, y1 = cx + vals[0], cy + vals[1]
                x2, y2 = cx + vals[2], cy + vals[3]
                ex, ey = cx + vals[4], cy + vals[5]
            else:
                x1, y1, x2, y2, ex, ey = vals
            cur_pts.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (ex, ey)))
            last_ctrl = (x2, y2)
            cx, cy = ex, ey
            last_cmd = cmd
        elif cmd in ("S", "s"):
            vals = read_nums(4)
            if vals is None:
                break
            if last_cmd in ("C", "c", "S", "s") and last_ctrl is not None:
                x1, y1 = 2 * cx - last_ctrl[0], 2 * cy - last_ctrl[1]
            else:
                x1, y1 = cx, cy
            if cmd == "s":
                x2, y2, ex, ey = cx + vals[0], cy + vals[1], cx + vals[2], cy + vals[3]
            else:
                x2, y2, ex, ey = vals
            cur_pts.extend(_sample_cubic((cx, cy), (x1, y1), (x2, y2), (ex, ey)))
            last_ctrl = (x2, y2)
            cx, cy = ex, ey
            last_cmd = cmd
        elif cmd in ("A", "a"):
            vals = read_nums(7)
            if vals is None:
                break
            ex, ey = (cx + vals[5], cy + vals[6]) if cmd == "a" else (vals[5], vals[6])
            # Lightweight smooth arc chord fallback (keeps coordinates finite & bounded)
            steps = 6
            for k in range(1, steps + 1):
                t = k / float(steps)
                cur_pts.append((cx + (ex - cx) * t, cy + (ey - cy) * t))
            cx, cy = ex, ey
            last_ctrl = None
            last_cmd = cmd
        elif cmd in ("Z", "z"):
            flush(True)
            cx, cy = sx, sy
            last_ctrl = None
            last_cmd = cmd
            cmd = ""
        else:
            i += 1
    flush(False)
    return subpaths


def svg_to_graph(
    svg_text: str,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    default_color: str = "#f8fafc",
    max_nodes: int = 512,
    title: str = "",
) -> SvgImportResult:
    """Parse an untrusted SVG string into a normalized Cartesian GraphAxis SceneGraph."""
    start = time.perf_counter()
    if not isinstance(svg_text, str) or not svg_text.strip():
        raise ValueError("SVG input is empty.")
    raw_bytes = svg_text.encode("utf-8", errors="ignore")
    if len(raw_bytes) > _MAX_SVG_BYTES:
        raise ValueError(f"SVG exceeds maximum size of {_MAX_SVG_BYTES} bytes.")
    if _DANGEROUS_DTD_RE.search(svg_text):
        raise ValueError("SVG contains disallowed DTD/ENTITY declaration (XXE guard).")

    try:
        root = ET.fromstring(svg_text)
    except ET.ParseError as exc:
        raise ValueError(f"Invalid SVG XML: {exc}") from exc

    if _local_tag(root.tag) != "svg":
        raise ValueError(f"Root XML element must be <svg>, got <{_local_tag(root.tag)}>.")

    # Guard against deeply nested XML DoS bombs
    stack: list[tuple[ET.Element, int]] = [(root, 1)]
    while stack:
        node, depth = stack.pop()
        if depth > _MAX_XML_DEPTH:
            raise ValueError(f"SVG exceeds maximum XML nesting depth of {_MAX_XML_DEPTH}.")
        for ch in node:
            stack.append((ch, depth + 1))

    max_n = max(1, min(1024, int(max_nodes)))

    # Parse viewBox / dimensions
    vb_min_x = vb_min_y = 0.0
    vb_w = vb_h = 0.0
    if "viewBox" in root.attrib:
        vb_nums = []
        for x in _NUM_RE.findall(root.attrib["viewBox"]):
            try:
                fx = float(x)
                if math.isfinite(fx):
                    vb_nums.append(fx)
            except ValueError:
                pass
        if len(vb_nums) >= 4 and vb_nums[2] > 0 and vb_nums[3] > 0:
            vb_min_x, vb_min_y, vb_w, vb_h = vb_nums[:4]
    if vb_w <= 0 or vb_h <= 0:
        vb_w = max(1.0, _parse_len(root.attrib.get("width"), 100.0))
        vb_h = max(1.0, _parse_len(root.attrib.get("height"), 100.0))

    out_w = max(16, min(4096, int(width or round(vb_w) if (width or vb_w >= 16) else 512)))
    out_h = max(16, min(4096, int(height or round(vb_h) if (height or vb_h >= 16) else 512)))
    aspect = out_w / float(out_h)
    vb_aspect = vb_w / float(vb_h)

    # Fit viewBox centered inside Cartesian [-aspect, +aspect] x [-1, +1]
    if vb_aspect >= aspect:
        scale_u = (2.0 * aspect) / vb_w
    else:
        scale_u = 2.0 / vb_h
    vb_cx = vb_min_x + vb_w * 0.5
    vb_cy = vb_min_y + vb_h * 0.5

    def to_cart(sx: float, sy: float) -> tuple[float, float]:
        return (sx - vb_cx) * scale_u, -(sy - vb_cy) * scale_u

    # Collect linearGradients from anywhere under <defs> or root
    gradients: dict[str, tuple[str, str, float]] = {}
    for el in root.iter():
        if _local_tag(el.tag) == "lineargradient" and el.attrib.get("id"):
            gid = el.attrib["id"].strip()
            stops: list[str] = []
            for ch in el:
                if _local_tag(ch.tag) == "stop":
                    st_map = _parse_style_attr(ch.attrib.get("style", ""))
                    col = _normalize_color(_get_prop(ch, st_map, "stop-color"), default_color)
                    if col:
                        stops.append(col)
            if len(stops) >= 2:
                x1 = _parse_len(el.attrib.get("x1"), 0.0)
                y1 = _parse_len(el.attrib.get("y1"), 0.0)
                x2 = _parse_len(el.attrib.get("x2"), 100.0)
                y2 = _parse_len(el.attrib.get("y2"), 0.0)
                ang = math.degrees(math.atan2(-(y2 - y1), x2 - x1))
                gradients[gid] = (stops[0], stops[-1], round(ang, 2))
            elif len(stops) == 1:
                gradients[gid] = (stops[0], stops[0], 0.0)

    def resolve_paint(raw_val: Optional[str], fallback: Optional[str]) -> tuple[Optional[str], Optional[str], float]:
        if raw_val is None:
            return fallback, None, 0.0
        m = _URL_REF_RE.match(raw_val.strip())
        if m and m.group(1) in gradients:
            c1, c2, ang = gradients[m.group(1)]
            return c1, c2, ang
        return _normalize_color(raw_val, default_color), None, 0.0

    warnings: list[str] = []
    nodes: list[NodeDef] = []
    source_elements = 0

    def add_node(node: NodeDef) -> bool:
        if len(nodes) >= max_n:
            if not any("max_nodes" in w for w in warnings):
                warnings.append(f"Truncated import at max_nodes={max_n}.")
            return False
        nodes.append(node)
        return True

    def next_z() -> float:
        return round(0.05 + (len(nodes) / float(max(max_n, 1))) * 0.85, 5)

    def walk(
        el: ET.Element,
        ctm: Mat2D,
        inh_fill: Optional[str],
        inh_stroke: Optional[str],
        inh_sw: float,
        inh_opacity: float,
    ) -> None:
        nonlocal source_elements
        tag = _local_tag(el.tag)
        if tag in _STRIP_TAGS:
            warnings.append(f"Stripped unsafe/unsupported SVG tag <{tag}>.")
            return
        if tag in ("defs", "title", "desc", "metadata", "lineargradient", "radialgradient", "stop", "filter", "clippath", "mask"):
            return

        st = _parse_style_attr(el.attrib.get("style", ""))
        local_mat = _parse_transform(el.attrib.get("transform"))
        mat = _mat_mul(ctm, local_mat)

        fill_raw = _get_prop(el, st, "fill", None)
        if fill_raw is None:
            fill_c, fill2_c, grad_ang = inh_fill, None, 0.0
        else:
            fill_c, fill2_c, grad_ang = resolve_paint(fill_raw, None)

        stroke_raw = _get_prop(el, st, "stroke", None)
        if stroke_raw is None:
            stroke_c = inh_stroke
        else:
            stroke_c, _, _ = resolve_paint(stroke_raw, None)

        sw = _parse_len(_get_prop(el, st, "stroke-width", None), inh_sw)
        op = max(0.0, min(1.0, _parse_len(_get_prop(el, st, "opacity", None), 1.0) * inh_opacity))
        fill_op = max(0.0, min(1.0, _parse_len(_get_prop(el, st, "fill-opacity", None), 1.0)))
        eff_sw = max(0.004, sw * math.hypot(mat[0], mat[1]) * scale_u)
        node_idx = len(nodes)

        if tag in ("svg", "g"):
            for ch in el:
                walk(ch, mat, fill_c, stroke_c, sw, op)
            return

        source_elements += 1
        nid = re.sub(r"[^a-zA-Z0-9_-]", "_", el.attrib.get("id", f"{tag}_{node_idx}"))[:48] or f"n{node_idx}"
        if any(n.id == nid for n in nodes):
            nid = f"{nid}_{node_idx}"

        if tag == "rect":
            x = _parse_len(el.attrib.get("x"), 0.0)
            y = _parse_len(el.attrib.get("y"), 0.0)
            rw = _parse_len(el.attrib.get("width"), 0.0)
            rh = _parse_len(el.attrib.get("height"), 0.0)
            rx = _parse_len(el.attrib.get("rx"), _parse_len(el.attrib.get("ry"), 0.0))
            if rw <= 0 or rh <= 0:
                return
            sx_m, sy_m = math.hypot(mat[0], mat[1]), math.hypot(mat[2], mat[3])
            rot_deg = -math.degrees(math.atan2(mat[1], mat[0]))
            cx, cy = to_cart(*_mat_apply(mat, x + rw * 0.5, y + rh * 0.5))
            cw = max(0.005, rw * sx_m * scale_u)
            ch_v = max(0.005, rh * sy_m * scale_u)
            cr = max(0.0, rx * min(sx_m, sy_m) * scale_u)
            params: dict[str, Any] = {"w": round(cw, 4), "h": round(ch_v, 4)}
            ntype = "sdf_box"
            if cr > 1e-4:
                ntype = "sdf_rbox"
                params["corner"] = round(min(cr, min(cw, ch_v) * 0.5), 4)
            add_node(
                NodeDef(
                    id=nid, z=next_z(), type=ntype,
                    transform=Transform2D(tx=round(cx, 4), ty=round(cy, 4), rot_deg=round(rot_deg, 2)),
                    fill=fill_c or stroke_c or default_color,
                    fill2=fill2_c,
                    grad_angle_deg=grad_ang,
                    params=params,
                    softness=0.004,
                    visible=round(op * fill_op, 3) if fill_c else 1.0,
                )
            )
        elif tag == "circle":
            r = _parse_len(el.attrib.get("r"), 0.0)
            if r <= 0:
                return
            cx, cy = to_cart(*_mat_apply(mat, _parse_len(el.attrib.get("cx"), 0.0), _parse_len(el.attrib.get("cy"), 0.0)))
            cr = max(0.005, r * math.hypot(mat[0], mat[1]) * scale_u)
            add_node(
                NodeDef(
                    id=nid, z=next_z(), type="sdf_circle",
                    transform=Transform2D(tx=round(cx, 4), ty=round(cy, 4)),
                    fill=fill_c or stroke_c or default_color, fill2=fill2_c, grad_angle_deg=grad_ang,
                    params={"r": round(cr, 4)}, softness=0.004,
                )
            )
        elif tag == "ellipse":
            rx = _parse_len(el.attrib.get("rx"), 0.0)
            ry = _parse_len(el.attrib.get("ry"), 0.0)
            if rx <= 0 or ry <= 0:
                return
            cx, cy = to_cart(*_mat_apply(mat, _parse_len(el.attrib.get("cx"), 0.0), _parse_len(el.attrib.get("cy"), 0.0)))
            sx_m, sy_m = math.hypot(mat[0], mat[1]), math.hypot(mat[2], mat[3])
            rot_deg = -math.degrees(math.atan2(mat[1], mat[0]))
            add_node(
                NodeDef(
                    id=nid, z=next_z(), type="sdf_ellipse",
                    transform=Transform2D(tx=round(cx, 4), ty=round(cy, 4), rot_deg=round(rot_deg, 2)),
                    fill=fill_c or stroke_c or default_color, fill2=fill2_c, grad_angle_deg=grad_ang,
                    params={"rx": round(max(0.005, rx * sx_m * scale_u), 4), "ry": round(max(0.005, ry * sy_m * scale_u), 4)},
                    softness=0.004,
                )
            )
        elif tag == "line":
            x1, y1 = to_cart(*_mat_apply(mat, _parse_len(el.attrib.get("x1"), 0.0), _parse_len(el.attrib.get("y1"), 0.0)))
            x2, y2 = to_cart(*_mat_apply(mat, _parse_len(el.attrib.get("x2"), 0.0), _parse_len(el.attrib.get("y2"), 0.0)))
            add_node(
                NodeDef(
                    id=nid, z=next_z(), type="sdf_capsule",
                    fill=stroke_c or fill_c or default_color,
                    params={
                        "ax": round(x1, 4), "ay": round(y1, 4),
                        "bx": round(x2, 4), "by": round(y2, 4),
                        "r": round(max(0.004, eff_sw * 0.5), 4),
                    },
                    softness=0.003,
                )
            )
        elif tag in ("polygon", "polyline"):
            nums = [float(v) for v in _NUM_RE.findall(el.attrib.get("points", ""))]
            raw_pts = [(nums[k], nums[k + 1]) for k in range(0, len(nums) - 1, 2)]
            if len(raw_pts) < 2:
                return
            cart_pts = [to_cart(*_mat_apply(mat, px, py)) for px, py in raw_pts]
            if tag == "polygon" and len(cart_pts) >= 3 and (fill_c or not stroke_c):
                dec = _decimate_points(cart_pts, MAX_POLY_VERTS)
                add_node(
                    NodeDef(
                        id=nid, z=next_z(), type="sdf_polygon",
                        fill=fill_c or default_color, fill2=fill2_c, grad_angle_deg=grad_ang,
                        params={"points": [[round(x, 4), round(y, 4)] for x, y in dec]},
                        softness=0.004,
                    )
                )
            else:
                col = stroke_c or fill_c or default_color
                pairs = list(zip(cart_pts, cart_pts[1:]))
                if tag == "polygon":
                    pairs.append((cart_pts[-1], cart_pts[0]))
                for si, (a, b) in enumerate(pairs[:32]):
                    add_node(
                        NodeDef(
                            id=f"{nid}_{si}", z=next_z(), type="sdf_capsule",
                            fill=col,
                            params={
                                "ax": round(a[0], 4), "ay": round(a[1], 4),
                                "bx": round(b[0], 4), "by": round(b[1], 4),
                                "r": round(max(0.004, eff_sw * 0.5), 4),
                            },
                            softness=0.003,
                        )
                    )
        elif tag == "path":
            d_attr = el.attrib.get("d", "")
            subpaths = _parse_path_subpaths(d_attr)
            for si, (pts, closed) in enumerate(subpaths):
                cart_pts = [to_cart(*_mat_apply(mat, px, py)) for px, py in pts]
                if closed and len(cart_pts) >= 3 and fill_c:
                    dec = _decimate_points(cart_pts, MAX_POLY_VERTS)
                    add_node(
                        NodeDef(
                            id=f"{nid}_s{si}", z=next_z(), type="sdf_polygon",
                            fill=fill_c, fill2=fill2_c, grad_angle_deg=grad_ang,
                            params={"points": [[round(x, 4), round(y, 4)] for x, y in dec]},
                            softness=0.004,
                        )
                    )
                else:
                    col = stroke_c or fill_c or default_color
                    if len(cart_pts) == 3:
                        add_node(
                            NodeDef(
                                id=f"{nid}_b{si}", z=next_z(), type="bezier",
                                fill=col,
                                params={
                                    "ax": round(cart_pts[0][0], 4), "ay": round(cart_pts[0][1], 4),
                                    "bx": round(cart_pts[1][0], 4), "by": round(cart_pts[1][1], 4),
                                    "cx": round(cart_pts[2][0], 4), "cy": round(cart_pts[2][1], 4),
                                    "width": round(eff_sw, 4),
                                },
                                softness=0.003,
                            )
                        )
                    else:
                        dec = _decimate_points(cart_pts, 16)
                        pairs = list(zip(dec, dec[1:]))
                        if closed and len(dec) >= 3:
                            pairs.append((dec[-1], dec[0]))
                        for pi, (a, b) in enumerate(pairs):
                            if not add_node(
                                NodeDef(
                                    id=f"{nid}_s{si}_{pi}", z=next_z(), type="sdf_capsule",
                                    fill=col,
                                    params={
                                        "ax": round(a[0], 4), "ay": round(a[1], 4),
                                        "bx": round(b[0], 4), "by": round(b[1], 4),
                                        "r": round(max(0.004, eff_sw * 0.5), 4),
                                    },
                                    softness=0.003,
                                )
                            ):
                                break
        elif tag == "text":
            txt = "".join(el.itertext()).strip()
            if not txt:
                return
            cx, cy = to_cart(*_mat_apply(mat, _parse_len(el.attrib.get("x"), vb_cx), _parse_len(el.attrib.get("y"), vb_cy)))
            fsize = _parse_len(_get_prop(el, st, "font-size", None), vb_h * 0.08)
            size_cart = max(0.025, min(0.6, fsize * math.hypot(mat[2], mat[3]) * scale_u * 1.15))
            weight = str(_get_prop(el, st, "font-weight", "400") or "400").lower()
            bold = weight in ("bold", "bolder", "700", "800", "900")
            anchor = str(_get_prop(el, st, "text-anchor", "middle") or "middle").lower()
            align = {"start": "left", "end": "right"}.get(anchor, "center")
            add_node(
                NodeDef(
                    id=nid, z=round(min(0.99, next_z() + 0.05), 5), type="text",
                    transform=Transform2D(tx=round(cx, 4), ty=round(cy, 4)),
                    fill=fill_c or default_color,
                    params={
                        "content": txt[:256],
                        "size": round(size_cart, 4),
                        "bold": bold,
                        "align": align,
                        "color": fill_c or default_color,
                    },
                )
            )

    walk(root, _IDENTITY, default_color, None, max(1.0, vb_w * 0.02), 1.0)

    scene = SceneGraph(
        meta=SceneMeta(
            title=title or "Imported SVG",
            width=out_w,
            height=out_h,
            style="swiss_vector",
            ambient=0.5,
            background="#0b1020",
        ),
        materials=[MaterialDef(roughness=0.8, metallic=0.0, elevation=0.0, emissive=0.0, opacity=1.0)],
        nodes=nodes,
    )
    gax = scene_to_gax(scene)
    elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return SvgImportResult(
        scene=scene,
        gax=gax,
        source_elements=source_elements,
        imported_nodes=len(nodes),
        warnings=warnings,
        import_ms=elapsed_ms,
    )


def import_svg_file(path: str | Path, **kwargs: Any) -> SvgImportResult:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"SVG file not found: {p}")
    if p.stat().st_size > _MAX_SVG_BYTES:
        raise ValueError(f"SVG file exceeds {_MAX_SVG_BYTES} bytes limit.")
    kwargs.setdefault("title", p.stem)
    return svg_to_graph(p.read_text(encoding="utf-8"), **kwargs)


def svg_to_macro_gax(
    svg_text: str,
    *,
    prefix: str = "icon",
    default_color: str = "{{color}}",
) -> str:
    """Convert an SVG icon into a reusable declarative `.gpack` macro with `{{prefix}}` & `{{color}}`."""
    safe_prefix = re.sub(r"[^a-zA-Z0-9_]", "_", prefix) or "icon"
    res = svg_to_graph(svg_text, max_nodes=64)
    lines: list[str] = [f"# Reusable GraphAxis macro imported from SVG ({res.imported_nodes} nodes)"]
    for idx, n in enumerate(res.scene.nodes):
        tmp_scene = SceneGraph(meta=res.scene.meta, nodes=[n])
        gax_line = scene_to_gax(tmp_scene).splitlines()[-1]
        # Replace node id with macro-namespaced id and primary fill with {{color}} placeholder
        gax_line = re.sub(r"^N\s+\S+", f"N {{{{id_prefix}}}}_{safe_prefix}_{idx}", gax_line)
        if default_color and n.fill:
            gax_line = gax_line.replace(f"fill={n.fill}", f"fill={default_color}", 1)
        lines.append(gax_line)
    return "\n".join(lines) + "\n"
