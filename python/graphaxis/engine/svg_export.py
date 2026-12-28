"""Clean standalone SVG exporter for GraphAxis scenes."""

from __future__ import annotations

import html
import math
import re

from ..ir.schema import SceneGraph
from .numpy_backend import parse_color_rgba, resolve_layout_transforms

_XML_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SVG_ID_RE = re.compile(r"[^a-zA-Z0-9_.-]")


def _xml_text(s: object) -> str:
    cleaned = _XML_CTRL_RE.sub("", str(s))
    return html.escape(cleaned, quote=True)


def _xml_id(s: str, fallback: str = "node") -> str:
    cleaned = _SVG_ID_RE.sub("_", _XML_CTRL_RE.sub("", str(s)))
    return cleaned or fallback


def _safe_pos(v: object, default: float = 0.0) -> float:
    try:
        f = float(v)  # type: ignore[arg-type]
        return f if (math.isfinite(f) and f >= 0.0) else default
    except (TypeError, ValueError):
        return default


def _safe_num(v: object, default: float = 0.0) -> float:
    try:
        f = float(v)  # type: ignore[arg-type]
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _rgba_to_hex(col) -> tuple[str, float]:
    r = int(round(min(max(float(col[0]), 0.0), 1.0) * 255))
    g = int(round(min(max(float(col[1]), 0.0), 1.0) * 255))
    b = int(round(min(max(float(col[2]), 0.0), 1.0) * 255))
    return f"#{r:02x}{g:02x}{b:02x}", float(col[3])


def export_svg(scene: SceneGraph, width: int | None = None, height: int | None = None) -> str:
    w = max(1, int(width if width is not None else scene.meta.width))
    h = max(1, int(height if height is not None else scene.meta.height))
    aspect = w / float(h)
    sc, worlds = resolve_layout_transforms(scene)

    def to_px(tx: float, ty: float) -> tuple[float, float]:
        return (tx / aspect + 1.0) * 0.5 * w, (1.0 - ty) * 0.5 * h

    scale_px = h * 0.5
    bg_hex, _ = _rgba_to_hex(parse_color_rgba(sc.meta.background, sc.palette, (0.043, 0.063, 0.125, 1.0)))

    defs: list[str] = []
    body: list[str] = [f'<rect width="{w}" height="{h}" fill="{bg_hex}"/>']

    for idx in sorted(range(len(sc.nodes)), key=lambda i: (sc.nodes[i].z, i)):
        n = sc.nodes[idx]
        if n.visible <= 0.0:
            continue
        p = n.params
        fill_col = parse_color_rgba(n.fill, sc.palette, (0.9, 0.9, 0.95, 1.0))
        fill_hex, alpha = _rgba_to_hex(fill_col)
        mat = sc.materials[n.material] if (n.material is not None and 0 <= n.material < len(sc.materials)) else None
        if mat is not None:
            alpha *= mat.opacity
        op_attr = f' fill-opacity="{alpha:.3f}"' if alpha < 0.999 else ""

        tx = float(worlds[idx][0, 2])
        ty = float(worlds[idx][1, 2])
        sx = math.hypot(float(worlds[idx][0, 0]), float(worlds[idx][1, 0]))
        sy = math.hypot(float(worlds[idx][0, 1]), float(worlds[idx][1, 1]))
        cx, cy = to_px(tx, ty)

        if n.fill2:
            c2_hex, _ = _rgba_to_hex(parse_color_rgba(n.fill2, sc.palette, tuple(fill_col.tolist())))
            gid = f"grad_{idx}_{_xml_id(n.id)}"
            ang = math.radians(_safe_num(p.get("angle", n.grad_angle_deg), 0.0))
            x1 = 50 - 50 * math.cos(ang)
            y1 = 50 + 50 * math.sin(ang)
            x2 = 50 + 50 * math.cos(ang)
            y2 = 50 - 50 * math.sin(ang)
            defs.append(
                f'<linearGradient id="{gid}" x1="{x1:.1f}%" y1="{y1:.1f}%" x2="{x2:.1f}%" y2="{y2:.1f}%">'
                f'<stop offset="0%" stop-color="{fill_hex}"/>'
                f'<stop offset="100%" stop-color="{c2_hex}"/></linearGradient>'
            )
            fill_ref = f"url(#{gid})"
        else:
            fill_ref = fill_hex

        safe_id = _xml_text(n.id)
        if n.type == "bg_grad":
            body.append(f'<rect id="{safe_id}" width="{w}" height="{h}" fill="{fill_ref}"{op_attr}/>')
        elif n.type == "sdf_circle":
            r_px = _safe_pos(p.get("r", 0.25), 0.25) * min(sx, sy) * scale_px
            body.append(f'<circle id="{safe_id}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" fill="{fill_ref}"{op_attr}/>')
        elif n.type in ("sdf_box", "sdf_rbox"):
            bw = _safe_pos(p.get("w", 0.4), 0.4) * sx * scale_px
            bh = _safe_pos(p.get("h", 0.25), 0.25) * sy * scale_px
            rx = _safe_pos(p.get("corner", 0.0), 0.0) * min(sx, sy) * scale_px if n.type == "sdf_rbox" else 0.0
            body.append(
                f'<rect id="{safe_id}" x="{cx - bw/2:.1f}" y="{cy - bh/2:.1f}" '
                f'width="{bw:.1f}" height="{bh:.1f}" rx="{rx:.1f}" fill="{fill_ref}"{op_attr}/>'
            )
        elif n.type == "sdf_ellipse":
            rx = _safe_pos(p.get("rx", 0.3), 0.3) * sx * scale_px
            ry = _safe_pos(p.get("ry", 0.2), 0.2) * sy * scale_px
            body.append(f'<ellipse id="{safe_id}" cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill_ref}"{op_attr}/>')
        elif n.type == "sdf_ring":
            r_px = _safe_pos(p.get("r", 0.35), 0.35) * min(sx, sy) * scale_px
            sw = _safe_pos(p.get("thickness", 0.04), 0.04) * min(sx, sy) * scale_px
            body.append(
                f'<circle id="{safe_id}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" '
                f'fill="none" stroke="{fill_hex}" stroke-width="{sw:.1f}" stroke-opacity="{alpha:.3f}"/>'
            )
        elif n.type == "sdf_arc":
            r_val = _safe_pos(p.get("r", 0.35), 0.35)
            sw = _safe_pos(p.get("thickness", 0.04), 0.04) * min(sx, sy) * scale_px
            start_deg = _safe_num(p.get("start_deg", 0.0), 0.0)
            end_deg = _safe_num(p.get("end_deg", 180.0), 180.0)
            diff = end_deg - start_deg
            raw_span = diff % 360.0
            span = 360.0 if (raw_span == 0.0 and abs(diff) > 1e-6) else raw_span
            if span >= 359.9:
                r_px = r_val * min(sx, sy) * scale_px
                body.append(
                    f'<circle id="{safe_id}" cx="{cx:.1f}" cy="{cy:.1f}" r="{r_px:.1f}" '
                    f'fill="none" stroke="{fill_hex}" stroke-width="{sw:.1f}" stroke-opacity="{alpha:.3f}"/>'
                )
            else:
                a0 = math.radians(start_deg + n.transform.rot_deg)
                a1 = math.radians(start_deg + span + n.transform.rot_deg)
                x1, y1 = to_px(tx + r_val * math.cos(a0) * sx, ty + r_val * math.sin(a0) * sy)
                x2, y2 = to_px(tx + r_val * math.cos(a1) * sx, ty + r_val * math.sin(a1) * sy)
                rx_px = r_val * sx * scale_px
                ry_px = r_val * sy * scale_px
                large_arc = 1 if span > 180.0 else 0
                body.append(
                    f'<path id="{safe_id}" d="M {x1:.1f} {y1:.1f} A {rx_px:.1f} {ry_px:.1f} 0 {large_arc} 0 {x2:.1f} {y2:.1f}" '
                    f'fill="none" stroke="{fill_hex}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-opacity="{alpha:.3f}"/>'
                )
        elif n.type == "sdf_capsule":
            x1, y1 = to_px(tx + _safe_num(p.get("ax", -0.2), -0.2) * sx, ty + _safe_num(p.get("ay", 0.0), 0.0) * sy)
            x2, y2 = to_px(tx + _safe_num(p.get("bx", 0.2), 0.2) * sx, ty + _safe_num(p.get("by", 0.0), 0.0) * sy)
            sw = _safe_pos(p.get("r", 0.04), 0.04) * 2.0 * min(sx, sy) * scale_px
            body.append(
                f'<line id="{safe_id}" x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
                f'stroke="{fill_hex}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-opacity="{alpha:.3f}"/>'
            )
        elif n.type == "sdf_star":
            r_out = _safe_pos(p.get("r", 0.25), 0.25)
            inner = max(0.05, min(0.99, _safe_num(p.get("inner", 0.45), 0.45)))
            npts = max(3, min(24, int(round(_safe_num(p.get("points", 5), 5.0)))))
            pts_list: list[str] = []
            for k in range(npts * 2):
                ang_k = k * math.pi / npts
                rk = r_out if k % 2 == 0 else r_out * inner
                vx, vy = to_px(tx + rk * math.cos(ang_k) * sx, ty + rk * math.sin(ang_k) * sy)
                pts_list.append(f"{vx:.1f},{vy:.1f}")
            body.append(f'<polygon id="{safe_id}" points="{" ".join(pts_list)}" fill="{fill_ref}"{op_attr}/>')
        elif n.type == "bezier":
            x1, y1 = to_px(tx + _safe_num(p.get("ax", -0.3), -0.3) * sx, ty + _safe_num(p.get("ay", -0.1), -0.1) * sy)
            qx, qy = to_px(tx + _safe_num(p.get("bx", 0.0), 0.0) * sx, ty + _safe_num(p.get("by", 0.25), 0.25) * sy)
            x2, y2 = to_px(tx + _safe_num(p.get("cx", 0.3), 0.3) * sx, ty + _safe_num(p.get("cy", -0.1), -0.1) * sy)
            sw = _safe_pos(p.get("width", 0.03), 0.03) * min(sx, sy) * scale_px
            body.append(
                f'<path id="{safe_id}" d="M {x1:.1f} {y1:.1f} Q {qx:.1f} {qy:.1f} {x2:.1f} {y2:.1f}" '
                f'fill="none" stroke="{fill_hex}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-opacity="{alpha:.3f}"/>'
            )
        elif n.type == "diffusion_curve":
            x1, y1 = to_px(tx + _safe_num(p.get("ax", -0.4), -0.4) * sx, ty + _safe_num(p.get("ay", 0.0), 0.0) * sy)
            qx, qy = to_px(tx + _safe_num(p.get("bx", 0.0), 0.0) * sx, ty + _safe_num(p.get("by", 0.35), 0.35) * sy)
            x2, y2 = to_px(tx + _safe_num(p.get("cx", 0.4), 0.4) * sx, ty + _safe_num(p.get("cy", 0.0), 0.0) * sy)
            sw = _safe_pos(p.get("blur", 0.28), 0.28) * 0.5 * min(sx, sy) * scale_px
            body.append(
                f'<path id="{safe_id}" d="M {x1:.1f} {y1:.1f} Q {qx:.1f} {qy:.1f} {x2:.1f} {y2:.1f}" '
                f'fill="none" stroke="{fill_ref}" stroke-width="{sw:.1f}" stroke-linecap="round" stroke-opacity="{alpha * 0.55:.3f}"/>'
            )
        elif n.type == "sdf_polygon":
            verts = p.get("points", [])
            if isinstance(verts, list) and len(verts) >= 3:
                valid_pts = [
                    v for v in verts[:32]
                    if isinstance(v, (list, tuple)) and len(v) >= 2
                ]
                if len(valid_pts) >= 3:
                    pts_s = " ".join(
                        f"{to_px(tx + _safe_num(v[0]) * sx, ty + _safe_num(v[1]) * sy)[0]:.1f},"
                        f"{to_px(tx + _safe_num(v[0]) * sx, ty + _safe_num(v[1]) * sy)[1]:.1f}"
                        for v in valid_pts
                    )
                    body.append(f'<polygon id="{safe_id}" points="{pts_s}" fill="{fill_ref}"{op_attr}/>')
        elif n.type == "gaussian2d":
            rx = _safe_pos(p.get("sx", 0.25), 0.25) * 1.4 * sx * scale_px
            ry = _safe_pos(p.get("sy", 0.25), 0.25) * 1.4 * sy * scale_px
            body.append(f'<ellipse id="{safe_id}" cx="{cx:.1f}" cy="{cy:.1f}" rx="{rx:.1f}" ry="{ry:.1f}" fill="{fill_hex}" fill-opacity="{alpha * 0.45:.3f}"/>')
        elif n.type == "text":
            content = _xml_text(str(p.get("content", p.get("text", ""))).replace("\\n", "\n"))
            fsize = max(10, int(round(_safe_pos(p.get("size", 0.08), 0.08) * scale_px)))
            weight = "700" if p.get("bold", False) else "400"
            family = "DejaVu Sans Mono, monospace" if "mono" in str(p.get("font", "")).lower() else "DejaVu Sans, sans-serif"
            align = str(p.get("align", "center")).lower()
            anchor = {"left": "start", "right": "end"}.get(align, "middle")
            tcol, _ = _rgba_to_hex(parse_color_rgba(str(p.get("color", n.fill or "#f8fafc")), sc.palette, (0.97, 0.98, 0.99, 1.0)))
            lines = content.splitlines() or [content]
            if len(lines) == 1:
                body.append(
                    f'<text id="{safe_id}" x="{cx:.1f}" y="{cy + fsize * 0.35:.1f}" '
                    f'fill="{tcol}" font-family="{family}" font-size="{fsize}" font-weight="{weight}" text-anchor="{anchor}">{lines[0]}</text>'
                )
            else:
                lh = fsize * 1.25
                start_y = cy - (len(lines) - 1) * lh * 0.5 + fsize * 0.35
                tspans = "".join(f'<tspan x="{cx:.1f}" y="{start_y + i * lh:.1f}">{ln}</tspan>' for i, ln in enumerate(lines))
                body.append(
                    f'<text id="{safe_id}" fill="{tcol}" font-family="{family}" font-size="{fsize}" font-weight="{weight}" text-anchor="{anchor}">{tspans}</text>'
                )

    defs_xml = f"<defs>{''.join(defs)}</defs>" if defs else ""
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">'
        f"{defs_xml}{''.join(body)}</svg>\n"
    )
