"""Deterministic Auto-Healer for LLM-generated GraphAxis IR (both `.gax` and JSON/dict)."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .schema import (
    KNOWN_PRIMITIVES,
    VALID_BLENDS,
    VALID_MODES,
    VALID_PATTERNS,
    VALID_QUALITIES,
    VALID_SKIES,
    VALID_TEXTURES,
    VALID_TONEMAPS,
    SceneGraph,
)

_FENCE_SEARCH_RE = re.compile(r"```(?:gax|json|yaml|text)?\s*\r?\n(.*?)\r?\n\s*```", re.DOTALL | re.IGNORECASE)
_HEX3_RE = re.compile(r"^#([0-9a-fA-F])([0-9a-fA-F])([0-9a-fA-F])$")
_GAX_HEADS = {"META", "CAM", "P", "M", "L", "N"}

PRIMITIVE_ALIASES: dict[str, str] = {
    "circle": "sdf_circle",
    "disc": "sdf_circle",
    "sdf_disc": "sdf_circle",
    "ring": "sdf_ring",
    "donut": "sdf_ring",
    "annulus": "sdf_ring",
    "arc": "sdf_arc",
    "box": "sdf_box",
    "rect": "sdf_box",
    "sdf_rect": "sdf_box",
    "rectangle": "sdf_box",
    "sdf_rectangle": "sdf_box",
    "rbox": "sdf_rbox",
    "rounded_box": "sdf_rbox",
    "sdf_rounded_box": "sdf_rbox",
    "rounded_rect": "sdf_rbox",
    "sdf_rounded_rect": "sdf_rbox",
    "card": "sdf_rbox",
    "capsule": "sdf_capsule",
    "line": "sdf_capsule",
    "sdf_line": "sdf_capsule",
    "sdf_segment": "sdf_capsule",
    "ellipse": "sdf_ellipse",
    "oval": "sdf_ellipse",
    "sdf_oval": "sdf_ellipse",
    "star": "sdf_star",
    "polygon": "sdf_polygon",
    "poly": "sdf_polygon",
    "sdf_poly": "sdf_polygon",
    "curve": "bezier",
    "sdf_bezier": "bezier",
    "sdf_curve": "bezier",
    "dcurve": "diffusion_curve",
    "grad_curve": "diffusion_curve",
    "mesh_curve": "diffusion_curve",
    "diffusion": "diffusion_curve",
    "gaussian": "gaussian2d",
    "sdf_gaussian": "gaussian2d",
    "splat": "gaussian2d",
    "gradient": "bg_grad",
    "backdrop": "bg_grad",
    "mountain": "fbm_ridge",
    "ridge": "fbm_ridge",
    "noise": "noise_field",
    "label": "text",
    "sphere": "sdf3d_sphere",
    "sphere3d": "sdf3d_sphere",
    "cube": "sdf3d_box",
    "box3d": "sdf3d_box",
    "rbox3d": "sdf3d_rbox",
    "torus": "sdf3d_torus",
    "cylinder": "sdf3d_cylinder",
    "cone": "sdf3d_cone",
    "plane": "sdf3d_plane",
    "floor": "sdf3d_plane",
}

PARAM_ALIASES: dict[str, str] = {
    "radius": "r",
    "rad": "r",
    "width": "w",
    "height": "h",
    "round": "corner",
    "corner_radius": "corner",
    "pts": "points",
    "sides": "points",
    "n_points": "points",
    "vertices": "points",
    "text": "content",
    "stroke": "width",
    "stroke_width": "width",
    "amp_g": "amplitude",
}


def strip_markdown_fences(raw: str) -> str:
    """Extract fenced code block (even inside conversational prose) or contiguous directive lines."""
    txt = raw.strip()
    m = _FENCE_SEARCH_RE.search(txt)
    if m:
        return m.group(1).strip()
    # If conversational prose surrounds bare .gax lines, extract valid directive lines
    gax_lines = []
    for line in txt.splitlines():
        s = line.strip()
        if not s:
            continue
        first = s.split(None, 1)[0].upper()
        if first in _GAX_HEADS or s.startswith("#"):
            gax_lines.append(s)
    if gax_lines and len(gax_lines) < len([l for l in txt.splitlines() if l.strip()]):
        return "\n".join(gax_lines)
    return txt


def expand_hex(color: str) -> str:
    c = color.strip()
    m = _HEX3_RE.match(c)
    if m:
        return f"#{m.group(1)*2}{m.group(2)*2}{m.group(3)*2}".lower()
    return c


def _check_no_bad_floats(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float) and not math.isfinite(obj):
        raise ValueError(f"Non-finite float at {path}: {obj}")
    if isinstance(obj, dict):
        for k, v in obj.items():
            _check_no_bad_floats(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _check_no_bad_floats(v, f"{path}[{i}]")


def _normalize_scene_dict(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    _check_no_bad_floats(data)

    palette = data.get("palette", [])
    if isinstance(palette, list):
        new_pal = []
        for c in palette:
            if isinstance(c, str):
                ec = expand_hex(c)
                if ec != c:
                    warnings.append(f"Expanded shorthand hex '{c}' -> '{ec}'.")
                new_pal.append(ec)
            else:
                new_pal.append(str(c))
        data["palette"] = new_pal

    meta = data.get("meta", {})
    if isinstance(meta, dict):
        if isinstance(meta.get("background"), str):
            meta["background"] = expand_hex(meta["background"])
        if "tonemap" in meta:
            tm = str(meta["tonemap"]).strip().lower()
            if tm not in VALID_TONEMAPS:
                warnings.append(f"Unknown tonemap '{tm}'; reset to 'none'.")
                meta["tonemap"] = "none"
            else:
                meta["tonemap"] = tm
        if "mode" in meta:
            md = str(meta["mode"]).strip().lower()
            meta["mode"] = md if md in VALID_MODES else "2d"
        if "sky" in meta:
            sk = str(meta["sky"]).strip().lower()
            meta["sky"] = sk if sk in VALID_SKIES else "studio"
        if "quality" in meta:
            ql = str(meta["quality"]).strip().lower()
            if ql in VALID_QUALITIES:
                meta["quality"] = ql
            elif ql in ("fast", "draft", "preview", "turbo", "ultra"):
                meta["quality"] = "ultra_fast"
            elif ql in ("max", "cinema", "studio", "high"):
                meta["quality"] = "studio_max"
            else:
                warnings.append(f"Unknown quality '{ql}'; reset to 'balanced'.")
                meta["quality"] = "balanced"
        if "gi" in meta and isinstance(meta["gi"], (int, float)):
            meta["gi"] = max(0.0, min(3.0, float(meta["gi"])))
        if "exposure" in meta and isinstance(meta["exposure"], (int, float)):
            meta["exposure"] = max(0.05, min(16.0, float(meta["exposure"])))

    materials = data.get("materials", [])
    if isinstance(materials, list):
        for mi, m in enumerate(materials):
            if isinstance(m, dict):
                if "texture" in m:
                    tx = str(m["texture"]).strip().lower()
                    if tx not in VALID_TEXTURES:
                        warnings.append(f"Unknown material[{mi}].texture '{tx}'; reset to 'none'.")
                        m["texture"] = "none"
                    else:
                        m["texture"] = tx
                if "pattern" in m:
                    pt = str(m["pattern"]).strip().lower()
                    if pt not in VALID_PATTERNS:
                        warnings.append(f"Unknown material[{mi}].pattern '{pt}'; reset to 'none'.")
                        m["pattern"] = "none"
                    else:
                        m["pattern"] = pt
                if "opacity" in m and isinstance(m["opacity"], (int, float)):
                    m["opacity"] = max(0.0, min(1.0, float(m["opacity"])))
                if "roughness" in m and isinstance(m["roughness"], (int, float)):
                    m["roughness"] = max(0.02, min(1.0, float(m["roughness"])))
                if "metallic" in m and isinstance(m["metallic"], (int, float)):
                    m["metallic"] = max(0.0, min(1.0, float(m["metallic"])))
                if "transmission" in m and isinstance(m["transmission"], (int, float)):
                    m["transmission"] = max(0.0, min(1.0, float(m["transmission"])))

    nodes = data.get("nodes", [])
    if isinstance(nodes, list):
        if any(isinstance(n, dict) and str(n.get("type", "")).startswith("sdf3d_") for n in nodes):
            if isinstance(meta, dict) and meta.get("mode", "2d") != "3d":
                meta["mode"] = "3d"
        has_3d = isinstance(meta, dict) and str(meta.get("mode", "2d")).lower() == "3d"
        max_abs_pos = 0.0
        for n in nodes:
            if not isinstance(n, dict):
                continue
            ntype = str(n.get("type", "")).strip()
            if "blend" in n:
                bl = str(n.get("blend") or "normal").strip().lower()
                if bl not in VALID_BLENDS:
                    warnings.append(f"Unknown blend '{bl}' on '{n.get('id')}'; reset to 'normal'.")
                    n["blend"] = "normal"
                else:
                    n["blend"] = bl

            if ntype in PRIMITIVE_ALIASES:
                canonical = PRIMITIVE_ALIASES[ntype]
                n["type"] = canonical
                warnings.append(f"Mapped primitive alias '{ntype}' -> '{canonical}' on '{n.get('id')}'.")
                ntype = canonical
            elif ntype and ntype not in KNOWN_PRIMITIVES:
                warnings.append(
                    f"Unknown primitive '{ntype}' on '{n.get('id')}'. "
                    f"Valid primitives: {', '.join(sorted(KNOWN_PRIMITIVES))}."
                )

            tr = n.setdefault("transform", {})
            if isinstance(tr, dict):
                if "pos" in n and isinstance(n["pos"], (list, tuple)) and len(n["pos"]) >= 2:
                    pos_val = n.pop("pos")
                    try:
                        tr.setdefault("tx", float(pos_val[0]))
                        tr.setdefault("ty", float(pos_val[1]))
                        warnings.append(f"Normalized 'pos' -> transform.tx/ty on '{n.get('id')}'.")
                    except (TypeError, ValueError):
                        warnings.append(f"Ignored invalid 'pos' on '{n.get('id')}'.")
                if "x" in n and "tx" not in tr:
                    try:
                        tr["tx"] = float(n.pop("x"))
                    except (TypeError, ValueError):
                        pass
                if "y" in n and "ty" not in tr:
                    try:
                        tr["ty"] = float(n.pop("y"))
                    except (TypeError, ValueError):
                        pass
                if "rot" in tr and "rot_deg" not in tr:
                    try:
                        tr["rot_deg"] = float(tr.pop("rot"))
                    except (TypeError, ValueError):
                        pass
                if "scale" in tr:
                    try:
                        sv = float(tr.pop("scale"))
                        tr.setdefault("sx", sv)
                        tr.setdefault("sy", sv)
                    except (TypeError, ValueError):
                        pass
                try:
                    max_abs_pos = max(max_abs_pos, abs(float(tr.get("tx", 0.0))), abs(float(tr.get("ty", 0.0))))
                except (TypeError, ValueError):
                    pass

            if isinstance(n.get("fill"), str):
                ef = expand_hex(n["fill"])
                if ef != n["fill"]:
                    warnings.append(f"Expanded fill hex '{n['fill']}' -> '{ef}' on '{n.get('id')}'.")
                n["fill"] = ef
            if isinstance(n.get("fill2"), str):
                n["fill2"] = expand_hex(n["fill2"])

            params = n.setdefault("params", {})
            if isinstance(params, dict):
                if ntype in ("sdf_ring", "sdf_arc"):
                    for tk in ("stroke", "stroke_width", "width", "thick", "t"):
                        if tk in params and "thickness" not in params:
                            params["thickness"] = params.pop(tk)
                            warnings.append(f"Mapped alias '{tk}' -> 'thickness' on '{n.get('id')}'.")
                    if ntype == "sdf_arc":
                        for old_a, new_a in (("start", "start_deg"), ("end", "end_deg")):
                            if old_a in params and new_a not in params:
                                params[new_a] = params.pop(old_a)
                                warnings.append(f"Mapped alias '{old_a}' -> '{new_a}' on '{n.get('id')}'.")
                for alias, canonical in PARAM_ALIASES.items():
                    if alias in params and canonical not in params:
                        if ntype == "bezier" and alias == "width":
                            continue
                        if alias == "stroke" and ntype == "bezier":
                            params[canonical] = params.pop(alias)
                            continue
                        if alias != "stroke":
                            params[canonical] = params.pop(alias)
                            warnings.append(f"Mapped alias '{alias}' -> '{canonical}' on '{n.get('id')}'.")
                if ntype in ("bezier", "diffusion_curve"):
                    for p_key, (kx, ky) in (("p0", ("ax", "ay")), ("p1", ("bx", "by")), ("p2", ("cx", "cy"))):
                        pval = params.get(p_key)
                        if isinstance(pval, (list, tuple)) and len(pval) >= 2:
                            try:
                                px_v, py_v = float(pval[0]), float(pval[1])
                            except (TypeError, ValueError):
                                continue
                            params.pop(p_key, None)
                            params.setdefault(kx, px_v)
                            params.setdefault(ky, py_v)
                            warnings.append(f"Unpacked '{p_key}' -> '{kx},{ky}' on '{n.get('id')}'.")
                    for old_k, new_k in (("x0", "ax"), ("y0", "ay"), ("x1", "bx"), ("y1", "by"), ("x2", "cx"), ("y2", "cy")):
                        if old_k in params and new_k not in params:
                            params[new_k] = params.pop(old_k)
                            warnings.append(f"Mapped alias '{old_k}' -> '{new_k}' on '{n.get('id')}'.")
                elif ntype == "sdf_capsule":
                    for p_key, (kx, ky) in (("p0", ("ax", "ay")), ("p1", ("bx", "by"))):
                        pval = params.get(p_key)
                        if isinstance(pval, (list, tuple)) and len(pval) >= 2:
                            try:
                                px_v, py_v = float(pval[0]), float(pval[1])
                            except (TypeError, ValueError):
                                continue
                            params.pop(p_key, None)
                            params.setdefault(kx, px_v)
                            params.setdefault(ky, py_v)
                            warnings.append(f"Unpacked '{p_key}' -> '{kx},{ky}' on '{n.get('id')}'.")
                # Clamp negative geometric sizes safely
                for pos_key in ("r", "w", "h", "rx", "ry", "thickness"):
                    if pos_key in params and isinstance(params[pos_key], (int, float)) and params[pos_key] <= 0:
                        old_v = params[pos_key]
                        params[pos_key] = abs(float(old_v)) if old_v != 0 else 0.05
                        warnings.append(f"Clamped non-positive '{pos_key}={old_v}' -> {params[pos_key]} on '{n.get('id')}'.")

        w = float(meta.get("width", 1024) or 1024)
        h = float(meta.get("height", 1024) or 1024)
        aspect = w / max(h, 1.0)
        if max_abs_pos > 20.0 and not has_3d:
            for n in nodes:
                tr = n.get("transform", {})
                if isinstance(tr, dict):
                    px = float(tr.get("tx", 0.0))
                    py = float(tr.get("ty", 0.0))
                    tr["tx"] = (px / w * 2.0 - 1.0) * aspect
                    tr["ty"] = 1.0 - py / h * 2.0
            warnings.append(
                f"Detected pixel-space coordinates (max={max_abs_pos:.1f}); rescaled to centered Cartesian [-1,1]."
            )
    return data


def heal_scene(raw_or_scene: SceneGraph | dict[str, Any] | str) -> tuple[SceneGraph, list[str]]:
    """Normalize common LLM quirks uniformly across `.gax` and JSON/dict inputs."""
    warnings: list[str] = []

    if isinstance(raw_or_scene, SceneGraph):
        data = raw_or_scene.model_dump()
    elif isinstance(raw_or_scene, dict):
        data = json.loads(json.dumps(raw_or_scene, allow_nan=True))
    elif isinstance(raw_or_scene, str):
        cleaned = strip_markdown_fences(raw_or_scene)
        if cleaned != raw_or_scene.strip():
            warnings.append("Extracted IR block / stripped surrounding prose or fences.")
        if cleaned.lstrip().startswith("{"):
            data = json.loads(cleaned)
        else:
            from .parser import parse_gax

            parsed = parse_gax(cleaned)
            data = parsed.model_dump()
    else:
        raise TypeError(f"Unsupported scene input type: {type(raw_or_scene).__name__}")

    data = _normalize_scene_dict(data, warnings)
    scene = SceneGraph.model_validate(data)
    return scene, warnings
