"""Deterministic Auto-Healer for LLM-generated GraphAxis IR."""

from __future__ import annotations

import json
import math
import re
from typing import Any

from .schema import SceneGraph

_FENCE_RE = re.compile(r"^\s*```(?:gax|json|yaml|text)?\s*\r?\n(.*?)\r?\n\s*```\s*$", re.DOTALL | re.IGNORECASE)
_HEX3_RE = re.compile(r"^#([0-9a-fA-F])([0-9a-fA-F])([0-9a-fA-F])$")

PARAM_ALIASES = {
    "radius": "r",
    "rad": "r",
    "width": "w",
    "height": "h",
    "rx_box": "w",
    "round": "corner",
    "corner_radius": "corner",
    "pts": "points",
    "text": "content",
    "stroke": "width",
    "stroke_width": "width",
    "sigma_x": "sx",
    "sigma_y": "sy",
    "amp_g": "amplitude",
}


def strip_markdown_fences(raw: str) -> str:
    txt = raw.strip()
    m = _FENCE_RE.match(txt)
    if m:
        return m.group(1).strip()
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


def heal_scene(raw_or_scene: SceneGraph | dict[str, Any] | str) -> tuple[SceneGraph, list[str]]:
    """Normalize common LLM quirks while strictly rejecting unsafe/corrupt graphs."""
    warnings: list[str] = []

    if isinstance(raw_or_scene, SceneGraph):
        data = raw_or_scene.model_dump()
    elif isinstance(raw_or_scene, dict):
        data = json.loads(json.dumps(raw_or_scene, allow_nan=True))
    elif isinstance(raw_or_scene, str):
        cleaned = strip_markdown_fences(raw_or_scene)
        if cleaned != raw_or_scene.strip():
            warnings.append("Stripped Markdown code fences from IR input.")
        if cleaned.lstrip().startswith("{"):
            data = json.loads(cleaned)
        else:
            from .parser import parse_gax
            return parse_gax(cleaned), warnings
    else:
        raise TypeError(f"Unsupported scene input type: {type(raw_or_scene).__name__}")

    _check_no_bad_floats(data)

    # Expand #rgb -> #rrggbb in palette and fills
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
    if isinstance(meta, dict) and isinstance(meta.get("background"), str):
        meta["background"] = expand_hex(meta["background"])

    # Normalize nodes
    nodes = data.get("nodes", [])
    if isinstance(nodes, list):
        max_abs_pos = 0.0
        for n in nodes:
            if not isinstance(n, dict):
                continue
            tr = n.setdefault("transform", {})
            if isinstance(tr, dict):
                if "pos" in n and isinstance(n["pos"], (list, tuple)) and len(n["pos"]) >= 2:
                    pos_val = n.pop("pos")
                    tr.setdefault("tx", float(pos_val[0]))
                    tr.setdefault("ty", float(pos_val[1]))
                    warnings.append(f"Normalized 'pos' -> transform.tx/ty on '{n.get('id')}'.")
                if "x" in n and "tx" not in tr:
                    tr["tx"] = float(n.pop("x"))
                if "y" in n and "ty" not in tr:
                    tr["ty"] = float(n.pop("y"))
                if "rot" in tr and "rot_deg" not in tr:
                    tr["rot_deg"] = float(tr.pop("rot"))
                if "scale" in tr:
                    sv = float(tr.pop("scale"))
                    tr.setdefault("sx", sv)
                    tr.setdefault("sy", sv)
                max_abs_pos = max(max_abs_pos, abs(float(tr.get("tx", 0.0))), abs(float(tr.get("ty", 0.0))))

            if isinstance(n.get("fill"), str):
                ef = expand_hex(n["fill"])
                if ef != n["fill"]:
                    warnings.append(f"Expanded fill hex '{n['fill']}' -> '{ef}' on '{n.get('id')}'.")
                n["fill"] = ef
            if isinstance(n.get("fill2"), str):
                n["fill2"] = expand_hex(n["fill2"])

            params = n.setdefault("params", {})
            if isinstance(params, dict):
                for alias, canonical in PARAM_ALIASES.items():
                    if alias in params and canonical not in params:
                        # Only map width->w for box/rbox, not bezier stroke width
                        if n.get("type") == "bezier" and alias == "width":
                            continue
                        if n.get("type") == "gaussian2d" and alias in ("sx", "sy"):
                            continue
                        if alias == "stroke" and n.get("type") == "bezier":
                            params[canonical] = params.pop(alias)
                            continue
                        if alias != "stroke":
                            params[canonical] = params.pop(alias)
                            warnings.append(f"Mapped alias '{alias}' -> '{canonical}' on '{n.get('id')}'.")

        # Heuristic: if coordinates look like pixel space (> 20), normalize to centered Cartesian
        w = float(meta.get("width", 1024) or 1024)
        h = float(meta.get("height", 1024) or 1024)
        aspect = w / max(h, 1.0)
        if max_abs_pos > 20.0:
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

    scene = SceneGraph.model_validate(data)
    return scene, warnings
