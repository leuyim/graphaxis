"""Embedded-font text overlay compositor with real pixel-level WCAG contrast audit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..ir.schema import SceneGraph
from .numpy_backend import parse_color_rgba, resolve_layout_transforms

_FONTS_DIR = Path(__file__).resolve().parent.parent / "assets" / "fonts"


def _load_font(family: str, bold: bool, px_size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    fam = (family or "sans").lower()
    if "mono" in fam:
        fname = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    else:
        fname = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    path = _FONTS_DIR / fname
    if path.exists():
        return ImageFont.truetype(str(path), max(8, px_size))
    return ImageFont.load_default()


def _rel_luminance(rgb01: np.ndarray) -> np.ndarray:
    lin = np.where(rgb01 <= 0.04045, rgb01 / 12.92, ((rgb01 + 0.055) / 1.055) ** 2.4)
    return 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]


def _wcag_ratio(lum_a: float, lum_b: float) -> float:
    hi, lo = max(lum_a, lum_b), min(lum_a, lum_b)
    return (hi + 0.05) / (lo + 0.05)


def composite_text_nodes(
    scene: SceneGraph,
    rgba: np.ndarray,
    depth: np.ndarray,
    masks: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
    """Render `text` nodes on top of the rasterized frame using bundled fonts."""
    text_indices = [i for i, n in enumerate(scene.nodes) if n.type == "text" and n.visible > 0.0]
    if not text_indices:
        return rgba, depth, masks, {}

    sc, worlds = resolve_layout_transforms(scene)
    h, w = rgba.shape[:2]
    aspect = w / h

    img = Image.fromarray(rgba, mode="RGBA")
    contrasts: dict[str, float] = {}

    for idx in sorted(text_indices, key=lambda i: (sc.nodes[i].z, i)):
        n = sc.nodes[idx]
        p = n.params
        content = str(p.get("content", p.get("text", ""))).replace("\\n", "\n")
        if not content:
            continue

        tx = float(worlds[idx][0, 2])
        ty = float(worlds[idx][1, 2])
        cx = (tx / aspect + 1.0) * 0.5 * w
        cy = (1.0 - ty) * 0.5 * h

        try:
            size_cart = float(p.get("size", 0.08))
            if not np.isfinite(size_cart) or size_cart <= 0.0:
                size_cart = 0.08
        except (TypeError, ValueError):
            size_cart = 0.08
        px_size = max(10, min(512, int(round(size_cart * h * 0.5))))
        bold = bool(p.get("bold", False))
        font_name = str(p.get("font", "sans"))
        align = str(p.get("align", "center")).lower()
        if align not in ("left", "center", "right"):
            align = "center"
        auto_fit = bool(p.get("auto_fit", True))
        try:
            box_w_cart = float(p.get("box_w", 0.0))
            if not np.isfinite(box_w_cart) or box_w_cart < 0.0:
                box_w_cart = 0.0
        except (TypeError, ValueError):
            box_w_cart = 0.0
        max_px_w = (box_w_cart / (2.0 * aspect)) * w if box_w_cart > 0 else w * 0.92

        font = _load_font(font_name, bold, px_size)
        probe_draw = ImageDraw.Draw(img)

        def measure(f: Any) -> tuple[int, int]:
            bb = probe_draw.multiline_textbbox((0, 0), content, font=f, align=align)
            return int(bb[2] - bb[0]), int(bb[3] - bb[1])

        tw, th = measure(font)
        if auto_fit and tw > max_px_w and px_size > 10:
            scale = max(0.3, max_px_w / max(tw, 1))
            px_size = max(10, int(px_size * scale))
            font = _load_font(font_name, bold, px_size)
            tw, th = measure(font)

        col_spec = p.get("color", n.fill or "#f8fafc")
        col_f = parse_color_rgba(str(col_spec), sc.palette, (0.97, 0.98, 0.99, 1.0))
        col_u8 = tuple(int(round(min(max(float(c), 0.0), 1.0) * 255)) for c in col_f)

        x0 = cx - tw * 0.5 if align == "center" else (cx - tw if align == "right" else cx)
        y0 = cy - th * 0.5

        # Sample real underlying pixel luminance inside text bbox for WCAG audit
        ix0 = max(0, int(x0))
        iy0 = max(0, int(y0))
        ix1 = min(w, int(x0 + tw) + 1)
        iy1 = min(h, int(y0 + th) + 1)
        if ix1 > ix0 and iy1 > iy0:
            bg_patch = np.asarray(img)[iy0:iy1, ix0:ix1, :3].astype(np.float32) / 255.0
            bg_lum = float(np.median(_rel_luminance(bg_patch)))
            fg_lum = float(_rel_luminance(col_f[:3]))
            contrasts[n.id] = round(_wcag_ratio(fg_lum, bg_lum), 2)

        layer = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        ldraw = ImageDraw.Draw(layer)
        ldraw.multiline_text((x0, y0), content, font=font, fill=col_u8, align=align)
        layer_arr = np.asarray(layer)
        hit = layer_arr[..., 3] > 120
        depth = np.where(hit, min(max(n.z, 0.0), 1.0), depth)
        masks = np.where(hit, idx + 1, masks)
        img = Image.alpha_composite(img, layer)

    return np.asarray(img, dtype=np.uint8).copy(), depth, masks, contrasts
