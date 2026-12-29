"""Regression & feature tests for GraphAxis v1.7.0:
- Structured Zero-SAM Layer + Coordinate Blueprint in analyze_image()
- Elliptical/circular ROI (roi_ellipse, roi_circle, roi_shape='ellipse')
- EditOp aliases (replace_color, change_color, swap_color)
- Spanish/English plural-aware semantic selection
- Chromatic-safe dark/black recolor separating black leather from dark green grass shadow
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

import graphaxis
from graphaxis import EditOp, HybridImageEditor, analyze_image, edit_ops_reference, select_regions_semantic


def _make_soccer_scene(size: int = 320) -> np.ndarray:
    """Create a synthetic ball-on-grass image with sunlit dark-slate + deep-black panels and dark green shadow."""
    im = Image.new("RGBA", (size, size), (120, 145, 70, 255))
    draw = ImageDraw.Draw(im)
    # Textured grass bands + dark green shadow directly beneath the ball
    draw.rectangle([0, size // 2, size, size], fill=(95, 120, 48, 255))
    cx, cy, r = size // 2, int(size * 0.46), int(size * 0.28)
    # Dark green grass shadow overlapping bottom-left and bottom-right corners of ball bbox
    draw.ellipse([cx - r - 18, cy + r // 2, cx + r + 18, cy + r + 36], fill=(4, 20, 6, 255))
    # Crisp white ball base
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(246, 246, 250, 255))
    # Upper sunlit dark-slate panel (L ~ 0.38, bluish)
    draw.polygon(
        [(cx - 28, cy - r + 24), (cx + 28, cy - r + 24), (cx + 38, cy - r + 58), (cx, cy - r + 76), (cx - 38, cy - r + 58)],
        fill=(58, 64, 92, 255),
    )
    # Center deep-black panel (L ~ 0.12)
    draw.polygon(
        [(cx - 30, cy - 10), (cx + 30, cy - 10), (cx + 40, cy + 28), (cx, cy + 48), (cx - 40, cy + 28)],
        fill=(12, 14, 18, 255),
    )
    # Lower deep-black panel right next to dark green grass shadow
    draw.polygon(
        [(cx - 26, cy + r - 38), (cx + 26, cy + r - 38), (cx + 20, cy + r - 6), (cx - 20, cy + r - 6)],
        fill=(10, 11, 16, 255),
    )
    return np.asarray(im, dtype=np.uint8)


def test_v144_version_and_edit_ref() -> None:
    assert graphaxis.__version__ == "1.8.0"
    ref = edit_ops_reference()
    assert "roi_ellipse" in ref
    assert "edit_targets" in ref


def test_v144_analyze_image_blueprint() -> None:
    arr = _make_soccer_scene(320)
    info = analyze_image(arr, n_regions=16)

    assert "llm_scene_brief" in info and "FOREGROUND" in info["llm_scene_brief"]
    assert "layers" in info and "foreground" in info["layers"] and "background" in info["layers"]
    assert "edit_targets" in info and isinstance(info["edit_targets"], dict)

    fg = info["layers"]["foreground"]
    assert fg["shape_hint"] in ("circular", "elliptical")
    assert len(fg["bbox_px"]) == 4
    assert len(fg["bbox_norm"]) == 4
    assert len(fg["bbox_cartesian"]) == 4
    assert len(fg["dimensions_px"]) == 2
    assert fg["ellipse_norm"] is not None and len(fg["ellipse_norm"]) == 4
    assert any(sl["color_name"] == "black" for sl in fg["color_sublayers"])
    assert any(sl["color_name"] == "white" for sl in fg["color_sublayers"])
    assert "foreground_black" in info["edit_targets"]

    # Enriched region metadata with all coordinate systems
    r0 = info["regions"][0]
    for key in ("region_id", "layer", "color_name", "pixel_count", "dimensions_px", "bbox_px", "bbox_norm", "bbox", "centroid_px", "centroid_norm", "ellipse_norm"):
        assert key in r0


def test_v144_op_aliases_and_ellipse_parsing() -> None:
    for alias in ("replace_color", "change_color", "swap_color", "recolor_region", "fill_color"):
        op = EditOp.from_dict({"op": alias, "roi_ellipse": [0.5, 0.5, 0.25, 0.25], "color": "#d91e2a"})
        assert op.op == "recolor"
        assert op.roi_ellipse == [0.5, 0.5, 0.25, 0.25]

    op_c = EditOp.from_dict({"op": "recolor", "roi_circle": [0.5, 0.5, 0.3], "color": "#ff0000"})
    assert op_c.roi_ellipse == [0.5, 0.5, 0.3, 0.3]

    op_s = EditOp.from_dict({"op": "recolor", "roi_box": [0.2, 0.2, 0.8, 0.8], "roi_shape": "ellipse", "color": "#ff0000"})
    assert op_s.roi_shape == "ellipse"


def test_v144_spanish_plural_semantic_selection() -> None:
    arr = _make_soccer_scene(320)
    sel = select_regions_semantic(arr, "recuadros negros del balon", n_regions=16)
    assert sel.source_color is not None
    assert sel.roi_ellipse is not None
    assert sel.tolerance >= 0.4


def test_v144_zero_bleed_black_to_red_semantic_and_blueprint() -> None:
    arr = _make_soccer_scene(320)
    info = analyze_image(arr, n_regions=16)
    editor = HybridImageEditor(arr, n_regions=16)

    # 1) Pure semantic 1-shot edit
    res_sem = editor.apply([EditOp.from_dict({"op": "recolor", "query": "recuadros negros del balon", "color": "#d91e2a"})])
    # 2) Direct blueprint edit_targets edit
    target_op = dict(info["edit_targets"]["foreground_black"])
    target_op["color"] = "#d91e2a"
    res_bp = editor.apply([EditOp.from_dict(target_op)])

    cx, cy, r = 160, int(320 * 0.46), int(320 * 0.28)
    for label, res in (("semantic", res_sem), ("blueprint", res_bp)):
        out = res.rgba
        assert res.untouched_preserved_ratio == 1.0, f"{label}: untouched corrupted"
        # Center deep-black panel turned strongly red
        center_px = out[cy + 12, cx, :3]
        assert int(center_px[0]) > 140 and int(center_px[0]) > int(center_px[1]) + 70, f"{label}: center not red: {center_px}"
        # Upper sunlit dark-slate panel also turned red
        upper_px = out[cy - r + 45, cx, :3]
        assert int(upper_px[0]) > 140 and int(upper_px[0]) > int(upper_px[2]) + 50, f"{label}: upper panel not red: {upper_px}"
        # White hexagon stays crisp white
        white_px = out[cy - 4, cx + 52, :3]
        assert int(white_px[0]) > 220 and int(white_px[1]) > 220 and int(white_px[2]) > 220, f"{label}: white shifted: {white_px}"
        # Dark green grass shadow corner below ball stays 100% untouched (no red rectangle!)
        grass_sh_l = out[cy + r + 10, cx - r - 5, :3]
        orig_sh_l = arr[cy + r + 10, cx - r - 5, :3]
        assert np.array_equal(grass_sh_l, orig_sh_l), f"{label}: grass shadow bled: {grass_sh_l} vs {orig_sh_l}"
        grass_sh_r = out[cy + r + 10, cx + r + 5, :3]
        orig_sh_r = arr[cy + r + 10, cx + r + 5, :3]
        assert np.array_equal(grass_sh_r, orig_sh_r), f"{label}: grass shadow right bled: {grass_sh_r} vs {orig_sh_r}"
