"""Regression tests for GraphAxis v1.7.0:
- Daylight sky + procedural 3D grass pitch + FIFA Telstar pillowed soccer ball (0 warnings)
- Specular highlight completion inside sunlit black panels without bleeding onto white hexagons or grass
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw

import graphaxis
from graphaxis import (
    EditOp,
    ExpertRegistry,
    GraphAxisEngine,
    HybridImageEditor,
    analyze_image,
    compute_ssim,
)
from graphaxis.ir.schema import VALID_PATTERNS, VALID_SKIES


def test_v160_version_and_ir_allowlists() -> None:
    assert graphaxis.__version__ == "1.7.0"
    assert "daylight" in VALID_SKIES and "stadium" in VALID_SKIES
    assert "grass" in VALID_PATTERNS and "turf" in VALID_PATTERNS


def test_v160_soccer_ball_3d_daylight_grass_no_warnings() -> None:
    gax = ExpertRegistry().get("studio_3d").exemplars["soccer_ball_3d"]
    eng = GraphAxisEngine(device="cpu", cache_max_entries=0)
    r_bal = eng.render(gax, width=256, height=256, quality="balanced")
    r_max = eng.render(gax, width=256, height=256, quality="studio_max")
    assert r_bal.audit.render_device == "rust-raymarch3d"
    assert not r_bal.warnings, r_bal.warnings
    assert not r_max.warnings, r_max.warnings
    # Grass foreground should be distinctly green & textured
    grass = r_max.rgba[215:248, 40:215, :3].astype(np.float32)
    assert grass[:, :, 1].mean() > grass[:, :, 0].mean() + 10.0
    assert grass[:, :, 1].mean() > grass[:, :, 2].mean() + 25.0
    assert grass.std() > 8.0
    # Consistent balanced vs studio_max fidelity
    ssim = compute_ssim(r_bal.rgba, r_max.rgba)
    assert ssim >= 0.96, f"balanced vs studio_max SSIM={ssim:.4f}"


def test_v160_specular_glare_completion_no_white_bleed() -> None:
    size = 320
    im = Image.new("RGBA", (size, size), (118, 145, 68, 255))
    draw = ImageDraw.Draw(im)
    cx, cy, r = size // 2, int(size * 0.46), int(size * 0.28)
    # Dark green grass shadow beneath ball
    draw.ellipse([cx - r - 14, cy + r // 2, cx + r + 14, cy + r + 32], fill=(4, 20, 6, 255))
    # Bright white ball
    draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(246, 246, 250, 255))
    # Upper black panel with smooth sunlit slate-gray specular glare inside it
    draw.polygon(
        [(cx - 32, cy - r + 20), (cx + 32, cy - r + 20), (cx + 42, cy - r + 58), (cx, cy - r + 76), (cx - 42, cy - r + 58)],
        fill=(22, 24, 34, 255),
    )
    arr_tmp = np.asarray(im, dtype=np.float32)
    yy_g, xx_g = np.ogrid[:size, :size]
    gx, gy = cx + 4, cy - r + 45
    g_fall = np.exp(-(((xx_g - gx) / 14.0) ** 2 + ((yy_g - gy) / 11.0) ** 2))
    g_mask = (g_fall > 0.08) & (arr_tmp[..., 0] < 60)
    for ch_i, peak in enumerate((148.0, 154.0, 174.0)):
        arr_tmp[..., ch_i] = np.where(g_mask, arr_tmp[..., ch_i] * (1.0 - g_fall) + peak * g_fall, arr_tmp[..., ch_i])
    im = Image.fromarray(np.clip(arr_tmp, 0, 255).astype(np.uint8), mode="RGBA")
    draw = ImageDraw.Draw(im)
    # Lower black panel
    draw.polygon(
        [(cx - 28, cy + r - 38), (cx + 28, cy + r - 38), (cx + 22, cy + r - 4), (cx - 22, cy + r - 4)],
        fill=(10, 12, 16, 255),
    )
    arr = np.asarray(im, dtype=np.uint8)
    info = analyze_image(arr, n_regions=16)
    bp = dict(info["edit_targets"]["foreground_black"])
    bp["color"] = "#d91e2a"
    res = HybridImageEditor(arr, n_regions=16).apply([EditOp.from_dict(bp)])
    assert res.untouched_preserved_ratio == 1.0
    # Specular patch inside upper dark panel turned red
    glare_px = res.rgba[cy - r + 45, cx + 4, :3]
    assert int(glare_px[0]) > 140 and int(glare_px[0]) > int(glare_px[2]) + 40, glare_px
    # Surrounding white ball center stayed pure white
    white_px = res.rgba[cy, cx, :3]
    assert int(white_px[0]) > 230 and int(white_px[1]) > 230 and int(white_px[2]) > 230, white_px
    # Dark green grass shadow corner stayed bit-identical
    assert np.array_equal(res.rgba[cy + r + 10, cx - r - 2, :3], arr[cy + r + 10, cx - r - 2, :3])
