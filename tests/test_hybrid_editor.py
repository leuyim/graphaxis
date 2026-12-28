"""Tests for Phase 2b non-destructive hybrid image editor."""

from __future__ import annotations

import numpy as np

from graphaxis.edit import EditOp, HybridImageEditor, inpaint_harmonic_patch
from graphaxis.img2graph import rgb_to_oklch_array


def _synthetic_photo(h: int = 192, w: int = 192) -> np.ndarray:
    img = np.zeros((h, w, 4), dtype=np.uint8)
    img[..., :3] = (25, 38, 62)
    img[..., 3] = 255
    # Textured blue-ish box in the center
    y0, y1, x0, x1 = h // 3, 2 * h // 3, w // 3, 2 * w // 3
    grad = np.linspace(0.65, 1.0, x1 - x0, dtype=np.float32)[None, :, None]
    base = np.array([[[40.0, 145.0, 235.0]]], dtype=np.float32)
    img[y0:y1, x0:x1, :3] = np.clip(base * grad, 0, 255).astype(np.uint8)
    return img


def test_oklch_recolor_preserves_luminance_and_untouched_pixels() -> None:
    photo = _synthetic_photo()
    editor = HybridImageEditor(photo, n_regions=9)
    res = editor.apply([EditOp(op="recolor", position="center", color="#f97316", strength=1.0, feather_px=0.0)], device="cpu")
    assert res.untouched_preserved_ratio == 1.0
    assert res.psnr_untouched == 100.0

    # Verify hue shifted toward orange inside edited center while luminance stays close
    edited = res.edited_mask
    assert np.any(edited)
    ok_before = rgb_to_oklch_array(photo[..., :3][edited][None, ...])[0]
    ok_after = rgb_to_oklch_array(res.rgba[..., :3][edited][None, ...])[0]
    l_diff = float(np.mean(np.abs(ok_before[:, 0] - ok_after[:, 0])))
    assert l_diff < 0.08, f"Luminance drifted too much during OKLCH recolor: {l_diff:.4f}"
    # Pixels changed noticeably in RGB
    assert float(np.mean(np.abs(photo[..., :3][edited].astype(float) - res.rgba[..., :3][edited].astype(float)))) > 20.0


def test_inpaint_harmonic_keeps_unmasked_bit_identical() -> None:
    photo = _synthetic_photo()
    hole = np.zeros((photo.shape[0], photo.shape[1]), dtype=bool)
    # Paint a bright white defect inside the dark background
    photo[20:36, 20:36, :3] = 255
    hole[20:36, 20:36] = True
    out = inpaint_harmonic_patch(photo, hole)
    assert np.array_equal(out[~hole], photo[~hole])
    # Filled defect should converge back near background color (25, 38, 62)
    err = float(np.mean(np.abs(out[hole, :3].astype(float) - np.array([25, 38, 62]))))
    assert err < 8.0, f"Inpaint residual error too high: {err:.2f}"


def test_bokeh_replace_bg_warp_and_overlay() -> None:
    photo = _synthetic_photo()
    editor = HybridImageEditor(photo, n_regions=9)
    ov = """
    META width=192 height=192
    N bar z=0.8 type=sdf_rbox tx=0.0 ty=0.80 w=1.4 h=0.22 corner=0.04 fill=#0f172a
    N txt z=0.9 type=text center_in=bar content="OFFER" size=0.12 bold=true color=#f8fafc box_w=1.2
    """
    res = editor.apply(
        [
            EditOp(op="bokeh", position="foreground", blur_radius=6.0),
            EditOp(op="overlay", overlay_scene=ov),
        ],
        device="cpu",
    )
    assert res.rgba.shape == photo.shape
    assert res.untouched_preserved_ratio == 1.0

    # Replace background & warp
    res2 = editor.apply(
        [
            EditOp(op="replace_bg", position="foreground", bg_color="#111827"),
            EditOp(op="warp", position="center", dx=0.15, dy=0.05, scale=0.95, rot_deg=8.0),
        ],
        device="cpu",
    )
    assert res2.rgba.shape == photo.shape
    assert not np.array_equal(res2.rgba, photo)
