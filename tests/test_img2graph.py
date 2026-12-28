"""Tests for Phase 2a img2graph segmentation, decomposition, and objective metrics."""

from __future__ import annotations

import numpy as np
import pytest

from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import GraphAxisEngine
from graphaxis.img2graph import (
    compute_mean_delta_e,
    compute_psnr,
    compute_ssim,
    image_to_graph,
    segment_image,
)
from graphaxis.ir.parser import parse_gax, scene_to_gax


def test_metrics_identity_and_divergence() -> None:
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    assert compute_ssim(img, img) == pytest.approx(1.0, abs=1e-4)
    assert compute_psnr(img, img) == 100.0
    assert compute_mean_delta_e(img, img) == pytest.approx(0.0, abs=1e-4)

    shifted = np.clip(img.astype(np.int16) + 50, 0, 255).astype(np.uint8)
    assert compute_ssim(img, shifted) < 0.98
    assert compute_psnr(img, shifted) < 25.0
    assert compute_mean_delta_e(img, shifted) > 5.0


def test_segment_image_fast_and_complete() -> None:
    engine = GraphAxisEngine(device="cpu")
    res = engine.render(DEMO_SCENES["04_pixel_sprite"], width=256, height=256)
    seg = segment_image(res.rgba, n_regions=12)
    assert seg.labels.shape == (256, 256)
    assert len(seg.regions) >= 4
    assert seg.segment_ms < 2000.0
    assert any(r.touches_border for r in seg.regions)
    assert abs(sum(r.area_ratio for r in seg.regions) - 1.0) < 0.02


@pytest.mark.parametrize("mode", ["gaussians", "regions", "hybrid"])
def test_image_to_graph_modes_and_roundtrip(mode: str) -> None:
    engine = GraphAxisEngine(device="cpu")
    ref = engine.render(DEMO_SCENES["01_cyber_sunset"], width=256, height=256)
    dec = image_to_graph(ref.rgba, mode=mode, n_primitives=48, width=256, height=256, verify=True, device="cpu")
    assert dec.ssim is not None
    assert dec.psnr is not None
    assert dec.delta_e is not None
    assert dec.preview_rgba is not None
    # Verify round-trip .gax serialization stays valid
    reloaded = parse_gax(scene_to_gax(dec.scene))
    assert len(reloaded.nodes) == len(dec.scene.nodes)
    if mode in ("gaussians", "hybrid"):
        assert dec.ssim >= 0.65, f"{mode} SSIM too low: {dec.ssim}"
