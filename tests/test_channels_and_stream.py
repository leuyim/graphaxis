"""Tests for multi-channel output, occlusion audit, WCAG, SVG, streaming & GIF timelapse."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import GraphAxisEngine


def test_channels_and_occlusion_detection() -> None:
    gax = """
    META width=160 height=160 background=#000000
    N bg z=0.0 type=bg_grad fill=#0f172a fill2=#1e293b angle=90
    N hidden z=0.2 type=sdf_circle tx=0.0 ty=0.0 r=0.10 fill=#ff0000
    N cover z=0.5 type=sdf_box tx=0.0 ty=0.0 w=0.8 h=0.8 fill=#38bdf8
    N label z=0.8 type=text tx=0.0 ty=0.0 content="HELLO" size=0.22 bold=true color=#0f172a
    """
    engine = GraphAxisEngine(device="cpu")
    res = engine.render(gax, include_svg=True)

    assert res.rgba.shape == (160, 160, 4)
    assert res.depth.shape == (160, 160)
    assert res.normals.shape == (160, 160, 3)
    assert res.masks.shape == (160, 160)
    assert res.depth.max() >= 0.75
    assert res.audit.nodes_occluded >= 1
    assert any(na.node_id == "hidden" and na.occluded for na in res.audit.node_audits)
    assert res.audit.contrast_min is not None and res.audit.contrast_min > 4.5
    assert res.svg is not None and "<svg" in res.svg and "HELLO" in res.svg


def test_streaming_and_timelapse_gif(tmp_path: Path) -> None:
    engine = GraphAxisEngine(device="cpu")
    gax = DEMO_SCENES["04_pixel_sprite"]
    frames = list(engine.render_stream(gax, width=128, height=128))
    assert len(frames) >= 6
    # Coverage should generally grow from first to last frame
    assert frames[-1].audit.coverage_ratio >= frames[0].audit.coverage_ratio

    gif_path = engine.save_timelapse_gif(gax, tmp_path / "sprite.gif", width=160, frame_ms=100)
    assert gif_path.exists() and gif_path.stat().st_size > 1000


def test_save_all_outputs_and_npu_routing_telemetry(tmp_path: Path) -> None:
    engine = GraphAxisEngine(device="npu")
    res = engine.render(DEMO_SCENES["02_marketing_poster"], width=256, height=320, include_svg=True)
    assert res.audit.render_device.startswith(("rust-wgpu", "rust-cpu"))
    assert "aux_ml_device" in res.audit.model_dump()
    assert any("NPU" in w for w in res.audit.warnings)

    written = res.save_outputs(
        tmp_path / "poster.png",
        save_channels=True,
        save_svg=True,
        save_webp=True,
        save_audit=True,
    )
    for key in ("rgb", "webp", "depth", "normals", "masks", "svg", "audit"):
        assert written[key].exists() and written[key].stat().st_size > 0
