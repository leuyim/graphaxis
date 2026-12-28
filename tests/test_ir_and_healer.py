"""Tests for .gax IR parsing, Auto-Healer, differential PATCH, and OWASP bounds."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from graphaxis.ir import apply_patch, heal_scene, parse_gax, scene_to_gax


def test_parse_and_roundtrip_gax() -> None:
    gax = """
    META title="Test" width=256 height=256 seed=9 ambient=0.3
    P 0:#0f172a 1:#38bdf8 2:#f8fafc
    M 0:rough=0.8,elev=0.0 1:rough=0.2,metal=0.4,elev=0.5,emissive=0.3
    L 0:x=0.2,y=0.4,z=0.9,color=2,intensity=1.2,radius=1.5
    N bg z=0.0 type=bg_grad fill=0 fill2=1 angle=90 mat=0
    N orb z=0.3 type=sdf_circle tx=0.1 ty=-0.2 r=0.25 fill=1 mat=1
    """
    scene = parse_gax(gax)
    assert scene.meta.width == 256
    assert scene.meta.seed == 9
    assert len(scene.nodes) == 2
    assert scene.nodes[1].params["r"] == pytest.approx(0.25)

    text2 = scene_to_gax(scene)
    scene2 = parse_gax(text2)
    assert len(scene2.nodes) == 2
    assert scene2.nodes[1].transform.tx == pytest.approx(0.1)


def test_healer_fences_hex_aliases_and_pixel_rescale() -> None:
    raw = """```json
    {
      "meta": {"width": 1000, "height": 1000, "background": "#000"},
      "palette": ["#fff", "#f0a"],
      "nodes": [
        {"id": "c1", "type": "sdf_circle", "pos": [500, 500], "fill": "#0f0", "params": {"radius": 0.25}}
      ]
    }
    ```"""
    scene, warnings = heal_scene(raw)
    assert scene.meta.background == "#000000"
    assert scene.palette == ["#ffffff", "#ff00aa"]
    assert scene.nodes[0].fill == "#00ff00"
    assert scene.nodes[0].params["r"] == pytest.approx(0.25)
    assert scene.nodes[0].transform.tx == pytest.approx(0.0, abs=1e-4)
    assert scene.nodes[0].transform.ty == pytest.approx(0.0, abs=1e-4)
    assert any("fences" in w.lower() for w in warnings)
    assert any("pixel-space" in w.lower() for w in warnings)


def test_differential_patch_ops() -> None:
    scene = parse_gax(
        """
        META width=128 height=128
        N a z=0.2 type=sdf_circle tx=0.0 ty=0.0 r=0.2 fill=#ff5500
        """
    )
    patched = apply_patch(
        scene,
        """
        MOVE a dx=0.25 dy=-0.1
        SCALE a factor=1.5
        ROTATE a deg=30
        SET a fill=#00ccff r=0.3
        ADD N b z=0.4 type=sdf_box w=0.2 h=0.2 fill=#ffffff
        """,
    )
    assert len(patched.nodes) == 2
    assert patched.nodes[0].transform.tx == pytest.approx(0.25)
    assert patched.nodes[0].transform.ty == pytest.approx(-0.1)
    assert patched.nodes[0].transform.sx == pytest.approx(1.5)
    assert patched.nodes[0].transform.rot_deg == pytest.approx(30.0)
    assert patched.nodes[0].fill == "#00ccff"
    assert patched.nodes[0].params["r"] == pytest.approx(0.3)

    removed = apply_patch(patched, "DEL b")
    assert len(removed.nodes) == 1


def test_owasp_rejects_cycles_nan_and_oversized() -> None:
    with pytest.raises(ValidationError):
        heal_scene(
            {
                "meta": {"width": 9999, "height": 128},
                "nodes": [],
            }
        )

    with pytest.raises(ValueError, match="Non-finite"):
        heal_scene(
            {
                "meta": {"width": 128, "height": 128},
                "nodes": [{"id": "n1", "type": "sdf_circle", "transform": {"tx": float("nan")}}],
            }
        )

    with pytest.raises(ValidationError, match="Cycle"):
        heal_scene(
            {
                "meta": {"width": 128, "height": 128},
                "nodes": [
                    {"id": "a", "parent": "b", "type": "sdf_circle"},
                    {"id": "b", "parent": "a", "type": "sdf_circle"},
                ],
            }
        )

    too_many = [{"id": f"n{i}", "type": "sdf_circle"} for i in range(4097)]
    with pytest.raises(ValidationError, match="Too many nodes"):
        heal_scene({"meta": {"width": 64, "height": 64}, "nodes": too_many})
