"""Tests for v0.4.0 native sdf_ring, sdf_arc, vector_icons expert pack, and graceful MCP unknown-expert fallback."""

from __future__ import annotations

import json

import graphaxis
from graphaxis import (
    KNOWN_PRIMITIVES,
    DualVerifier,
    ExpertRegistry,
    GraphAxisEngine,
    analyze_render,
    gax_syntax_reference,
    heal_scene,
)
from graphaxis.engine.svg_export import export_svg
from graphaxis.mcp.server import GraphAxisMCPServer


def test_sdf_ring_and_arc_geometry_rust_numpy_and_svg():
    assert "sdf_ring" in KNOWN_PRIMITIVES
    assert "sdf_arc" in KNOWN_PRIMITIVES
    ref = gax_syntax_reference()
    assert "sdf_ring(r,thickness)" in ref
    assert "sdf_arc(r,thickness,start_deg,end_deg)" in ref
    assert "patch_gax" in ref

    ring_gax = """
META width=160 height=160 background=#000000
N bg z=0 type=bg_grad fill=#000000 fill2=#000000
N r1 z=1 type=sdf_ring tx=0.0 ty=0.0 r=0.50 thickness=0.12 fill=#00ff00 softness=0.004
"""
    for dev in ("cpu", "numpy"):
        res = GraphAxisEngine(device=dev).render(ring_gax)
        rgba = res.rgba
        # Center must stay hollow (black background)
        assert int(rgba[80, 80, 1]) < 20, (dev, rgba[80, 80])
        # Ring perimeter at +x (x = 0.5 -> px = 120) must be bright green
        assert int(rgba[80, 120, 1]) > 180, (dev, rgba[80, 120])

    arc_gax = """
META width=160 height=160 background=#000000
N bg z=0 type=bg_grad fill=#000000 fill2=#000000
N a1 z=1 type=sdf_arc tx=0.0 ty=0.0 r=0.50 thickness=0.12 start_deg=0 end_deg=180 fill=#0088ff softness=0.004
"""
    for dev in ("cpu", "numpy"):
        res = GraphAxisEngine(device=dev).render(arc_gax)
        rgba = res.rgba
        # Top of upper semicircle (y = +0.5 -> py = 40) must be lit blue
        assert int(rgba[40, 80, 2]) > 180, (dev, rgba[40, 80])
        # Bottom of lower semicircle (y = -0.5 -> py = 120) must stay black background
        assert int(rgba[120, 80, 2]) < 20, (dev, rgba[120, 80])

    combo_scene, _ = heal_scene(
        """
META width=160 height=160 background=#000000
N r1 z=1 type=ring r=0.45 stroke=0.05 fill=#38bdf8
N a1 z=2 type=arc r=0.55 width=0.04 start=10 end=170 fill=#f8fafc
"""
    )
    by_id = {n.id: n for n in combo_scene.nodes}
    assert by_id["r1"].type == "sdf_ring"
    assert by_id["r1"].params["thickness"] == 0.05
    assert by_id["a1"].type == "sdf_arc"
    assert by_id["a1"].params["thickness"] == 0.04
    assert by_id["a1"].params["start_deg"] == 10
    assert by_id["a1"].params["end_deg"] == 170

    svg = export_svg(combo_scene, 160, 160)
    assert 'fill="none" stroke="#38bdf8"' in svg
    assert "<path id=\"a1\"" in svg and " A " in svg


def test_vector_icons_expert_pack_and_studio_emblem_render():
    reg = ExpertRegistry()
    exp = reg.get("vector_icons")
    assert exp is not None
    assert sorted(exp.macros.keys()) == ["contact_shadow", "glow_ring", "soft_gloss"]
    assert "studio_emblem" in exp.exemplars

    res = GraphAxisEngine(device="cpu").render(exp.exemplars["studio_emblem"])
    audit = analyze_render(res)
    ver = DualVerifier().verify(res)
    assert audit.nodes_occluded == 0, audit.node_audits
    assert ver.passed is True, ver.issues


def test_mcp_unknown_expert_returns_available_experts_and_syntax_ref():
    srv = GraphAxisMCPServer(device="cpu")
    resp = srv._call_tool("list_and_stack_experts", {"specs": ["soccer_ball"]})
    assert resp["isError"] is True
    payload = json.loads(resp["content"][0]["text"])
    assert "warning" in payload
    assert "soccer_ball" in payload["warning"]
    ids = [e["id"] for e in payload["available_experts"]]
    assert "vector_icons" in ids
    assert "sdf_ring" in payload["syntax_reference"]
    assert "sdf_arc" in payload["syntax_reference"]
    assert graphaxis.__version__ == "0.7.0"
