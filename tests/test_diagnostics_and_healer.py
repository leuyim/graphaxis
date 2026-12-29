"""Tests for v0.3.1 diagnostics (occluded_by), expanded healer aliases, and .gax syntax reference."""

from __future__ import annotations

import json

import graphaxis
from graphaxis import (
    KNOWN_PRIMITIVES,
    DualVerifier,
    GraphAxisEngine,
    analyze_render,
    gax_syntax_reference,
    heal_scene,
    summarize_for_llm,
)
from graphaxis.mcp.server import GraphAxisMCPServer


def test_gax_syntax_reference_lists_all_primitives():
    ref = gax_syntax_reference()
    for prim in KNOWN_PRIMITIVES:
        assert prim in ref, f"Missing primitive '{prim}' in gax_syntax_reference()"
    assert "higher z draws ON TOP" in ref
    assert "bezier(ax,ay,bx,by,cx,cy,width)" in ref
    assert "bezier(p0,p1,p2" not in ref


def test_occluded_by_identifies_covering_node_and_resolves_when_reordered():
    occluded_gax = """
META width=192 height=192 style=default
P 0:#0e2b1d 1:#ffffff 2:#8fa0b0
N bg z=0 type=bg_grad fill=0 fill2=0
N ball z=0.2 type=sdf_circle tx=0.0 ty=0.0 r=0.55 fill=1
N rim z=0.24 type=sdf_circle tx=0.0 ty=0.0 r=0.553 fill=2
"""
    engine = GraphAxisEngine(device="cpu")
    res = engine.render(occluded_gax)
    audit = analyze_render(res)
    ball_audit = next(na for na in audit.node_audits if na.node_id == "ball")
    assert ball_audit.occluded is True
    assert any("rim (z=0.24)" in occ for occ in ball_audit.occluded_by), ball_audit.occluded_by

    summary = summarize_for_llm(audit)
    assert "fully occluded by:" in summary
    assert "rim (z=0.24)" in summary

    verdict = DualVerifier().verify(res)
    occ_issues = [i for i in verdict.issues if i.code in ("OCCLUDED_NODES", "HIGH_OCCLUSION")]
    assert occ_issues, verdict.issues
    assert "rim (z=0.24)" in occ_issues[0].message
    assert "rim (z=0.24)" in occ_issues[0].fix_hint

    fixed_gax = occluded_gax.replace("z=0.24", "z=0.18")
    res_fixed = engine.render(fixed_gax)
    audit_fixed = analyze_render(res_fixed)
    ball_fixed = next(na for na in audit_fixed.node_audits if na.node_id == "ball")
    assert ball_fixed.occluded is False
    assert ball_fixed.occluded_by == []


def test_healer_aliases_and_unknown_primitive_warnings():
    raw_gax = """
META width=128 height=128
P 0:#112233 1:#ffffff
N r1 z=0.2 type=sdf_rect w=0.4 h=0.4 fill=1
N l1 z=0.2 type=sdf_line ax=-0.3 ay=0.0 bx=0.3 by=0.0 r=0.02 fill=1
N p1 z=0.2 type=sdf_poly points=[[0,0.2],[0.2,-0.2],[-0.2,-0.2]] fill=1
N o1 z=0.2 type=sdf_oval rx=0.2 ry=0.1 fill=1
N d1 z=0.2 type=sdf_disc r=0.1 fill=1
N s1 z=0.3 type=sdf_star r=0.2 inner=0.85 sides=6 fill=1
N bad z=0.4 type=totally_unknown_shape r=0.1 fill=1
"""
    scene, warnings = heal_scene(raw_gax)
    by_id = {n.id: n for n in scene.nodes}
    assert by_id["r1"].type == "sdf_box"
    assert by_id["l1"].type == "sdf_capsule"
    assert by_id["p1"].type == "sdf_polygon"
    assert by_id["o1"].type == "sdf_ellipse"
    assert by_id["d1"].type == "sdf_circle"
    assert by_id["s1"].params.get("points") == 6
    assert "sides" not in by_id["s1"].params
    assert any("totally_unknown_shape" in w and "sdf_polygon" in w for w in warnings), warnings

    engine = GraphAxisEngine(device="cpu")
    res = engine.render(scene)
    assert any("totally_unknown_shape" in w and "Valid primitives:" in w and "sdf_polygon" in w for w in res.warnings), res.warnings


def test_mcp_includes_syntax_reference_on_warnings_and_experts():
    srv = GraphAxisMCPServer(device="cpu")
    exp_resp = srv._call_tool("list_and_stack_experts", {})
    exp_payload = json.loads(exp_resp["content"][0]["text"])
    assert "syntax_reference" in exp_payload
    assert "sdf_polygon" in exp_payload["syntax_reference"]

    warn_gax = """
META width=128 height=128
P 0:#0e2b1d 1:#ffffff 2:#8fa0b0
N ball z=0.2 type=sdf_circle r=0.55 fill=1
N rim z=0.24 type=sdf_circle r=0.553 fill=2
"""
    ren_resp = srv._call_tool("render_graph", {"gax": warn_gax, "width": 128, "height": 128})
    ren_payload = json.loads(ren_resp["content"][0]["text"])
    assert ren_payload["warnings"]
    assert "syntax_reference" in ren_payload
    assert "rim (z=0.24)" in ren_payload["summary"]
    assert graphaxis.__version__ == "1.8.0"


def test_healer_unpacks_bezier_and_capsule_point_pairs_and_renders_distinct_curves():
    raw_gax = """
META width=256 height=256 style=default
P 0:#062a1d 1:#9fb6c9 2:#f7fbff
N bg z=0 type=bg_grad fill=0 fill2=0
N cost1 z=6 type=bezier fill=1 p0=[0.0,0.25] p1=[0.06,0.35] p2=[0.12,0.45] width=0.02
N cost2 z=6 type=bezier fill=1 p0=[0.20,0.10] p1=[0.35,0.10] p2=[0.50,0.10] width=0.02
N cost3 z=6 type=bezier fill=1 x0=-0.50 y0=-0.20 x1=-0.35 y1=-0.30 x2=-0.20 y2=-0.20 width=0.02
N cap1 z=6 type=sdf_capsule fill=2 p0=[-0.40,0.40] p1=[-0.10,0.40] r=0.02
"""
    scene, warnings = heal_scene(raw_gax)
    by_id = {n.id: n for n in scene.nodes}
    assert by_id["cost1"].params["ax"] == 0.0 and by_id["cost1"].params["ay"] == 0.25
    assert by_id["cost1"].params["bx"] == 0.06 and by_id["cost1"].params["by"] == 0.35
    assert by_id["cost1"].params["cx"] == 0.12 and by_id["cost1"].params["cy"] == 0.45
    assert "p0" not in by_id["cost1"].params
    assert by_id["cost3"].params["ax"] == -0.50 and by_id["cost3"].params["cy"] == -0.20
    assert by_id["cap1"].params["ax"] == -0.40 and by_id["cap1"].params["bx"] == -0.10
    assert "p0" not in by_id["cap1"].params
    assert any("Unpacked 'p0'" in w for w in warnings), warnings

    engine = GraphAxisEngine(device="cpu")
    res = engine.render(scene)
    audit = analyze_render(res)
    assert audit.nodes_occluded == 0, audit.node_audits
    for nid in ("cost1", "cost2", "cost3", "cap1"):
        na = next(x for x in audit.node_audits if x.node_id == nid)
        assert na.visible_pixels > 0, na

