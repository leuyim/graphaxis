"""Tests for GraphAxis v0.5.0: blend modes, procedural PBR textures + bump,
HDR ACES/bloom/DoF post-FX, diffusion_curve, .gax round-trip, and studio_cinema expert pack."""

from __future__ import annotations

import numpy as np

import graphaxis
from graphaxis import (
    KNOWN_PRIMITIVES,
    DualVerifier,
    ExpertRegistry,
    GraphAxisEngine,
    analyze_render,
    gax_syntax_reference,
    heal_scene,
    parse_gax,
)
from graphaxis.engine.svg_export import export_svg
from graphaxis.ir.parser import scene_to_gax


def test_blend_modes_cpu_and_numpy():
    for mode, check in (
        ("multiply", lambda px, bg: int(px[0]) < int(bg[0]) and int(px[1]) > 0),
        ("add", lambda px, bg: int(px[0]) > int(bg[0]) and int(px[1]) > int(bg[1])),
        ("screen", lambda px, bg: int(px[0]) >= int(bg[0]) and int(px[1]) > int(bg[1])),
        ("overlay", lambda px, bg: int(px[0]) > 0),
        ("soft_light", lambda px, bg: int(px[0]) > 0),
    ):
        gax = f"""
META width=96 height=96 background=#000000
N bg z=0 type=bg_grad fill=#6080a0 fill2=#6080a0
N ov z=1 type=sdf_circle r=0.55 fill=#80c040 blend={mode}
"""
        for dev in ("cpu", "numpy"):
            res = GraphAxisEngine(device=dev).render(gax)
            center = res.rgba[48, 48]
            corner = res.rgba[4, 4]
            assert check(center, corner), (mode, dev, center, corner)


def test_procedural_textures_and_bump_perturbation():
    textures = ("leather", "metal", "marble", "carbon", "water", "wood", "fabric")
    for tex in textures:
        gax = f"""
META width=128 height=128 background=#000000 tonemap=aces
M 0:rough=0.45,metal=0.2,elev=0.35,emissive=0,opacity=1,bevel=0.04,tex={tex},bump=0.55,tex_scale=10
L 0:x=-0.4,y=0.6,z=1.1,color=#ffffff,intensity=0.95,kind=directional
N bg z=0 type=bg_grad fill=#081018 fill2=#081018
N hero z=1 type=sdf_circle r=0.65 fill=#64748b mat=0
"""
        res = GraphAxisEngine(device="cpu").render(gax)
        patch = res.rgba[44:84, 44:84, :3].astype(np.float32)
        assert float(np.std(patch)) > 2.5, f"Texture '{tex}' produced nearly flat patch"


def test_cinema_postfx_aces_bloom_and_dof():
    base_gax = """
META width=128 height=128 background=#02060c
M 0:rough=0.2,metal=0,elev=0.2,emissive=1.8,opacity=1,bevel=0.02
N bg z=0.0 type=bg_grad fill=#02060c fill2=#02060c
N bg_bar z=0.1 type=sdf_box tx=0.0 ty=0.35 w=1.4 h=0.08 fill=#94a3b8
N flare z=0.5 type=sdf_circle ty=-0.05 r=0.25 fill=#38bdf8 mat=0 blend=add
"""
    plain = GraphAxisEngine(device="cpu").render(base_gax)
    cinema_gax = base_gax.replace(
        "background=#02060c",
        "background=#02060c tonemap=aces exposure=1.15 bloom=0.85 dof=0.65 focus_z=0.50 bloom_threshold=0.55",
    )
    cinema = GraphAxisEngine(device="cpu").render(cinema_gax)
    # Bloom must brighten dark space immediately adjacent to flare
    assert float(cinema.rgba[72, 100, 2]) > float(plain.rgba[72, 100, 2]) + 5.0
    assert not np.array_equal(cinema.rgba, plain.rgba)

    np_cinema = GraphAxisEngine(device="numpy").render(cinema_gax)
    assert np_cinema.rgba.shape == (128, 128, 4)


def test_diffusion_curve_two_sided_color_healer_and_svg():
    assert "diffusion_curve" in KNOWN_PRIMITIVES
    ref = gax_syntax_reference()
    assert "diffusion_curve(" in ref
    assert "tonemap=" in ref
    assert "blend=" in ref
    assert "tex=" in ref

    raw_gax = """
META width=128 height=128 background=#000000
N dc1 z=1 type=dcurve p0=[-0.9,0.0] p1=[0.0,0.0] p2=[0.9,0.0] fill=#ff2244 fill2=#2288ff blur=0.55
"""
    sc, warnings = heal_scene(raw_gax)
    dc = sc.nodes[0]
    assert dc.type == "diffusion_curve"
    assert dc.params["ax"] == -0.9 and dc.params["cx"] == 0.9
    assert any("Unpacked 'p0'" in w for w in warnings)

    for dev in ("cpu", "numpy"):
        res = GraphAxisEngine(device=dev).render(sc)
        above = res.rgba[44, 64, :3]  # y > 0 -> left/right side check
        below = res.rgba[84, 64, :3]  # y < 0
        # Colors on opposite sides of the curve must differ clearly
        diff = float(np.abs(above.astype(float) - below.astype(float)).sum())
        assert diff > 60.0, (dev, above, below)

    svg = export_svg(sc, 128, 128)
    assert '<path id="dc1"' in svg


def test_gax_roundtrip_preserves_v050_fields():
    src = """
META title="Cinema" width=256 height=256 style=cinematic_3d seed=9 ambient=0.3 grain=0.01 vignette=0.1 bloom=0.4 background=#040b14 tonemap=aces exposure=1.2 dof=0.3 focus_z=0.6 bloom_threshold=0.65
M 0:rough=0.4,metal=0.2,elev=0.3,emissive=0.1,opacity=0.9,bevel=0.04,tex=carbon,bump=0.5,tex_scale=12
N c1 z=0.5 type=sdf_circle r=0.4 fill=#38bdf8 mat=0 blend=screen
"""
    sc1 = parse_gax(src)
    rt = scene_to_gax(sc1)
    sc2 = parse_gax(rt)
    assert sc2.meta.tonemap == "aces"
    assert abs(sc2.meta.exposure - 1.2) < 1e-4
    assert abs(sc2.meta.dof - 0.3) < 1e-4
    assert abs(sc2.meta.focus_z - 0.6) < 1e-4
    assert sc2.materials[0].texture == "carbon"
    assert abs(sc2.materials[0].bump - 0.5) < 1e-4
    assert abs(sc2.materials[0].tex_scale - 12.0) < 1e-4
    assert sc2.nodes[0].blend == "screen"
    assert graphaxis.__version__ == "0.5.0"


def test_studio_cinema_expert_pack_renders_cleanly():
    reg = ExpertRegistry()
    exp = reg.get("studio_cinema")
    assert exp is not None
    assert sorted(exp.macros.keys()) == ["cinematic_glow", "diffusion_backdrop"]
    assert "cinematic_product" in exp.exemplars

    res = GraphAxisEngine(device="cpu").render(exp.exemplars["cinematic_product"])
    audit = analyze_render(res)
    ver = DualVerifier().verify(res)
    assert audit.nodes_occluded == 0, audit.node_audits
    assert ver.passed is True, ver.issues
