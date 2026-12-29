"""Tests for GraphAxis v0.6.0: EditOp trace fixes + MODE 3D Raymarching SDF PBR engine + studio_3d expert pack."""

from __future__ import annotations

import numpy as np

import graphaxis
from graphaxis import (
    KNOWN_PRIMITIVES,
    DualVerifier,
    EditOp,
    ExpertRegistry,
    GraphAxisEngine,
    HybridImageEditor,
    analyze_render,
    edit_ops_reference,
    gax_syntax_reference,
    parse_gax,
)
from graphaxis.ir.parser import scene_to_gax


def test_edit_op_aliases_r0_ids_and_selective_source_color():
    ref = edit_ops_reference()
    assert "color" in ref and "source_color" in ref and "tolerance" in ref

    op1 = EditOp.from_dict({"op": "tint", "regions": ["R0", "r2"], "to": "#e46c54"})
    assert op1.op == "recolor"
    assert op1.regions == [0, 2]
    assert op1.color == "#e46c54"

    op2 = EditOp.from_dict({"op": "recolor", "region": "R1", "target_color": "#2e86c1", "from": "#448833", "tolerance": 0.25})
    assert op2.regions == [1]
    assert op2.color == "#2e86c1"
    assert op2.source_color == "#448833"
    assert op2.tolerance == 0.25

    # Synthetic scene: green grass background + pure white ball center
    arr = np.full((96, 96, 4), (70, 140, 60, 255), dtype=np.uint8)
    arr[28:68, 28:68] = (248, 248, 248, 255)
    editor = HybridImageEditor(arr, n_regions=16)
    res = editor.apply(
        [
            EditOp.from_dict(
                {
                    "op": "recolor",
                    "to": "#cc4422",
                    "source_color": "#468c3c",
                    "tolerance": 0.30,
                    "feather_px": 0.0,
                }
            )
        ]
    )
    # Green grass corners must shift strongly toward red/terracotta
    assert int(res.rgba[4, 4, 0]) > int(res.rgba[4, 4, 1]) + 40, res.rgba[4, 4]
    # Pure white center must stay 100% preserved (no red bleed!)
    assert np.all(res.rgba[48, 48, :3] == arr[48, 48, :3]), (res.rgba[48, 48], arr[48, 48])
    assert res.untouched_preserved_ratio == 1.0


def test_edit_op_missing_color_emits_explicit_warning():
    arr = np.full((48, 48, 4), (80, 140, 80, 255), dtype=np.uint8)
    res = HybridImageEditor(arr, n_regions=4).apply([EditOp(op="recolor", regions=[0])])
    assert any("missing 'color'" in w for w in res.warnings), res.warnings


def test_mode_3d_all_primitives_and_roundtrip():
    for p in (
        "sdf3d_sphere",
        "sdf3d_box",
        "sdf3d_rbox",
        "sdf3d_torus",
        "sdf3d_cylinder",
        "sdf3d_capsule",
        "sdf3d_cone",
        "sdf3d_plane",
    ):
        assert p in KNOWN_PRIMITIVES

    ref = gax_syntax_reference()
    assert "mode=2d|3d" in ref
    assert "sdf3d_sphere" in ref
    assert "pattern=none|soccer" in ref

    scene_gax = """
META title="All 3D Primitives" width=192 height=192 mode=3d sky=studio tonemap=aces
CAM pos=0.0,1.4,4.2 look_at=0.0,0.4,0.0 fov=42
M 0:rough=0.25,metal=0.8,elev=0.2,emissive=0,opacity=1,bevel=0.02,tex=metal,bump=0.2 1:rough=0.1,metal=0.05,elev=0.2,emissive=0,opacity=1,bevel=0.02,ior=1.45,transmission=0.85
L 0:x=-2,y=3,z=2,color=#ffffff,intensity=1.5,kind=directional
N fl z=0 type=sdf3d_plane ny=1 offset=0.0 fill=#1e293b
N s1 z=0 type=sdf3d_sphere px=-1.2 py=0.4 pz=0.0 r=0.32 fill=#38bdf8 mat=0
N b1 z=0 type=sdf3d_box px=-0.5 py=0.35 pz=-0.2 sx=0.45 sy=0.45 sz=0.45 fill=#f59e0b
N r1 z=0 type=sdf3d_rbox px=0.2 py=0.35 pz=-0.2 sx=0.45 sy=0.45 sz=0.45 corner=0.08 fill=#22c55e
N t1 z=0 type=sdf3d_torus px=1.0 py=0.4 pz=0.0 rot_x=75 r=0.28 tube=0.09 fill=#e2e8f0 mat=1
N c1 z=0 type=sdf3d_cylinder px=-0.9 py=0.35 pz=0.8 r=0.18 h=0.55 fill=#a855f7
N k1 z=0 type=sdf3d_capsule px=0.0 py=0.35 pz=0.8 ax=0 ay=-0.15 az=0 bx=0 by=0.25 bz=0 r=0.12 fill=#f43f5e
N n1 z=0 type=sdf3d_cone px=0.85 py=0.45 pz=0.8 r=0.22 h=0.55 fill=#eab308
"""
    sc1 = parse_gax(scene_gax)
    assert sc1.meta.mode == "3d"
    assert sc1.camera is not None
    rt = scene_to_gax(sc1)
    sc2 = parse_gax(rt)
    assert sc2.meta.mode == "3d"
    assert sc2.camera is not None and abs(sc2.camera.fov_deg - 42.0) < 1e-4
    assert abs(sc2.materials[1].transmission - 0.85) < 1e-4

    res = GraphAxisEngine(device="cpu").render(sc2)
    assert res.audit.render_device == "rust-raymarch3d"
    assert res.audit.nodes_visible == 8, res.audit.node_audits
    assert graphaxis.__version__ == "1.6.0"


def test_studio_3d_expert_pack_soccer_and_sculpture():
    reg = ExpertRegistry()
    exp = reg.get("studio_3d")
    assert exp is not None
    assert "soccer_ball_3d" in exp.exemplars
    assert "chrome_glass_sculpture" in exp.exemplars

    for key in ("soccer_ball_3d", "chrome_glass_sculpture"):
        res = GraphAxisEngine(device="cpu").render(exp.exemplars[key], width=256, height=256)
        audit = analyze_render(res)
        ver = DualVerifier().verify(res)
        assert audit.render_device == "rust-raymarch3d"
        assert audit.nodes_occluded == 0, (key, audit.node_audits)
        assert ver.passed is True, (key, ver.issues)
