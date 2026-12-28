"""Tests for GraphAxis v0.7.0: Radiance Cascades 2D/3D GI, relight/replace_bg trace fixes, and gi_neon_studio expert pack."""

from __future__ import annotations

import numpy as np

import graphaxis
from graphaxis import (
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


def test_gi_meta_roundtrip_and_refs():
    assert "gi=0..2" in gax_syntax_reference()
    ref = edit_ops_reference()
    assert "hue_shift" in ref and "saturation" in ref and "replace_bg" in ref

    src = """
META title="GI" width=128 height=128 gi=1.25 tonemap=aces bloom=0.35 background=#04060d
N bg z=0 type=bg_grad fill=#04060d fill2=#04060d
"""
    sc1 = parse_gax(src)
    assert abs(sc1.meta.gi - 1.25) < 1e-4
    sc2 = parse_gax(scene_to_gax(sc1))
    assert abs(sc2.meta.gi - 1.25) < 1e-4
    assert graphaxis.__version__ == "1.4.2"


def test_radiance_cascades_2d_emissive_illumination():
    base = """
META width=128 height=128 tonemap=aces bloom=0.0 background=#04060d gi=0.0
M 0:rough=0.9,metal=0,elev=0,emissive=0,opacity=1,bevel=0 1:rough=0.2,metal=0,elev=0.1,emissive=2.4,opacity=1,bevel=0.02 2:rough=0.7,metal=0,elev=0.2,emissive=0,opacity=1,bevel=0.02
N bg z=0 type=bg_grad fill=#04060d fill2=#04060d mat=0
N lamp z=0.4 type=sdf_circle tx=-0.45 ty=0.0 r=0.15 fill=#00f0ff mat=1
N blocker z=0.4 type=sdf_rbox tx=0.15 ty=0.0 w=0.20 h=0.70 corner=0.02 fill=#101826 mat=2
"""
    off = GraphAxisEngine(device="cpu").render(base)
    on = GraphAxisEngine(device="cpu").render(base.replace("gi=0.0", "gi=1.4"))
    # Lit side near lamp (x≈-0.18 -> col 52, row 64) must receive strong cyan GI bounce
    lit_off = float(off.rgba[64, 52, 2])
    lit_on = float(on.rgba[64, 52, 2])
    assert lit_on > lit_off + 12.0, (lit_off, lit_on)
    # Shadowed side behind opaque blocker (col 95, row 64) must be noticeably dimmer than lit side
    shad_on = float(on.rgba[64, 95, 2])
    assert lit_on > shad_on + 12.0, (lit_on, shad_on)


def test_radiance_gi_3d_color_bleed():
    base = """
META width=160 height=160 mode=3d sky=night tonemap=aces bloom=0.0 gi=0.0 ambient=0.18 background=#04060d
CAM pos=0.0,0.8,2.6 look_at=0.0,0.45,0.0 fov=38
M 0:rough=0.7,metal=0,elev=0.1,emissive=0,opacity=1,bevel=0.02 1:rough=0.15,metal=0,elev=0.1,emissive=3.0,opacity=1,bevel=0.02
L 0:x=0.0,y=3.5,z=2.0,color=#ffffff,intensity=0.6,kind=directional
N floor z=0 type=sdf3d_plane ny=1 offset=0.0 fill=#1a2230 mat=0
N hero z=0 type=sdf3d_sphere px=0.0 py=0.45 pz=0.0 r=0.42 fill=#e2e8f0 mat=0
N lamp_l z=0 type=sdf3d_sphere px=-0.85 py=0.48 pz=0.05 r=0.22 fill=#ff5511 mat=1
"""
    off = GraphAxisEngine(device="cpu").render(base)
    on = GraphAxisEngine(device="cpu").render(base.replace("gi=0.0", "gi=1.5"))
    # Left face of center white sphere (near orange lamp) must shift strongly warmer in red channel
    left_off = off.rgba[80, 62, :3].astype(float)
    left_on = on.rgba[80, 62, :3].astype(float)
    assert left_on[0] - left_off[0] > 18.0, (left_off, left_on)


def test_relight_hue_shift_and_replace_bg_source_color():
    arr = np.full((96, 96, 4), (60, 145, 55, 255), dtype=np.uint8)
    arr[28:68, 28:68] = (245, 245, 245, 255)
    editor = HybridImageEditor(arr, n_regions=16)

    # relight neutral warns
    rl_neutral = editor.apply([EditOp(op="relight")])
    assert any("no non-neutral" in w for w in rl_neutral.warnings), rl_neutral.warnings

    # relight with hue_shift alias changes hue meaningfully
    rl = editor.apply([EditOp.from_dict({"op": "relight", "hue": 180, "sat": 1.2, "color": "#2266ff"})])
    assert int(rl.rgba[4, 4, 2]) > int(rl.rgba[4, 4, 1]), rl.rgba[4, 4]

    # replace_bg using source_color without regions replaces grass while keeping white center intact
    rb = editor.apply(
        [
            EditOp.from_dict(
                {
                    "op": "replace_bg",
                    "source_color": "#3c9137",
                    "tolerance": 0.30,
                    "bg_color": "#cc3311",
                    "feather_px": 0.0,
                }
            )
        ]
    )
    assert int(rb.rgba[4, 4, 0]) > 180 and int(rb.rgba[4, 4, 1]) < 80, rb.rgba[4, 4]
    assert np.all(rb.rgba[48, 48, :3] == arr[48, 48, :3]), rb.rgba[48, 48]


def test_gi_neon_studio_expert_pack():
    reg = ExpertRegistry()
    exp = reg.get("gi_neon_studio")
    assert exp is not None
    assert "neon_gi_2d" in exp.exemplars
    assert "gi_color_bleed_3d" in exp.exemplars
    for key in ("neon_gi_2d", "gi_color_bleed_3d"):
        res = GraphAxisEngine(device="cpu").render(exp.exemplars[key], width=256, height=256)
        audit = analyze_render(res)
        ver = DualVerifier().verify(res)
        assert audit.nodes_occluded == 0, (key, audit.node_audits)
        assert ver.passed is True, (key, ver.issues)
