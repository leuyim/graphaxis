"""Second official GraphAxis landmark Reality Module: Tour Eiffel (Paris, France)."""

from __future__ import annotations

import math

import numpy as np

from ..mesh3d.renderer import MeshCamera, MeshMaterial
from ..plugins.refiner import LoraAdapter
from .arcos_queretaro import _MeshBuilder
from .module import RealityModule

EIFFEL_TOWER_GAX = """META title="Tour Eiffel Paris" width=640 height=800 style=cinematic_3d background=#1d2a44 tonemap=aces exposure=1.08 bloom=0.22 vignette=0.18
P 0:#162447 1:#6d597a 2:#f4a261 3:#7c5a44 4:#4a372b 5:#2b1e16
N sky z=0.0 type=bg_grad fill=0 fill2=2 angle=-90
N glow z=0.08 type=gaussian2d tx=0.0 ty=-0.10 sx=0.38 sy=0.38 amplitude=0.65 fill=#ffd89b
N ground z=0.15 type=sdf_box tx=0.0 ty=-0.88 w=2.2 h=0.32 fill=5 fill2=4 angle=-90
N leg_l z=0.32 type=sdf_capsule ax=-0.38 ay=-0.72 bx=-0.10 by=0.12 r=0.045 fill=3 fill2=4
N leg_r z=0.32 type=sdf_capsule ax=0.38 ay=-0.72 bx=0.10 by=0.12 r=0.045 fill=3 fill2=4
N spire z=0.34 type=sdf_capsule ax=0.0 ay=0.12 bx=0.0 by=0.72 r=0.032 fill=3 fill2=4
N deck1 z=0.40 type=sdf_box tx=0.0 ty=-0.34 w=0.58 h=0.05 fill=4 fill2=5
N deck2 z=0.42 type=sdf_box tx=0.0 ty=0.06 w=0.30 h=0.04 fill=4 fill2=5
N deck3 z=0.44 type=sdf_box tx=0.0 ty=0.58 w=0.12 h=0.04 fill=4 fill2=5
N arch z=0.38 type=sdf_arc tx=0.0 ty=-0.72 r=0.24 thickness=0.025 start_deg=0 end_deg=180 fill=3
N title z=0.90 type=text tx=0.0 ty=0.84 content="TOUR EIFFEL PARIS" size=0.11 bold=true fill=#ffffff
"""


def _add_strut(
    mb: _MeshBuilder,
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    radius: float,
) -> None:
    """Add an oriented rectangular wrought-iron beam connecting 3D points `a` and `b`."""
    va = np.asarray(a, dtype=np.float32)
    vb = np.asarray(b, dtype=np.float32)
    axis = vb - va
    length = float(np.linalg.norm(axis))
    if length < 1e-5:
        return
    d = axis / length
    ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    if abs(float(np.dot(d, ref))) > 0.90:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    u = np.cross(d, ref)
    u = u / max(float(np.linalg.norm(u)), 1e-6) * float(radius)
    v = np.cross(d, u)
    v = v / max(float(np.linalg.norm(v)), 1e-6) * float(radius)

    p0 = va - u - v
    p1 = va + u - v
    p2 = va + u + v
    p3 = va - u + v
    q0 = vb - u - v
    q1 = vb + u - v
    q2 = vb + u + v
    q3 = vb - u + v

    t = lambda x: (float(x[0]), float(x[1]), float(x[2]))
    un = u / max(float(np.linalg.norm(u)), 1e-6)
    vn = v / max(float(np.linalg.norm(v)), 1e-6)
    tn = lambda x: (float(x[0]), float(x[1]), float(x[2]))

    mb.add_quad(t(p0), t(p1), t(q1), t(q0), tn(-vn), (0.3, length * 2.0))
    mb.add_quad(t(p1), t(p2), t(q2), t(q1), tn(un), (0.3, length * 2.0))
    mb.add_quad(t(p2), t(p3), t(q3), t(q2), tn(vn), (0.3, length * 2.0))
    mb.add_quad(t(p3), t(p0), t(q0), t(q3), tn(-un), (0.3, length * 2.0))
    mb.add_quad(t(p3), t(p2), t(p1), t(p0), tn(-d), (0.2, 0.2))
    mb.add_quad(t(q0), t(q1), t(q2), t(q3), tn(d), (0.2, 0.2))


def _eiffel_half_width(y: float) -> float:
    """Authentic sweeping Eiffel Tower outer profile width `r(y)` (total height ~ 2.40)."""
    # Smooth piecewise exponential profile matching 1st deck (0.48), 2nd deck (0.98), summit (2.06)
    if y <= 0.48:
        t = y / 0.48
        return 0.48 - 0.165 * (t ** 0.78)
    if y <= 0.98:
        t = (y - 0.48) / 0.50
        return 0.315 - 0.135 * (t ** 0.72)
    t = min(1.0, (y - 0.98) / 1.08)
    return 0.180 * math.exp(-1.52 * t)


def _add_deck(
    mb: _MeshBuilder,
    y0: float,
    height: float,
    outer_r: float,
    parapet_h: float,
) -> None:
    """Add a cantilevered observation deck with stepped fascia and perimeter parapet rails."""
    # Main cantilevered cornice slab
    mb.add_box(-outer_r, outer_r, y0, y0 + height * 0.62, -outer_r, outer_r)
    # Recessed under-deck soffit band
    sr = outer_r * 0.92
    mb.add_box(-sr, sr, y0 - height * 0.42, y0, -sr, sr)
    # Upper gallery floor rim
    ur = outer_r * 1.04
    mb.add_box(-ur, ur, y0 + height * 0.62, y0 + height, -ur, ur)
    # Perimeter parapet railing bars
    pt = 0.014
    py0 = y0 + height
    py1 = py0 + parapet_h
    mb.add_box(-ur, ur, py0, py1, ur - pt, ur)
    mb.add_box(-ur, ur, py0, py1, -ur, -ur + pt)
    mb.add_box(ur - pt, ur, py0, py1, -ur, ur)
    mb.add_box(-ur, -ur + pt, py0, py1, -ur, ur)


def generate_eiffel_tower_glb(
    *,
    base_color: tuple[float, float, float, float] = (0.48, 0.35, 0.26, 1.0),
    metallic: float = 0.46,
    roughness: float = 0.44,
    arch_segments: int = 16,
) -> bytes:
    """Build a procedural glTF 2.0 `.glb` architectural model of the Tour Eiffel (Paris)."""
    mb = _MeshBuilder()
    corners = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]

    def corner_pt(sx: float, sz: float, y: float) -> tuple[float, float, float]:
        r = _eiffel_half_width(y)
        return (sx * r, y, sz * r)

    # 1. Four stepped stone masonry foundation piers centered directly under each leg
    leg_in = 0.125
    r_leg_base = _eiffel_half_width(0.08) - leg_in * 0.48
    for sx, sz in corners:
        cx, cz = sx * r_leg_base, sz * r_leg_base
        mb.add_box(cx - 0.125, cx + 0.125, 0.0, 0.055, cz - 0.125, cz + 0.125)
        mb.add_box(cx - 0.105, cx + 0.105, 0.055, 0.115, cz - 0.105, cz + 0.105)

    # 2. Tier 1: four sweeping corner legs (ground -> 1st deck) with inner chords & X-bracing
    tier1_ys = [0.08 + (0.48 - 0.08) * (i / 7.0) for i in range(8)]
    for i in range(len(tier1_ys) - 1):
        y0, y1 = tier1_ys[i], tier1_ys[i + 1]
        r_a = _eiffel_half_width(y0)
        r_b = _eiffel_half_width(y1)
        leg_rad = 0.022 - 0.004 * (i / 7.0)
        in_rad = leg_rad * 0.72
        for sx, sz in corners:
            # Outer corner chord
            a_out = (sx * r_a, y0, sz * r_a)
            b_out = (sx * r_b, y1, sz * r_b)
            _add_strut(mb, a_out, b_out, leg_rad)
            # Inner leg chord (gives thick unmistakable Eiffel pier silhouette)
            a_in = (sx * (r_a - leg_in), y0, sz * (r_a - leg_in))
            b_in = (sx * (r_b - leg_in), y1, sz * (r_b - leg_in))
            _add_strut(mb, a_in, b_in, in_rad)
            # Face-aligned cross struts and diagonals forming the iconic iron lattice leg
            a_x = (sx * (r_a - leg_in), y0, sz * r_a)
            b_x = (sx * (r_b - leg_in), y1, sz * r_b)
            a_z = (sx * r_a, y0, sz * (r_a - leg_in))
            b_z = (sx * r_b, y1, sz * (r_b - leg_in))
            _add_strut(mb, a_x, b_x, in_rad)
            _add_strut(mb, a_z, b_z, in_rad)
            # Diagonal X-bracing on outer leg panels
            _add_strut(mb, a_out, b_x, 0.0085)
            _add_strut(mb, a_x, b_out, 0.0085)
            _add_strut(mb, a_out, b_z, 0.0085)
            _add_strut(mb, a_z, b_out, 0.0085)
            # Horizontal collar tie around each leg segment
            _add_strut(mb, b_out, b_x, 0.0085)
            _add_strut(mb, b_out, b_z, 0.0085)
            _add_strut(mb, b_x, b_in, 0.0085)
            _add_strut(mb, b_z, b_in, 0.0085)

    # 3. Four iconic semicircular decorative iron arches spanning Tier 1 facades
    segs = max(10, min(28, int(arch_segments)))
    arch_r = 0.255
    arch_y0 = 0.095
    for s in range(segs):
        t0 = (s / segs) * math.pi
        t1 = ((s + 1) / segs) * math.pi
        u0 = -arch_r * math.cos(t0)
        u1 = -arch_r * math.cos(t1)
        vy0 = arch_y0 + arch_r * math.sin(t0) * 1.12
        vy1 = arch_y0 + arch_r * math.sin(t1) * 1.12
        z0 = _eiffel_half_width(vy0) - 0.015
        z1 = _eiffel_half_width(vy1) - 0.015
        # All 4 sides (+Z, -Z, +X, -X)
        _add_strut(mb, (u0, vy0, z0), (u1, vy1, z1), 0.013)
        _add_strut(mb, (u0, vy0, -z0), (u1, vy1, -z1), 0.013)
        _add_strut(mb, (z0, vy0, u0), (z1, vy1, u1), 0.013)
        _add_strut(mb, (-z0, vy0, u0), (-z1, vy1, u1), 0.013)

    # 4. First observation deck (y = 0.48)
    _add_deck(mb, 0.48, 0.056, 0.345, 0.028)

    # 5. Tier 2: four inward-curving pillars (1st deck -> 2nd deck) with X-bracing
    tier2_ys = [0.54 + (0.98 - 0.54) * (i / 6.0) for i in range(7)]
    leg2_in = 0.072
    for i in range(len(tier2_ys) - 1):
        y0, y1 = tier2_ys[i], tier2_ys[i + 1]
        r_a = _eiffel_half_width(y0)
        r_b = _eiffel_half_width(y1)
        for sx, sz in corners:
            a_o = (sx * r_a, y0, sz * r_a)
            b_o = (sx * r_b, y1, sz * r_b)
            a_x = (sx * (r_a - leg2_in), y0, sz * r_a)
            b_x = (sx * (r_b - leg2_in), y1, sz * r_b)
            a_z = (sx * r_a, y0, sz * (r_a - leg2_in))
            b_z = (sx * r_b, y1, sz * (r_b - leg2_in))
            _add_strut(mb, a_o, b_o, 0.016)
            _add_strut(mb, a_x, b_x, 0.012)
            _add_strut(mb, a_z, b_z, 0.012)
            _add_strut(mb, a_o, b_x, 0.007)
            _add_strut(mb, a_x, b_o, 0.007)
            _add_strut(mb, a_o, b_z, 0.007)
            _add_strut(mb, a_z, b_o, 0.007)
        # Side horizontal tie rings
        for side_i in range(4):
            s0x, s0z = corners[side_i]
            s1x, s1z = corners[(side_i + 1) % 4]
            if i == len(tier2_ys) - 2:
                _add_strut(mb, corner_pt(s0x, s0z, y1), corner_pt(s1x, s1z, y1), 0.010)

    # 6. Second observation deck (y = 0.98)
    _add_deck(mb, 0.98, 0.048, 0.215, 0.024)

    # 7. Tier 3: graceful tapering wrought-iron upper spire (2nd deck -> summit gallery)
    tier3_ys = [1.03 + (2.06 - 1.03) * (i / 10.0) for i in range(11)]
    for i in range(len(tier3_ys) - 1):
        y0, y1 = tier3_ys[i], tier3_ys[i + 1]
        rad_col = 0.014 - 0.005 * (i / 10.0)
        rad_brace = 0.0072 - 0.002 * (i / 10.0)
        for side_i in range(4):
            s0x, s0z = corners[side_i]
            s1x, s1z = corners[(side_i + 1) % 4]
            p0 = corner_pt(s0x, s0z, y0)
            p1 = corner_pt(s1x, s1z, y0)
            q0 = corner_pt(s0x, s0z, y1)
            q1 = corner_pt(s1x, s1z, y1)
            # Corner column
            _add_strut(mb, p0, q0, rad_col)
            # Horizontal band
            _add_strut(mb, q0, q1, rad_brace)
            # Crisp diagonal X-bracing on all 4 facades
            _add_strut(mb, p0, q1, rad_brace)
            _add_strut(mb, p1, q0, rad_brace)

    # 8. Summit observation gallery (3rd floor), lantern cupola & broadcast mast
    _add_deck(mb, 2.06, 0.042, 0.072, 0.018)
    mb.add_box(-0.044, 0.044, 2.11, 2.20, -0.044, 0.044)
    mb.add_box(-0.032, 0.032, 2.20, 2.26, -0.032, 0.032)
    mb.add_box(-0.020, 0.020, 2.26, 2.31, -0.020, 0.020)
    # Broadcast antenna spire
    _add_strut(mb, (0.0, 2.30, 0.0), (0.0, 2.54, 0.0), 0.009)

    return mb.to_glb(base_color=base_color, metallic=metallic, roughness=roughness)


def build_eiffel_tower_module() -> RealityModule:
    """Return the verified built-in RealityModule for the Tour Eiffel (Paris)."""
    return RealityModule(
        module_id="eiffel_tower",
        name="Tour Eiffel (Paris)",
        version="1.0.0",
        category="landmark_architecture",
        description=(
            "Iconic 1889 wrought-iron lattice tower of Paris, France. "
            "Includes procedural BVH PBR `.glb` curve & X-bracing trusses, golden/blue-hour camera presets, "
            "`.gax` fallback, and a declarative LoRA descriptor for FLUX/SDXL photorealistic refinement."
        ),
        tags=[
            "paris",
            "eiffel",
            "tower",
            "torre",
            "france",
            "iron",
            "landmark",
            "architecture",
        ],
        verified=True,
        mesh_builder=generate_eiffel_tower_glb,
        mesh_format="glb",
        gax_scene=EIFFEL_TOWER_GAX,
        qdrant_atom_ids=[],
        lora_adapters=[
            LoraAdapter(
                name="eiffel_tower_paris_v1",
                weight=0.78,
                trigger="eiffel tower paris wrought iron lattice landmark",
            )
        ],
        camera_presets={
            "golden_hour": MeshCamera(
                pos=[0.0, 0.56, 2.75],
                look_at=[0.0, 0.68, 0.0],
                fov_deg=36.0,
                rot_y_deg=32.0,
                auto_center=True,
            ),
            "blue_hour": MeshCamera(
                pos=[0.0, 0.52, 2.78],
                look_at=[0.0, 0.68, 0.0],
                fov_deg=36.0,
                rot_y_deg=-26.0,
                auto_center=True,
            ),
            "wide_aerial": MeshCamera(
                pos=[0.0, 1.05, 3.05],
                look_at=[0.0, 0.62, 0.0],
                fov_deg=38.0,
                rot_y_deg=22.0,
                auto_center=True,
            ),
        },
        material_presets={
            "golden_hour": MeshMaterial(
                base_color=[0.48, 0.35, 0.26],
                metallic=0.46,
                roughness=0.44,
                floor=True,
                floor_pattern="solid",
                sky="golden_hour",
                exposure=1.08,
                bloom=0.22,
                vignette=0.20,
                sss=0.05,
                surface_detail=0.42,
                reflections=False,
            ),
            "blue_hour": MeshMaterial(
                base_color=[0.50, 0.38, 0.28],
                metallic=0.48,
                roughness=0.42,
                floor=True,
                floor_pattern="solid",
                sky="blue_hour",
                exposure=1.24,
                bloom=0.28,
                vignette=0.22,
                sss=0.06,
                surface_detail=0.45,
                reflections=False,
            ),
            "wide_aerial": MeshMaterial(
                base_color=[0.48, 0.35, 0.26],
                metallic=0.46,
                roughness=0.46,
                floor=True,
                floor_pattern="solid",
                sky="golden_hour",
                exposure=1.06,
                bloom=0.18,
                vignette=0.16,
                sss=0.04,
                surface_detail=0.38,
                reflections=False,
            ),
        },
        prompt_template=(
            "Editorial DSLR photograph of the Eiffel Tower in Paris, wrought-iron latticework, "
            "warm {preset} Parisian sky, sharp iron trusses, 35mm lens, photorealistic"
        ),
    )
