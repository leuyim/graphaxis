"""First official GraphAxis landmark Reality Module: Los Arcos de Querétaro (Mexico)."""

from __future__ import annotations

import json
import math
import struct
from typing import Any

import numpy as np

from ..mesh3d.renderer import MeshCamera, MeshMaterial
from ..plugins.refiner import LoraAdapter
from .module import RealityModule

ARCOS_QUERETARO_GAX = """META title="Los Arcos de Queretaro" width=800 height=520 style=cinematic_3d background=#1d2a44 tonemap=aces exposure=1.08 bloom=0.22 vignette=0.18
P 0:#1b2c4f 1:#6d597a 2:#f4a261 3:#e76f51 4:#c97b63 5:#9d5c4c 6:#3a2621 7:#24303c
N sky z=0.0 type=bg_grad fill=0 fill2=2 angle=-90
N sun z=0.08 type=gaussian2d tx=0.58 ty=0.36 sx=0.32 sy=0.32 amplitude=0.72 fill=#ffd89b
N ground z=0.15 type=sdf_box tx=0.0 ty=-0.72 w=2.2 h=0.68 fill=7 fill2=6 angle=-90
N bridge_wall z=0.30 type=sdf_box tx=0.0 ty=0.02 w=1.96 h=0.62 fill=4 fill2=5 angle=-90
N arch_1 z=0.34 type=sdf_circle tx=-0.68 ty=-0.28 r=0.18 fill=2 fill2=1 angle=-90
N arch_2 z=0.34 type=sdf_circle tx=-0.23 ty=-0.28 r=0.18 fill=2 fill2=1 angle=-90
N arch_3 z=0.34 type=sdf_circle tx=0.22 ty=-0.28 r=0.18 fill=2 fill2=1 angle=-90
N arch_4 z=0.34 type=sdf_circle tx=0.67 ty=-0.28 r=0.18 fill=2 fill2=1 angle=-90
N cornice z=0.42 type=sdf_box tx=0.0 ty=0.34 w=2.04 h=0.07 fill=#e09f87 fill2=5 angle=-90
N parapet z=0.46 type=sdf_box tx=0.0 ty=0.41 w=1.98 h=0.06 fill=4 fill2=5 angle=-90
N title z=0.90 type=text tx=0.0 ty=0.80 content="LOS ARCOS DE QUERETARO" size=0.11 bold=true fill=#ffffff
"""


class _MeshBuilder:
    """Minimal pure-NumPy indexed triangle builder with exact outward face normals."""

    def __init__(self) -> None:
        self.pos: list[list[float]] = []
        self.nrm: list[list[float]] = []
        self.uv: list[list[float]] = []
        self.idx: list[int] = []

    def add_quad(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        p3: tuple[float, float, float],
        normal: tuple[float, float, float],
        uv_scale: tuple[float, float] = (1.0, 1.0),
    ) -> None:
        a = np.asarray(p0, dtype=np.float32)
        b = np.asarray(p1, dtype=np.float32)
        c = np.asarray(p2, dtype=np.float32)
        n_want = np.asarray(normal, dtype=np.float32)
        nl = float(np.linalg.norm(n_want))
        n_want = n_want / (nl if nl > 1e-6 else 1.0)
        geo_n = np.cross(b - a, c - a)
        # Ensure CCW winding matches requested outward normal
        if float(np.dot(geo_n, n_want)) < 0.0:
            p1, p3 = p3, p1
        base = len(self.pos)
        self.pos.extend([list(p0), list(p1), list(p2), list(p3)])
        n_list = [float(n_want[0]), float(n_want[1]), float(n_want[2])]
        self.nrm.extend([n_list, n_list, n_list, n_list])
        su, sv = uv_scale
        self.uv.extend([[0.0, 0.0], [su, 0.0], [su, sv], [0.0, sv]])
        self.idx.extend([base, base + 1, base + 2, base, base + 2, base + 3])

    def add_tri(
        self,
        p0: tuple[float, float, float],
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
        normal: tuple[float, float, float],
    ) -> None:
        a = np.asarray(p0, dtype=np.float32)
        b = np.asarray(p1, dtype=np.float32)
        c = np.asarray(p2, dtype=np.float32)
        n_want = np.asarray(normal, dtype=np.float32)
        nl = float(np.linalg.norm(n_want))
        n_want = n_want / (nl if nl > 1e-6 else 1.0)
        if float(np.dot(np.cross(b - a, c - a), n_want)) < 0.0:
            p1, p2 = p2, p1
        base = len(self.pos)
        self.pos.extend([list(p0), list(p1), list(p2)])
        n_list = [float(n_want[0]), float(n_want[1]), float(n_want[2])]
        self.nrm.extend([n_list, n_list, n_list])
        self.uv.extend([[p0[0], p0[1]], [p1[0], p1[1]], [p2[0], p2[1]]])
        self.idx.extend([base, base + 1, base + 2])

    def add_box(self, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float) -> None:
        sx = max(0.1, x1 - x0)
        sy = max(0.1, y1 - y0)
        sz = max(0.1, z1 - z0)
        # +Z front, -Z back
        self.add_quad((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1), (0.0, 0.0, 1.0), (sx, sy))
        self.add_quad((x1, y0, z0), (x0, y0, z0), (x0, y1, z0), (x1, y1, z0), (0.0, 0.0, -1.0), (sx, sy))
        # +X right, -X left
        self.add_quad((x1, y0, z1), (x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (1.0, 0.0, 0.0), (sz, sy))
        self.add_quad((x0, y0, z0), (x0, y0, z1), (x0, y1, z1), (x0, y1, z0), (-1.0, 0.0, 0.0), (sz, sy))
        # +Y top, -Y bottom
        self.add_quad((x0, y1, z1), (x1, y1, z1), (x1, y1, z0), (x0, y1, z0), (0.0, 1.0, 0.0), (sx, sz))
        self.add_quad((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1), (0.0, -1.0, 0.0), (sx, sz))

    def to_glb(
        self,
        *,
        base_color: tuple[float, float, float, float],
        metallic: float,
        roughness: float,
    ) -> bytes:
        pos_arr = np.asarray(self.pos, dtype=np.float32)
        nrm_arr = np.asarray(self.nrm, dtype=np.float32)
        uv_arr = np.asarray(self.uv, dtype=np.float32)
        idx_arr = np.asarray(self.idx, dtype=np.uint32)

        p_b = pos_arr.tobytes()
        n_b = nrm_arr.tobytes()
        u_b = uv_arr.tobytes()
        i_b = idx_arr.tobytes()
        bin_buf = p_b + n_b + u_b + i_b
        while len(bin_buf) % 4 != 0:
            bin_buf += b"\x00"

        gltf: dict[str, Any] = {
            "asset": {"version": "2.0", "generator": "GraphAxis Reality arcos_queretaro"},
            "scene": 0,
            "scenes": [{"nodes": [0]}],
            "nodes": [{"mesh": 0}],
            "materials": [
                {
                    "pbrMetallicRoughness": {
                        "baseColorFactor": [float(c) for c in base_color],
                        "metallicFactor": float(metallic),
                        "roughnessFactor": float(roughness),
                    }
                }
            ],
            "meshes": [
                {
                    "primitives": [
                        {
                            "attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
                            "indices": 3,
                            "material": 0,
                        }
                    ]
                }
            ],
            "buffers": [{"byteLength": len(bin_buf)}],
            "bufferViews": [
                {"buffer": 0, "byteOffset": 0, "byteLength": len(p_b)},
                {"buffer": 0, "byteOffset": len(p_b), "byteLength": len(n_b)},
                {"buffer": 0, "byteOffset": len(p_b) + len(n_b), "byteLength": len(u_b)},
                {"buffer": 0, "byteOffset": len(p_b) + len(n_b) + len(u_b), "byteLength": len(i_b)},
            ],
            "accessors": [
                {
                    "bufferView": 0,
                    "componentType": 5126,
                    "count": int(pos_arr.shape[0]),
                    "type": "VEC3",
                    "min": [float(x) for x in pos_arr.min(axis=0)],
                    "max": [float(x) for x in pos_arr.max(axis=0)],
                },
                {"bufferView": 1, "componentType": 5126, "count": int(nrm_arr.shape[0]), "type": "VEC3"},
                {"bufferView": 2, "componentType": 5126, "count": int(uv_arr.shape[0]), "type": "VEC2"},
                {"bufferView": 3, "componentType": 5125, "count": int(idx_arr.shape[0]), "type": "SCALAR"},
            ],
        }
        j_b = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
        while len(j_b) % 4 != 0:
            j_b += b" "
        total_len = 12 + 8 + len(j_b) + 8 + len(bin_buf)
        header = struct.pack("<III", 0x4654_6C67, 2, total_len)
        j_hdr = struct.pack("<II", len(j_b), 0x4E4F_534A)
        b_hdr = struct.pack("<II", len(bin_buf), 0x004E_4942)
        return header + j_hdr + j_b + b_hdr + bin_buf


def generate_arcos_queretaro_glb(
    *,
    n_arches: int = 7,
    arch_span: float = 0.56,
    pier_width: float = 0.17,
    pier_height: float = 0.72,
    arch_radius: float = 0.28,
    depth: float = 0.26,
    arch_segments: int = 18,
    base_color: tuple[float, float, float, float] = (0.74, 0.33, 0.24, 1.0),
    roughness: float = 0.80,
    metallic: float = 0.03,
) -> bytes:
    """Build a crisp procedural glTF 2.0 `.glb` model of Los Arcos de Querétaro (Mexico)."""
    n_a = max(3, min(13, int(n_arches)))
    segs = max(10, min(32, int(arch_segments)))
    span = float(arch_span)
    pw = float(pier_width)
    ph = float(pier_height)
    r = min(float(arch_radius), span * 0.5)
    hz = float(depth) * 0.5
    spring_y = ph
    deck_y = spring_y + r + 0.22
    pitch = span + pw
    total_len = n_a * span + (n_a + 1) * pw
    x_start = -total_len * 0.5

    mb = _MeshBuilder()

    # Piers: stepped plinth bases + masonry shaft + protruding impost capital + upper spandrel column
    for i in range(n_a + 1):
        px0 = x_start + i * pitch
        px1 = px0 + pw
        # Lower stepped plinth (basamento)
        mb.add_box(px0 - 0.045, px1 + 0.045, 0.0, 0.11, -hz - 0.045, hz + 0.045)
        mb.add_box(px0 - 0.024, px1 + 0.024, 0.11, 0.19, -hz - 0.024, hz + 0.024)
        # Main stone pier shaft
        mb.add_box(px0, px1, 0.19, spring_y - 0.05, -hz, hz)
        # Impost capital molding (imposta) at arch springline
        mb.add_box(px0 - 0.030, px1 + 0.030, spring_y - 0.05, spring_y + 0.015, -hz - 0.030, hz + 0.030)
        # Solid masonry pier continuation between arches up to cornice
        mb.add_box(px0, px1, spring_y + 0.015, deck_y, -hz, hz)
        # Decorative pilaster buttress strip on front/back faces
        mid_x = 0.5 * (px0 + px1)
        mb.add_box(mid_x - pw * 0.26, mid_x + pw * 0.26, 0.19, deck_y - 0.02, hz, hz + 0.016)
        mb.add_box(mid_x - pw * 0.26, mid_x + pw * 0.26, 0.19, deck_y - 0.02, -hz - 0.016, -hz)

    # Arches: barrel vault intrados + spandrel masonry + protruding voussoir ring (dovelas)
    v_thick = 0.052
    v_protrude = 0.018
    for i in range(n_a):
        cx = x_start + pw + i * pitch + span * 0.5
        ax0 = cx - span * 0.5
        ax1 = cx + span * 0.5
        for s in range(segs):
            a0 = (s / segs) * math.pi
            a1 = ((s + 1) / segs) * math.pi
            c0, s0 = math.cos(a0), math.sin(a0)
            c1, s1 = math.cos(a1), math.sin(a1)
            x_a = cx - r * c0
            y_a = spring_y + r * s0
            x_b = cx - r * c1
            y_b = spring_y + r * s1

            # Barrel vault intrados (inward/downward normal toward arch opening)
            n_mid_x = (c0 + c1) * 0.5
            n_mid_y = -(s0 + s1) * 0.5
            mb.add_quad(
                (x_a, y_a, -hz),
                (x_b, y_b, -hz),
                (x_b, y_b, hz),
                (x_a, y_a, hz),
                (n_mid_x, n_mid_y, 0.0),
                (0.35, 0.5),
            )

            # Front & back spandrel triangles filling cleanly up to `deck_y`
            # Divide into quads connecting arc points to deck crown directly above
            mb.add_quad((x_a, y_a, hz), (x_b, y_b, hz), (x_b, deck_y, hz), (x_a, deck_y, hz), (0.0, 0.0, 1.0))
            mb.add_quad((x_b, y_b, -hz), (x_a, y_a, -hz), (x_a, deck_y, -hz), (x_b, deck_y, -hz), (0.0, 0.0, -1.0))

            # Protruding voussoir trim band (dovelas) on both facades
            rv = r + v_thick
            vx_a = cx - rv * c0
            vy_a = spring_y + rv * s0
            vx_b = cx - rv * c1
            vy_b = spring_y + rv * s1
            vz_f = hz + v_protrude
            vz_b = -hz - v_protrude
            # Front & back faces of voussoir
            mb.add_quad((x_a, y_a, vz_f), (x_b, y_b, vz_f), (vx_b, vy_b, vz_f), (vx_a, vy_a, vz_f), (0.0, 0.0, 1.0))
            mb.add_quad((x_b, y_b, vz_b), (x_a, y_a, vz_b), (vx_a, vy_a, vz_b), (vx_b, vy_b, vz_b), (0.0, 0.0, -1.0))
            # Outer rim of voussoir
            mb.add_quad(
                (vx_a, vy_a, hz),
                (vx_b, vy_b, hz),
                (vx_b, vy_b, vz_f),
                (vx_a, vy_a, vz_f),
                (-n_mid_x, -n_mid_y, 0.0),
            )
            mb.add_quad(
                (vx_b, vy_b, -hz),
                (vx_a, vy_a, -hz),
                (vx_a, vy_a, vz_b),
                (vx_b, vy_b, vz_b),
                (-n_mid_x, -n_mid_y, 0.0),
            )
        # Keep tight outer vertical gap filled above arch ends (no tiny corner holes)
        if span * 0.5 > r + 1e-4:
            mb.add_box(ax0, cx - r, spring_y, deck_y, -hz, hz)
            mb.add_box(cx + r, ax1, spring_y, deck_y, -hz, hz)

    # Continuous crowning cornice (cornisa), parapet walls & aqueduct water channel (canal)
    corn_end = x_start + total_len
    mb.add_box(x_start - 0.045, corn_end + 0.045, deck_y, deck_y + 0.065, -hz - 0.045, hz + 0.045)
    # Channel floor
    mb.add_box(x_start - 0.015, corn_end + 0.015, deck_y + 0.065, deck_y + 0.105, -hz, hz)
    # Front and rear stone parapet walls flanking the historic water channel
    mb.add_box(x_start - 0.015, corn_end + 0.015, deck_y + 0.105, deck_y + 0.185, hz - 0.048, hz + 0.012)
    mb.add_box(x_start - 0.015, corn_end + 0.015, deck_y + 0.105, deck_y + 0.185, -hz - 0.012, -hz + 0.048)

    return mb.to_glb(base_color=base_color, metallic=metallic, roughness=roughness)


def build_arcos_queretaro_module() -> RealityModule:
    """Return the verified built-in RealityModule for Los Arcos de Querétaro."""
    return RealityModule(
        module_id="arcos_queretaro",
        name="Los Arcos de Querétaro (Acueducto)",
        version="1.0.0",
        category="landmark_architecture",
        description=(
            "Historic 18th-century pink cantera stone aqueduct of Santiago de Querétaro, Mexico. "
            "Includes procedural BVH PBR `.glb` arches, golden/blue-hour camera presets, `.gax` fallback, "
            "and a plug-in LoRA descriptor for FLUX/SDXL photorealistic refinement."
        ),
        tags=[
            "queretaro",
            "arcos",
            "acueducto",
            "aqueduct",
            "mexico",
            "cantera",
            "landmark",
            "architecture",
        ],
        verified=True,
        mesh_builder=generate_arcos_queretaro_glb,
        mesh_format="glb",
        gax_scene=ARCOS_QUERETARO_GAX,
        qdrant_atom_ids=[],
        lora_adapters=[
            LoraAdapter(
                name="arcos_queretaro_cantera_v1",
                weight=0.78,
                trigger="arcos de queretaro pink cantera stone aqueduct mexico",
            )
        ],
        camera_presets={
            "golden_hour": MeshCamera(
                pos=[0.88, 0.28, 1.12],
                look_at=[-0.04, 0.24, 0.0],
                fov_deg=38.0,
                rot_y_deg=-22.0,
                auto_center=True,
            ),
            "blue_hour": MeshCamera(
                pos=[-0.92, 0.26, 1.16],
                look_at=[0.04, 0.25, 0.0],
                fov_deg=39.0,
                rot_y_deg=20.0,
                auto_center=True,
            ),
            "wide_aerial": MeshCamera(
                pos=[0.42, 0.82, 1.95],
                look_at=[0.0, 0.20, 0.0],
                fov_deg=42.0,
                rot_y_deg=-12.0,
                auto_center=True,
            ),
        },
        material_presets={
            "golden_hour": MeshMaterial(
                base_color=[0.74, 0.33, 0.24],
                metallic=0.03,
                roughness=0.80,
                floor=True,
                floor_pattern="solid",
                sky="golden_hour",
                exposure=1.04,
                bloom=0.18,
                vignette=0.22,
                sss=0.14,
                surface_detail=0.88,
                reflections=False,
            ),
            "blue_hour": MeshMaterial(
                base_color=[0.72, 0.32, 0.26],
                metallic=0.04,
                roughness=0.78,
                floor=True,
                floor_pattern="solid",
                sky="blue_hour",
                exposure=1.22,
                bloom=0.24,
                vignette=0.22,
                sss=0.18,
                surface_detail=0.85,
                reflections=False,
            ),
            "wide_aerial": MeshMaterial(
                base_color=[0.74, 0.33, 0.24],
                metallic=0.03,
                roughness=0.82,
                floor=True,
                floor_pattern="solid",
                sky="golden_hour",
                exposure=1.04,
                bloom=0.14,
                vignette=0.16,
                sss=0.12,
                surface_detail=0.80,
                reflections=False,
            ),
        },
        prompt_template=(
            "Editorial DSLR architectural photograph of Los Arcos de Querétaro aqueduct in Mexico, "
            "pink cantera stone arches, warm {preset} sunlight, sharp stonework, 35mm lens, photorealistic"
        ),
    )
