"""High-level Python bindings for GraphAxis pure-Rust `.obj`/`.glb` BVH PBR raytracer."""

from __future__ import annotations

import json
import math
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

_MAX_MESH_BYTES = 16 * 1024 * 1024


def _get_native() -> Any:
    try:
        from .. import _native
    except ImportError as exc:
        raise RuntimeError(
            "GraphAxis native Rust extension (`graphaxis._native`) is required for mesh3d rendering."
        ) from exc
    return _native


def _ensure_rgba_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 texture array, got {a.shape}.")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.shape[2] == 3:
        alpha = np.full((a.shape[0], a.shape[1], 1), 255, dtype=np.uint8)
        a = np.concatenate([a, alpha], axis=2)
    return np.ascontiguousarray(a)


class MeshCamera(BaseModel):
    pos: list[float] = Field(default_factory=lambda: [0.0, 1.08, 2.55])
    look_at: list[float] = Field(default_factory=lambda: [0.0, 0.62, 0.0])
    fov_deg: float = Field(default=38.0, ge=15.0, le=95.0)
    rot_y_deg: float = 0.0
    auto_center: bool = True


class MeshMaterial(BaseModel):
    base_color: list[float] = Field(default_factory=lambda: [0.94, 0.78, 0.38])
    metallic: float = Field(default=0.82, ge=0.0, le=1.0)
    roughness: float = Field(default=0.22, ge=0.05, le=1.0)
    floor: bool = True
    floor_pattern: Literal["checker", "grid", "solid"] = "grid"
    sky: Literal["studio", "white_studio", "sunset", "cyber", "night", "golden_hour", "blue_hour"] = "studio"
    exposure: float = Field(default=1.05, ge=0.2, le=4.0)
    bloom: float = Field(default=0.16, ge=0.0, le=1.5)
    vignette: float = Field(default=0.16, ge=0.0, le=1.0)
    shadow_samples: Optional[int] = Field(default=None, ge=0, le=4)
    reflections: bool = True
    quality: Literal["ultra_fast", "balanced", "studio_max"] = "balanced"
    sss: float = Field(default=0.0, ge=0.0, le=1.0)
    surface_detail: float = Field(default=0.0, ge=0.0, le=1.0)


@dataclass
class MeshRenderResult:
    width: int
    height: int
    rgba: np.ndarray
    depth: np.ndarray
    normals: np.ndarray
    masks: np.ndarray
    triangle_count: int
    bvh_nodes: int
    render_ms: float


def render_mesh_bytes(
    data: bytes,
    fmt: str,
    *,
    width: int = 512,
    height: int = 512,
    camera: Optional[MeshCamera] = None,
    material: Optional[MeshMaterial] = None,
    texture_rgba: Optional[np.ndarray] = None,
    hdri_rgba: Optional[np.ndarray] = None,
) -> MeshRenderResult:
    if not data or len(data) > _MAX_MESH_BYTES:
        raise ValueError(f"Mesh payload must be within [1, {_MAX_MESH_BYTES}] bytes.")
    w = int(width)
    h = int(height)
    if not (16 <= w <= 2048 and 16 <= h <= 2048):
        raise ValueError(f"Mesh render dimensions {w}x{h} must be within [16, 2048].")

    cam_json = (camera or MeshCamera()).model_dump_json()
    mat_json = (material or MeshMaterial()).model_dump_json()

    tex_bytes = None
    tex_w = tex_h = 0
    if texture_rgba is not None:
        t_arr = _ensure_rgba_u8(texture_rgba)
        tex_h, tex_w = t_arr.shape[:2]
        tex_bytes = t_arr.tobytes()

    hdri_bytes = None
    hdri_w = hdri_h = 0
    if hdri_rgba is not None:
        h_arr = _ensure_rgba_u8(hdri_rgba)
        hdri_h, hdri_w = h_arr.shape[:2]
        hdri_bytes = h_arr.tobytes()

    native = _get_native()
    out = native.render_mesh3d_native(
        bytes(data),
        fmt.strip().lower(),
        w,
        h,
        cam_json,
        mat_json,
        tex_bytes,
        tex_w,
        tex_h,
        hdri_bytes,
        hdri_w,
        hdri_h,
    )
    return MeshRenderResult(
        width=w,
        height=h,
        rgba=np.frombuffer(out["rgba"], dtype=np.uint8).reshape((h, w, 4)).copy(),
        depth=np.frombuffer(out["depth"], dtype=np.float32).reshape((h, w)).copy(),
        normals=np.frombuffer(out["normals"], dtype=np.uint8).reshape((h, w, 3)).copy(),
        masks=np.frombuffer(out["masks"], dtype=np.uint32).reshape((h, w)).copy(),
        triangle_count=int(out["triangle_count"]),
        bvh_nodes=int(out["bvh_nodes"]),
        render_ms=round(float(out["render_ms"]), 2),
    )


def render_mesh_file(
    path: str | Path,
    *,
    width: int = 512,
    height: int = 512,
    camera: Optional[MeshCamera] = None,
    material: Optional[MeshMaterial] = None,
    texture_path: Optional[str | Path] = None,
    hdri_path: Optional[str | Path] = None,
) -> MeshRenderResult:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Mesh file not found: {p.name}")
    if p.stat().st_size > _MAX_MESH_BYTES:
        raise ValueError(f"Mesh file exceeds {_MAX_MESH_BYTES} bytes limit.")
    ext = p.suffix.lower().lstrip(".")
    if ext not in ("obj", "glb", "gltf"):
        raise ValueError(f"Unsupported mesh extension '.{ext}'. Expected .obj or .glb.")

    tex_arr = None
    if texture_path is not None:
        with Image.open(texture_path) as im:
            tex_arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    hdri_arr = None
    if hdri_path is not None:
        with Image.open(hdri_path) as im:
            hdri_arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()

    return render_mesh_bytes(
        p.read_bytes(),
        ext,
        width=width,
        height=height,
        camera=camera,
        material=material,
        texture_rgba=tex_arr,
        hdri_rgba=hdri_arr,
    )


def generate_torus_knot_glb(
    *,
    p: int = 2,
    q: int = 3,
    tubular_segments: int = 96,
    radial_segments: int = 20,
    tube_radius: float = 0.24,
    base_color: tuple[float, float, float, float] = (0.94, 0.78, 0.38, 1.0),
    metallic: float = 0.88,
    roughness: float = 0.19,
) -> bytes:
    """Generate a smooth procedural glTF 2.0 `.glb` torus-knot binary mesh (zero external assets)."""
    tu = max(16, min(192, int(tubular_segments)))
    ra = max(8, min(48, int(radial_segments)))

    def knot_pt(u: float) -> np.ndarray:
        cu = math.cos(u)
        su = math.sin(u)
        qu_p = (q / float(p)) * u
        cs = math.cos(qu_p)
        r = 0.55 * (2.0 + cs)
        return np.array([r * cu, 0.55 * math.sin(qu_p), r * su], dtype=np.float32)

    positions: list[list[float]] = []
    normals: list[list[float]] = []
    uvs: list[list[float]] = []
    indices: list[int] = []

    eps = 1e-3
    for i in range(tu + 1):
        u = (i / float(tu)) * p * math.tau
        c0 = knot_pt(u)
        c1 = knot_pt(u + eps)
        tangent = c1 - c0
        t_norm = float(np.linalg.norm(tangent))
        tangent = tangent / (t_norm if t_norm > 1e-6 else 1.0)
        up_ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        if abs(float(np.dot(tangent, up_ref))) > 0.92:
            up_ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        binorm = np.cross(tangent, up_ref)
        binorm = binorm / max(float(np.linalg.norm(binorm)), 1e-6)
        norm_v = np.cross(binorm, tangent)
        norm_v = norm_v / max(float(np.linalg.norm(norm_v)), 1e-6)

        for j in range(ra + 1):
            v = (j / float(ra)) * math.tau
            cv, sv = math.cos(v), math.sin(v)
            n = norm_v * cv + binorm * sv
            n = n / max(float(np.linalg.norm(n)), 1e-6)
            pt = c0 + n * float(tube_radius)
            positions.append([float(pt[0]), float(pt[1]), float(pt[2])])
            normals.append([float(n[0]), float(n[1]), float(n[2])])
            uvs.append([i / float(tu), j / float(ra)])

    stride = ra + 1
    for i in range(tu):
        for j in range(ra):
            a = i * stride + j
            b = (i + 1) * stride + j
            c = (i + 1) * stride + (j + 1)
            d = i * stride + (j + 1)
            indices.extend([a, b, d, b, c, d])

    pos_arr = np.asarray(positions, dtype=np.float32)
    nrm_arr = np.asarray(normals, dtype=np.float32)
    uv_arr = np.asarray(uvs, dtype=np.float32)
    idx_arr = np.asarray(indices, dtype=np.uint32)

    pos_bytes = pos_arr.tobytes()
    nrm_bytes = nrm_arr.tobytes()
    uv_bytes = uv_arr.tobytes()
    idx_bytes = idx_arr.tobytes()

    bin_buf = pos_bytes + nrm_bytes + uv_bytes + idx_bytes
    while len(bin_buf) % 4 != 0:
        bin_buf += b"\x00"

    p_len = len(pos_bytes)
    n_len = len(nrm_bytes)
    u_len = len(uv_bytes)
    i_len = len(idx_bytes)

    gltf = {
        "asset": {"version": "2.0", "generator": "GraphAxis mesh3d"},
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
            {"buffer": 0, "byteOffset": 0, "byteLength": p_len},
            {"buffer": 0, "byteOffset": p_len, "byteLength": n_len},
            {"buffer": 0, "byteOffset": p_len + n_len, "byteLength": u_len},
            {"buffer": 0, "byteOffset": p_len + n_len + u_len, "byteLength": i_len},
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

    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(json_bytes) % 4 != 0:
        json_bytes += b" "

    total_len = 12 + 8 + len(json_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x4654_6C67, 2, total_len)
    j_hdr = struct.pack("<II", len(json_bytes), 0x4E4F_534A)
    b_hdr = struct.pack("<II", len(bin_buf), 0x004E_4942)
    return header + j_hdr + json_bytes + b_hdr + bin_buf
