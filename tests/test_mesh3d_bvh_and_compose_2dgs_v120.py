"""Tests for GraphAxis v1.2.0: Pure-Rust .obj/.glb BVH PBR raytracer + Qdrant 2DGS Scene Composer."""

from __future__ import annotations

import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

import graphaxis
from graphaxis import (
    AtomPlacement,
    MeshCamera,
    MeshMaterial,
    VisualAtomStore,
    compose_2dgs_scene,
    generate_torus_knot_glb,
    render_mesh_bytes,
)
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def test_version_is_1_2_0() -> None:
    assert graphaxis.__version__ == "1.4.0"


def test_mesh3d_glb_bvh_pbr_and_channels() -> None:
    glb = generate_torus_knot_glb(tubular_segments=64, radial_segments=16)
    res = render_mesh_bytes(
        glb,
        "glb",
        width=256,
        height=256,
        camera=MeshCamera(pos=[0.0, 1.15, 2.5], look_at=[0.0, 0.55, 0.0]),
        material=MeshMaterial(metallic=0.88, roughness=0.18, sky="studio", floor_pattern="grid"),
    )
    assert res.rgba.shape == (256, 256, 4)
    assert res.depth.shape == (256, 256)
    assert res.normals.shape == (256, 256, 3)
    assert res.masks.shape == (256, 256)
    assert res.triangle_count == 64 * 16 * 2
    assert res.bvh_nodes > 100
    assert int(np.sum(res.masks == 1)) > 1500
    assert int(np.sum(res.masks == 2)) > 1500
    assert res.render_ms < 2500.0


def test_mesh3d_obj_albedo_hdri_and_malformed_glb() -> None:
    obj = (
        "v 0 1 0\nv -1 0 1\nv 1 0 1\nv 1 0 -1\nv -1 0 -1\n"
        "vt 0.5 1\nvt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n"
        "f 1/1 2/2 3/3\nf 1/1 3/3 4/4\nf 1/1 4/4 5/5\nf 1/1 5/5 2/2\nf 2/2 5/5 4/4 3/3\n"
    ).encode("utf-8")
    tex = np.full((32, 32, 4), (40, 180, 230, 255), dtype=np.uint8)
    hdri = np.zeros((32, 64, 4), dtype=np.uint8)
    hdri[:, :, 0] = 220
    hdri[:, :, 1] = 160
    hdri[:, :, 2] = 90
    hdri[:, :, 3] = 255
    res = render_mesh_bytes(obj, "obj", width=128, height=128, texture_rgba=tex, hdri_rgba=hdri)
    assert res.triangle_count == 6
    assert int(np.sum(res.masks == 1)) > 200

    with pytest.raises(ValueError):
        render_mesh_bytes(b"corrupt_glb_data", "glb", width=64, height=64)


def test_qdrant_2dgs_register_and_compose_scene() -> None:
    src = np.full((64, 64, 4), (20, 40, 80, 255), dtype=np.uint8)
    yy, xx = np.ogrid[:64, :64]
    disc = (xx - 32) ** 2 + (yy - 32) ** 2 <= 20 ** 2
    src[disc] = (240, 120, 40, 255)

    with VisualAtomStore(path=":memory:", preload_builtins=False) as store:
        va, ga = store.register_2dgs_image(
            "catalog/orange_orb",
            src,
            name="orange orb product",
            description="studio orange sphere 2DGS asset",
            tags=["product", "orange", "orb"],
            n_gaussians=128,
            steps=40,
            max_dim=64,
        )
        assert va.kind == "gs2d" and len(ga.gaussians) == 128

        hits = store.search("orange orb product", kind="gs2d", limit=3)
        assert hits and hits[0]["atom_id"] == "catalog/orange_orb"

        backdrop = "META width=256 height=256\nN bg z=0.0 type=bg_grad fill=#0f172a fill2=#1e293b angle=90\n"
        comp = compose_2dgs_scene(
            [
                AtomPlacement(atom_id="catalog/orange_orb", dx=-0.2, scale=0.45, drop_shadow=True),
                AtomPlacement(atom_id="catalog/orange_orb", dx=0.22, scale=0.45, recolor_hex="#10b981", light_tint="#7dd3fc", light_strength=0.25),
            ],
            backdrop_gax=backdrop,
            store=store,
            width=256,
            height=256,
        )
        assert comp.atoms_composed == 2
        assert comp.rgba.shape == (256, 256, 4)
        assert comp.compose_ms < 1000.0


def test_mcp_and_fastapi_v120_endpoints() -> None:
    with GraphAxisMCPServer(device="cpu", memory_path=":memory:") as srv:
        r_m = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 21,
                "method": "tools/call",
                "params": {"name": "render_mesh3d", "arguments": {"preset": "torus_knot", "width": 128, "height": 128}},
            }
        )
        assert r_m is not None and r_m["result"]["isError"] is False
        assert json.loads(r_m["result"]["content"][0]["text"])["triangle_count"] > 1000

        r_c = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 22,
                "method": "tools/call",
                "params": {"name": "compose_2dgs", "arguments": {"placements": [], "width": 128, "height": 128}},
            }
        )
        assert r_c is not None and r_c["result"]["isError"] is False

    app = create_app(device="cpu", memory_path=":memory:", api_key="k120")
    with TestClient(app) as client:
        assert client.post("/v1/graph/render_mesh3d", data={"preset": "torus_knot"}).status_code == 401
        assert client.post("/v1/graph/compose_2dgs", json={"placements": []}).status_code == 401
        hdrs = {"Authorization": "Bearer k120"}

        rm = client.post(
            "/v1/graph/render_mesh3d",
            data={"preset": "torus_knot", "width": "128", "height": "128", "sky": "cyber"},
            headers=hdrs,
        )
        assert rm.status_code == 200
        assert rm.json()["triangle_count"] > 1000
        assert "rgb_png_b64" in rm.json()

        rc = client.post(
            "/v1/graph/compose_2dgs",
            json={"placements": [], "width": 128, "height": 128},
            headers=hdrs,
        )
        assert rc.status_code == 200
        assert "rgb_png_b64" in rc.json()
