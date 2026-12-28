"""Regression suite for the 15-cycle end-to-end hardening pass (GraphAxis v1.0.1)."""

from __future__ import annotations

import io
import math

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import graphaxis
from graphaxis import (
    GaussianAtom,
    GraphAxisEngine,
    VisualAtomStore,
    apply_patch,
    composite_2dgs_atom,
    heal_scene,
    parse_gax,
    render_2dgs,
)
from graphaxis.engine.numpy_backend import parse_color_rgba
from graphaxis.engine.svg_import import svg_to_graph
from graphaxis.ir.parser import scene_to_gax
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def test_ir_parser_dos_index_bounds_and_roundtrip() -> None:
    assert graphaxis.__version__ == "1.4.1"
    # Huge palette/material/light index must raise ValueError instead of OOM allocating millions of slots
    with pytest.raises(ValueError, match="out of bounds"):
        parse_gax("P 9999999:#ff0000\n")
    with pytest.raises(ValueError, match="out of bounds"):
        parse_gax("M 9999:rough=0.5\n")
    with pytest.raises(ValueError, match="out of bounds"):
        parse_gax("L 9999:x=1,y=1,z=1\n")

    # CAM validation & uppercase META mode normalization
    with pytest.raises(ValueError, match="3"):
        parse_gax("CAM pos=1,2\n")
    sc = parse_gax("META mode=3D sky=CYBER tonemap=ACES gi=1.2\nL 0:x=1,y=1,z=1,color=#fff\n")
    assert sc.meta.mode == "3d"
    assert sc.meta.sky == "cyber"
    assert sc.meta.tonemap == "aces"
    assert sc.lights[0].color == "#ffffff"
    # Full round-trip
    rt = parse_gax(scene_to_gax(sc))
    assert rt.meta.mode == "3d" and rt.meta.gi == pytest.approx(1.2, abs=1e-4)


def test_healer_and_patch_hardening() -> None:
    sc, warns = heal_scene(
        {
            "meta": {"gi": 99.0, "exposure": 999.0, "tonemap": "bogus"},
            "materials": [{"roughness": -1.0, "metallic": 5.0, "opacity": 2.0, "transmission": -0.5}],
            "nodes": [{"id": "c1", "type": "sdf_circle", "x": "bad", "params": {"r": -0.2}}],
        }
    )
    assert sc.meta.gi == 3.0
    assert sc.meta.exposure == 16.0
    assert sc.meta.tonemap == "none"
    assert sc.materials[0].roughness >= 0.02
    assert sc.materials[0].metallic == 1.0
    assert sc.materials[0].opacity == 1.0
    assert sc.materials[0].transmission == 0.0
    assert sc.nodes[0].params["r"] == pytest.approx(0.2)
    assert warns

    # Patch SET blend + quoted ADD + non-finite rejection
    patched = apply_patch(
        sc,
        'SET c1 blend=multiply\nADD label1 z=0.5 type=text content="Hello World" size=0.08\n',
    )
    assert patched.nodes[0].blend == "multiply"
    assert patched.nodes[1].params["content"] == "Hello World"
    with pytest.raises(ValueError, match="Non-finite"):
        apply_patch(patched, "SET c1 tx=nan")
    with pytest.raises(ValueError, match="blend"):
        apply_patch(patched, "SET c1 blend=invalid_mode")


def test_router_bounds_numpy_oklch_and_svg_depth_guard() -> None:
    eng = GraphAxisEngine(device="cpu")
    with pytest.raises(ValueError, match="bounds"):
        eng.render("META width=64 height=64\n", width=8, height=64)
    assert "Phase 3" not in eng._resolve_aux_label()

    # Malformed oklch falls back safely
    col = parse_color_rgba("oklch(not numbers here)", [], (0.1, 0.2, 0.3, 1.0))
    assert np.allclose(col, [0.1, 0.2, 0.3, 1.0])

    # Deep XML nesting bomb blocked
    deep_svg = "<svg>" + ("<g>" * 80) + "<circle r='5'/>" + ("</g>" * 80) + "</svg>"
    with pytest.raises(ValueError, match="nesting depth"):
        svg_to_graph(deep_svg)


def test_2dgs_python_edge_cases() -> None:
    empty_atom = GaussianAtom(id="empty", width=64, height=64, background=[0.1], gaussians=[])
    img = render_2dgs(empty_atom, width=32, height=32)
    assert img.shape == (32, 32, 4)

    with pytest.raises(ValueError, match="2048"):
        render_2dgs(empty_atom, width=4096, height=64)

    base = np.full((32, 32, 4), (10, 20, 30, 255), dtype=np.uint8)
    comp = composite_2dgs_atom(base, empty_atom)
    assert np.array_equal(comp, base)


def test_visual_atom_store_and_mcp_lifecycle() -> None:
    with VisualAtomStore(path=":memory:", preload_builtins=True) as store:
        assert store.count() >= 10
        assert store.search("!!! ???", limit=3) == []
    with GraphAxisMCPServer(device="cpu", memory_path=":memory:") as srv:
        assert srv.atom_store.count() >= 10


def test_fastapi_v101_atoms_and_fit_2dgs_endpoints() -> None:
    app = create_app(device="cpu", memory_path=":memory:")
    with TestClient(app) as client:
        h = client.get("/health")
        assert h.status_code == 200
        assert h.json()["version"] == "1.4.1"
        assert h.json()["atoms_count"] >= 10

        r_search = client.get("/v1/atoms", params={"q": "3d soccer ball", "kind": "gax_3d"})
        assert r_search.status_code == 200
        assert r_search.json()["matches"][0]["atom_id"] == "studio_3d/soccer_ball_3d"

        r_get = client.get("/v1/atoms/studio_3d/soccer_ball_3d", params={"render_preview": "true"})
        assert r_get.status_code == 200
        assert "preview_png_b64" in r_get.json()

        r_404 = client.get("/v1/atoms/nonexistent/atom")
        assert r_404.status_code == 404

        r_bad_kind = client.get("/v1/atoms", params={"kind": "bogus"})
        assert r_bad_kind.status_code == 400

        # Multipart 2DGS fit
        arr = np.full((64, 64, 4), (30, 60, 120, 255), dtype=np.uint8)
        arr[16:48, 16:48] = (240, 180, 40, 255)
        buf = io.BytesIO()
        Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
        r_fit = client.post(
            "/v1/graph/fit_2dgs",
            files={"image": ("test.png", buf.getvalue(), "image/png")},
            data={"n_gaussians": "128", "steps": "40", "max_dim": "64"},
        )
        assert r_fit.status_code == 200
        body = r_fit.json()
        assert body["n_gaussians"] == 128
        assert math.isfinite(body["psnr"]) and body["psnr"] > 18.0
        assert "preview_png_b64" in body
