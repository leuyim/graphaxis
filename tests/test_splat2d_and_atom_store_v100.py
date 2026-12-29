"""Tests for GraphAxis v1.0.0: pure-Rust 2DGS rasterizer/optimizer, Qdrant Visual Atom Store, and MCP tools."""

from __future__ import annotations

import base64
import io
import json
import time

import numpy as np
from PIL import Image

import graphaxis
from graphaxis import (
    ExpertRegistry,
    GaussianAtom,
    GraphAxisEngine,
    VisualAtom,
    VisualAtomStore,
    composite_2dgs_atom,
    fit_image_to_2dgs,
    render_2dgs,
)
from graphaxis.mcp.server import GraphAxisMCPServer


def _make_rich_test_image(w: int = 128, h: int = 128) -> np.ndarray:
    """Render a smooth studio_3d soccer ball scene for deterministic 2DGS fitting tests."""
    reg = ExpertRegistry()
    exp = reg.get("studio_3d")
    gax_studio = exp.exemplars["soccer_ball_3d"].replace("sky=daylight", "sky=studio").replace("pattern=grass", "pattern=checker")
    engine = GraphAxisEngine(device="cpu")
    res = engine.render(gax_studio, width=w, height=h)
    return res.rgba


def _rgba_to_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_version_is_1_0_0() -> None:
    assert graphaxis.__version__ == "1.7.0"


def test_fit_render_recolor_and_composite_2dgs() -> None:
    src = _make_rich_test_image(128, 128)
    t0 = time.perf_counter()
    atom, preview = fit_image_to_2dgs(
        src,
        n_gaussians=512,
        steps=120,
        max_dim=128,
        seed=42,
        atom_id="test_soccer_gs2d",
        tags=["soccer", "3d"],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert len(atom.gaussians) == 512
    assert preview.shape == (128, 128, 4)
    assert elapsed_ms < 5000.0, f"fit too slow: {elapsed_ms:.1f} ms"
    assert atom.ssim >= 0.85, f"expected SSIM >= 0.85, got {atom.ssim}"
    assert atom.psnr >= 22.0, f"expected PSNR >= 22.0 dB, got {atom.psnr}"

    # Round-trip JSON serialization
    loaded = GaussianAtom.from_json(atom.to_json())
    assert loaded.id == "test_soccer_gs2d"
    assert len(loaded.gaussians) == 512

    # Resolution-independent upscale render to 512x512
    t_r = time.perf_counter()
    upscaled = render_2dgs(loaded, width=512, height=512)
    render_ms = (time.perf_counter() - t_r) * 1000.0
    assert upscaled.shape == (512, 512, 4)
    assert render_ms < 250.0, f"upscaled 512x512 render too slow: {render_ms:.1f} ms"

    # OKLCH recolor changes RGB perceptibly while keeping alpha/geometry
    recolored = loaded.recolor_oklch("#e63946", strength=0.9)
    rec_img = render_2dgs(recolored, width=128, height=128)
    assert float(np.mean(rec_img[:, :, 0])) > float(np.mean(preview[:, :, 0])) + 15.0

    # Transform + composite onto solid dark canvas
    canvas = np.full((256, 256, 4), (15, 20, 30, 255), dtype=np.uint8)
    comp = composite_2dgs_atom(canvas, loaded, dx=0.05, dy=-0.03, scale=0.8, rot_deg=15.0)
    assert comp.shape == (256, 256, 4)
    assert not np.array_equal(comp[:, :, :3], canvas[:, :, :3])


def test_visual_atom_store_builtins_search_and_security() -> None:
    store = VisualAtomStore(path=":memory:", preload_builtins=True)
    all_atoms = store.list_atoms()
    ids = {a["atom_id"] for a in all_atoms}
    assert "studio_3d/soccer_ball_3d" in ids
    assert "gi_neon_studio/neon_gi_2d" in ids
    assert any(aid.startswith("studio_cinema/") for aid in ids)

    # Search finds soccer_ball_3d at rank #1
    hits = store.search("3d soccer ball", kind="gax_3d", limit=3)
    assert hits and hits[0]["atom_id"] == "studio_3d/soccer_ball_3d"

    # Anti-poisoning gate rejects unverified atoms
    bad = VisualAtom(
        atom_id="custom/poison",
        kind="gax_2d",
        name="poisoned atom",
        gax="META width=64 height=64",
        verified=True,
    )
    assert store.upsert_atom(bad, verified=False) is False
    assert store.get("custom/poison") is None

    # Verified gs2d atom stores and retrieves cleanly
    good = VisualAtom(
        atom_id="custom/sprite_gs2d",
        kind="gs2d",
        name="red badge sprite",
        description="fitted red 2D Gaussian badge",
        tags=["badge", "red", "sprite"],
        gs2d={"id": "sprite", "width": 64, "height": 64, "background": [0.0, 0.0, 0.0], "gaussians": []},
        verified=True,
    )
    assert store.upsert_atom(good, verified=True) is True
    got = store.get("custom/sprite_gs2d")
    assert got is not None and got.kind == "gs2d"
    gs_hits = store.search("red badge sprite", kind="gs2d", limit=3)
    assert gs_hits and gs_hits[0]["atom_id"] == "custom/sprite_gs2d"

    # SSRF guard blocks cloud metadata endpoint and safely falls back
    ssrf_store = VisualAtomStore(
        path=":memory:",
        url="http://169.254.169.254:6333",
        preload_builtins=False,
    )
    assert ssrf_store.backend_mode != "qdrant-server"
    assert ssrf_store.init_warnings


def test_mcp_v100_tools_fit_2dgs_and_search_visual_atoms() -> None:
    srv = GraphAxisMCPServer(device="cpu", memory_path=":memory:")

    list_resp = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert list_resp is not None
    names = {t["name"] for t in list_resp["result"]["tools"]}
    assert "fit_2dgs" in names
    assert "search_visual_atoms" in names

    # Search atoms via MCP
    s_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "search_visual_atoms", "arguments": {"query": "3d soccer ball", "kind": "gax_3d"}},
        }
    )
    assert s_resp is not None and s_resp["result"]["isError"] is False
    payload = json.loads(s_resp["result"]["content"][0]["text"])
    assert payload["matches"][0]["atom_id"] == "studio_3d/soccer_ball_3d"

    # Fetch atom by id (returns GAX + preview PNG)
    g_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {"name": "search_visual_atoms", "arguments": {"atom_id": "studio_3d/soccer_ball_3d"}},
        }
    )
    assert g_resp is not None and g_resp["result"]["isError"] is False
    gax_txt = json.loads(g_resp["result"]["content"][0]["text"])["gax"].lower()
    assert ("mode=3d" in gax_txt) or ("sdf3d_" in gax_txt)
    assert len(g_resp["result"]["content"]) == 2

    # Fit 2DGS via MCP
    src = _make_rich_test_image(64, 64)
    f_resp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "fit_2dgs",
                "arguments": {"image_b64": _rgba_to_b64(src), "n_gaussians": 192, "steps": 45, "max_dim": 64},
            },
        }
    )
    assert f_resp is not None and f_resp["result"]["isError"] is False
    f_payload = json.loads(f_resp["result"]["content"][0]["text"])
    assert f_payload["n_gaussians"] == 192
    assert f_payload["psnr"] > 18.0
    assert f_resp["result"]["content"][1]["type"] == "image"
