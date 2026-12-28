"""Automated OWASP Top 10 (5-cycle) regression suite for GraphAxis v1.0.1."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from graphaxis import (
    GaussianAtom,
    GraphAxisEngine,
    SceneGraph,
    VisualAtom,
    VisualAtomStore,
    fit_image_to_2dgs,
    render_2dgs,
)
from graphaxis.ir.parser import scene_to_gax
from graphaxis.llm.adapter import sanitize_error_message
from graphaxis.server.app import create_app


def test_owasp_cycle1_a01_a10_auth_traversal_and_ssrf() -> None:
    app = create_app(device="cpu", memory_path=":memory:", api_key="super-secret-v101")
    with TestClient(app) as client:
        # Unauthenticated requests to new v1.0.1 routes must return 401 WITH security headers
        for path in ("/v1/atoms", "/v1/atoms/studio_3d/soccer_ball_3d"):
            r = client.get(path)
            assert r.status_code == 401
            assert r.headers.get("x-content-type-options") == "nosniff"
            assert r.headers.get("x-frame-options") == "DENY"
            assert r.headers.get("cache-control") == "no-store"
            assert "content-security-policy" in r.headers

        r_fit = client.post("/v1/graph/fit_2dgs")
        assert r_fit.status_code == 401
        assert r_fit.headers.get("cache-control") == "no-store"

        hdrs = {"Authorization": "Bearer super-secret-v101"}
        # Path traversal / backslash / NUL / CR-LF rejected with 400
        for bad_id in ("../etc/passwd", "studio_3d\\soccer_ball_3d", "a%00b", "a%0Ab"):
            rb = client.get(f"/v1/atoms/{bad_id}", headers=hdrs)
            assert rb.status_code in (400, 404)

        # Oversized Content-Length returns 413 WITH security headers
        r_big = client.get("/v1/atoms", headers={**hdrs, "Content-Length": str(50 * 1024 * 1024)})
        assert r_big.status_code == 413
        assert r_big.headers.get("x-content-type-options") == "nosniff"

    # SSRF metadata bypass representations (octal, hex, IPv4-mapped IPv6, decimal)
    for bad_url in (
        "http://169.254.169.254:6333",
        "http://0xa9fea9fe:6333",
        "http://[::ffff:169.254.169.254]:6333",
        "http://2852039166:6333",
    ):
        with VisualAtomStore(path=":memory:", url=bad_url, preload_builtins=False) as s:
            assert s.backend_mode != "qdrant-server"
            assert s.init_warnings


def test_owasp_cycle2_a03_gax_and_atom_injection_guards() -> None:
    # Control-char / newline injection blocked at schema layer
    with pytest.raises(ValueError):
        SceneGraph.model_validate({"meta": {"style": "ok\nN evil type=sdf_circle"}})
    with pytest.raises(ValueError):
        SceneGraph.model_validate({"nodes": [{"id": "n1\nN evil", "type": "sdf_circle"}]})
    with pytest.raises(ValueError):
        VisualAtom(atom_id="../escape", kind="gax_2d", name="bad")
    with pytest.raises(ValueError):
        VisualAtom(atom_id="ok\ninjected", kind="gax_2d", name="bad")

    # Serializer keeps single-line safety even for weird identifier chars
    sc = SceneGraph.model_validate({"meta": {"style": "clean style"}, "nodes": [{"id": "a b", "type": "sdf_circle"}]})
    gax_txt = scene_to_gax(sc)
    assert "\nN " in gax_txt and gax_txt.count("\n") == 2

    # Static check: no dangerous code-execution sinks anywhere in python/graphaxis
    pkg_root = Path(__file__).resolve().parent.parent / "python" / "graphaxis"
    forbidden = ("eval(", "exec(", "pickle.load", "yaml.load(", "shell=True")
    for py_file in pkg_root.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        for pat in forbidden:
            assert pat not in src, f"Forbidden sink '{pat}' found in {py_file}"


def test_owasp_cycle3_a04_dos_caps_rust_and_python() -> None:
    # Giant Gaussians across 2048x2048 must trigger tile-bin budget error instead of OOM
    giant = [
        {"x": 0.5, "y": 0.5, "sx": 0.45, "sy": 0.45, "theta": 0.0, "r": 1.0, "g": 0.0, "b": 0.0, "alpha": 0.8}
        for _ in range(300)
    ]
    atom_giant = GaussianAtom(id="dos", width=2048, height=2048, background=[0.0, 0.0, 0.0], gaussians=giant)
    with pytest.raises(ValueError, match="tile bin budget"):
        render_2dgs(atom_giant, width=2048, height=2048)

    # fit_2dgs rejects oversized max_dim / n_gaussians / steps
    img = np.full((64, 64, 4), (40, 80, 120, 255), dtype=np.uint8)
    with pytest.raises(ValueError, match="n_gaussians"):
        fit_image_to_2dgs(img, n_gaussians=99999)
    with pytest.raises(ValueError, match="steps"):
        fit_image_to_2dgs(img, steps=999)
    with pytest.raises(ValueError, match="max_dim"):
        fit_image_to_2dgs(img, max_dim=1024)

    # Native fit rejects dim > 512 directly
    from graphaxis import _native

    with pytest.raises(ValueError, match="safe limit"):
        _native.fit_2dgs_native(bytes(528 * 528 * 4), 528, 528, 16, 1, 1)

    # GaussianAtom.from_json rejects NaN and > 16384 Gaussians
    bad_nan = json.dumps({
        "id": "x", "width": 64, "height": 64, "background": [0.0, 0.0, 0.0],
        "gaussians": [{"x": float("nan"), "y": 0.5, "sx": 0.1, "sy": 0.1, "theta": 0.0, "r": 1.0, "g": 0.0, "b": 0.0, "alpha": 1.0}],
    })
    with pytest.raises(ValueError, match="non-finite"):
        GaussianAtom.from_json(bad_nan)
    too_many = json.dumps({
        "id": "x", "width": 64, "height": 64, "background": [0.0, 0.0, 0.0],
        "gaussians": [{"x": 0.5, "y": 0.5, "sx": 0.1, "sy": 0.1, "theta": 0.0, "r": 1.0, "g": 0.0, "b": 0.0, "alpha": 1.0}] * 16_385,
    })
    with pytest.raises(ValueError, match="16384"):
        GaussianAtom.from_json(too_many)

    # Raymarch3D rejects > 128 3D nodes cleanly
    eng = GraphAxisEngine(device="cpu")
    many_3d = {
        "meta": {"mode": "3d", "width": 64, "height": 64},
        "nodes": [{"id": f"s{i}", "type": "sdf3d_sphere", "params": {"r": 0.1}} for i in range(130)],
    }
    with pytest.raises(ValueError, match="Too many 3D nodes"):
        eng.render(many_3d, width=64, height=64, device="cpu")


def test_owasp_cycle4_a08_a09_anti_poisoning_and_redaction() -> None:
    with VisualAtomStore(path=":memory:", preload_builtins=False) as store:
        huge = VisualAtom(atom_id="huge/gax", kind="gax_2d", name="huge", gax="A" * 600_000, verified=True)
        with pytest.raises(ValueError, match="512 KiB"):
            store.upsert_atom(huge, verified=True)
        unverified = VisualAtom(atom_id="bad/unver", kind="gax_2d", name="u", gax="META width=64 height=64", verified=True)
        assert store.upsert_atom(unverified, verified=False) is False

    leaked = (
        "Auth failed Bearer abcdef123456 with sk-proj1234567890abcdef and "
        "ghp_1234567890abcdef1234 at https://user:pw@example.com/api reading /home/alice/.env"
    )
    cleaned = sanitize_error_message(leaked)
    assert "abcdef123456" not in cleaned
    assert "sk-proj1234567890abcdef" not in cleaned
    assert "ghp_1234567890abcdef1234" not in cleaned
    assert "user:pw" not in cleaned
    assert "/home/alice" not in cleaned
