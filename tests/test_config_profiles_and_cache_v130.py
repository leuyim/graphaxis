"""Tests for GraphAxis v1.3.0: configurable quality presets, adaptive fast-paths, LRU cache, BVH cache & /v1/config."""

from __future__ import annotations

import time

import numpy as np
from fastapi.testclient import TestClient

import graphaxis
from graphaxis import (
    ExpertRegistry,
    GraphAxisConfig,
    GraphAxisEngine,
    MeshMaterial,
    compute_psnr,
    compute_ssim,
    generate_torus_knot_glb,
    parse_gax,
    render_mesh_bytes,
)
from graphaxis.ir.parser import scene_to_gax
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def test_version_and_presets_and_env(monkeypatch):
    assert graphaxis.__version__ == "1.4.1"
    uf = GraphAxisConfig.from_preset("ultra_fast")
    bal = GraphAxisConfig.from_preset("balanced")
    mx = GraphAxisConfig.from_preset("studio_max")
    assert uf.raymarch_steps < bal.raymarch_steps < mx.raymarch_steps
    assert uf.radiance_max_grid < bal.radiance_max_grid < mx.radiance_max_grid
    assert uf.splat_gaussians < bal.splat_gaussians < mx.splat_gaussians
    assert uf.mesh_shadow_samples < bal.mesh_shadow_samples < mx.mesh_shadow_samples

    custom = GraphAxisConfig.from_preset("custom", raymarch_steps=90, cache_max_entries=12)
    assert custom.quality == "custom"
    assert custom.raymarch_steps == 90
    assert custom.cache_max_entries == 12

    monkeypatch.setenv("GRAPHAXIS_QUALITY", "ultra_fast")
    monkeypatch.setenv("GRAPHAXIS_DEVICE", "cpu")
    monkeypatch.setenv("GRAPHAXIS_CACHE_ENTRIES", "16")
    monkeypatch.setenv("GRAPHAXIS_THREADS", "4")
    env_cfg = GraphAxisConfig.from_env()
    assert env_cfg.quality == "ultra_fast"
    assert env_cfg.device == "cpu"
    assert env_cfg.cache_max_entries == 16
    assert env_cfg.threads == 4


def test_meta_quality_roundtrip_and_healer():
    gax_in = "META width=128 height=128 mode=3d quality=ultra_fast\nN sp z=0 type=sdf3d_sphere r=0.4 fill=#38bdf8\n"
    sc = parse_gax(gax_in)
    assert sc.meta.quality == "ultra_fast"
    gax_out = scene_to_gax(sc)
    assert "quality=ultra_fast" in gax_out
    sc2 = parse_gax(gax_out)
    assert sc2.meta.quality == "ultra_fast"

    # Unknown quality heals cleanly to balanced
    eng = GraphAxisEngine(device="cpu", cache_max_entries=0)
    res = eng.render(
        "META width=64 height=64 quality=turbo_bogus\nN c z=0 type=sdf_circle r=0.4 fill=#22c55e\n"
    )
    assert res.scene.meta.quality == "balanced"
    assert any("quality" in w.lower() for w in res.warnings)


def test_adaptive_quality_speed_and_visual_fidelity():
    gax_3d = ExpertRegistry().get("studio_3d").exemplars["soccer_ball_3d"]
    eng = GraphAxisEngine(device="cpu", cache_max_entries=0)

    # Warmup
    _ = eng.render(gax_3d, width=160, height=160, quality="ultra_fast")

    t0 = time.perf_counter()
    r_fast = eng.render(gax_3d, width=256, height=256, quality="ultra_fast")
    ms_fast = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    r_bal = eng.render(gax_3d, width=256, height=256, quality="balanced")
    ms_bal = (time.perf_counter() - t1) * 1000.0

    t2 = time.perf_counter()
    r_max = eng.render(gax_3d, width=256, height=256, quality="studio_max")
    ms_max = (time.perf_counter() - t2) * 1000.0

    assert ms_fast < ms_max * 1.15 or r_fast.audit.render_ms < r_max.audit.render_ms
    ssim_bal_max = compute_ssim(r_bal.rgba, r_max.rgba)
    psnr_bal_max = compute_psnr(r_bal.rgba, r_max.rgba)
    assert ssim_bal_max >= 0.96, f"balanced vs studio_max SSIM too low: {ssim_bal_max:.4f} (fast={ms_fast:.1f}ms bal={ms_bal:.1f}ms max={ms_max:.1f}ms)"
    assert psnr_bal_max >= 30.0, f"balanced vs studio_max PSNR too low: {psnr_bal_max:.2f} dB"


def test_engine_lru_cache_hit_and_mutation_isolation():
    eng = GraphAxisEngine(device="cpu", cache_max_entries=2)
    gax = "META width=128 height=128\nN bg z=0 type=bg_grad fill=#0f172a fill2=#1e293b\nN c z=1 type=sdf_circle r=0.45 fill=#38bdf8\n"

    r1 = eng.render(gax)
    assert eng.cache_stats()["hits"] == 0
    assert eng.cache_stats()["misses"] == 1
    orig_px = r1.rgba[64, 64].copy()

    # Mutate caller array — must NOT corrupt cached copy
    r1.rgba[64, 64] = (255, 0, 0, 255)

    t0 = time.perf_counter()
    r2 = eng.render(gax)
    hit_ms = (time.perf_counter() - t0) * 1000.0
    assert eng.cache_stats()["hits"] == 1
    assert hit_ms < 25.0
    assert np.array_equal(r2.rgba[64, 64], orig_px)

    # Verify bounded LRU eviction at max=2
    eng.render(gax.replace("#38bdf8", "#f97316"))
    eng.render(gax.replace("#38bdf8", "#22c55e"))
    assert eng.cache_stats()["entries"] == 2
    eng.clear_cache()
    assert eng.cache_stats()["entries"] == 0


def test_mesh3d_quality_shadow_and_reflection_controls():
    glb = generate_torus_knot_glb(tubular_segments=48, radial_segments=12)
    r_fast = render_mesh_bytes(
        glb,
        "glb",
        width=160,
        height=160,
        material=MeshMaterial(quality="ultra_fast", shadow_samples=0, reflections=False),
    )
    r_max = render_mesh_bytes(
        glb,
        "glb",
        width=160,
        height=160,
        material=MeshMaterial(quality="studio_max", shadow_samples=4, reflections=True),
    )
    assert r_fast.triangle_count == r_max.triangle_count
    assert np.any(r_fast.masks == 1)
    assert np.any(r_max.masks == 1)
    # Disabling reflections & shadows should produce measurable pixel delta while keeping identical silhouettes
    assert np.mean(r_fast.masks == r_max.masks) > 0.999
    assert not np.array_equal(r_fast.rgba, r_max.rgba)


def test_fastapi_config_and_quality_param():
    app = create_app(device="cpu", api_key="test-secret-130")
    with TestClient(app) as client:
        unauth = client.get("/v1/config")
        assert unauth.status_code == 401
        assert unauth.headers.get("x-content-type-options") == "nosniff"

        hdr = {"Authorization": "Bearer test-secret-130"}
        cfg_resp = client.get("/v1/config", headers=hdr)
        assert cfg_resp.status_code == 200
        body = cfg_resp.json()
        assert body["version"] == "1.4.1"
        assert "ultra_fast" in body["presets"]
        assert "balanced" in body["presets"]
        assert "studio_max" in body["presets"]

        rnd = client.post(
            "/v1/graph/render",
            headers=hdr,
            json={
                "gax": "META width=96 height=96 mode=3d\nN sp z=0 type=sdf3d_sphere r=0.45 fill=#38bdf8\n",
                "quality": "ultra_fast",
            },
        )
        assert rnd.status_code == 200
        assert "quality=ultra_fast" in rnd.json()["gax"]

        m3d = client.post(
            "/v1/graph/render_mesh3d",
            headers=hdr,
            data={"preset": "torus_knot", "width": "128", "height": "128", "quality": "ultra_fast"},
        )
        assert m3d.status_code == 200
        assert m3d.json()["triangle_count"] > 1000


def test_mcp_accepts_quality_param():
    with GraphAxisMCPServer(device="cpu") as srv:
        r = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "render_graph",
                    "arguments": {
                        "gax": "META width=96 height=96 mode=3d\nN s z=0 type=sdf3d_sphere r=0.45 fill=#f59e0b\n",
                        "quality": "ultra_fast",
                    },
                },
            }
        )
        assert r is not None
        assert r["result"]["isError"] is False
