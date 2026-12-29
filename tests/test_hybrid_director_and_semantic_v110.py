"""Tests for GraphAxis v1.1.0: pluggable micro-refiner pipeline & zero-SAM/zero-DINO semantic selector."""

from __future__ import annotations

import io
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import graphaxis
from graphaxis import (
    EditOp,
    GraphAxisEngine,
    HybridDirectorPipeline,
    HybridImageEditor,
    RefinerConfig,
    UniversalPhotoRefiner,
    select_regions_semantic,
)
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def _grass_and_white_ball(size: int = 96) -> np.ndarray:
    arr = np.full((size, size, 4), (72, 138, 56, 255), dtype=np.uint8)
    cy, cx = size // 2, size // 2
    yy, xx = np.ogrid[:size, :size]
    ball_mask = (xx - cx) ** 2 + (yy - cy) ** 2 <= (size // 4) ** 2
    arr[ball_mask] = (246, 246, 248, 255)
    return arr


def test_version_is_1_1_0() -> None:
    assert graphaxis.__version__ == "1.5.0"


def test_hybrid_director_pipeline_custom_refiner_and_fallback() -> None:
    gax = """
    META width=192 height=192 background=#0f172a
    N bg z=0.0 type=bg_grad fill=#0f172a fill2=#1e293b angle=90
    N hero z=0.3 type=sdf_circle tx=0.0 ty=0.0 r=0.45 fill=#38bdf8
    N title z=0.9 type=text tx=0.0 ty=0.0 content="SHARP" size=0.14 bold=true color=#f8fafc
    """
    seen: dict[str, object] = {}

    def mock_refiner(*, prompt, rgba, depth, normals, masks, edit_mask, strength):
        seen["prompt"] = prompt
        seen["has_depth"] = depth.shape == rgba.shape[:2]
        seen["has_normals"] = normals.shape[:2] == rgba.shape[:2]
        seen["has_masks"] = masks.shape == rgba.shape[:2]
        seen["strength"] = strength
        # Add subtle warm tint to verify refiner ran while protected nodes & text remain exact
        out = rgba.copy()
        out[..., 0] = np.clip(out[..., 0].astype(np.int32) + 40, 0, 255).astype(np.uint8)
        return out

    eng = GraphAxisEngine(device="cpu")
    ref = UniversalPhotoRefiner(RefinerConfig(provider="custom", strength=0.38), custom_fn=mock_refiner)
    pipe = HybridDirectorPipeline(engine=eng, refiner=ref)

    res = pipe.run(gax, prompt="studio glass orb", width=192, height=192, strength=0.38, preserve_text=True, protected_node_ids=["hero"])
    assert res.refined_used is True
    assert res.refiner_provider == "custom"
    assert seen["has_depth"] and seen["has_normals"] and seen["has_masks"]
    assert res.director_ms >= 0.0 and res.restamp_ms >= 0.0
    # Background outside hero received +40 red tint from refiner
    assert int(res.rgba[4, 4, 0]) > int(eng.render(gax, width=192, height=192).rgba[4, 4, 0]) + 20

    # Zero-VRAM pass-through (`provider="none"`)
    pipe_none = HybridDirectorPipeline(engine=eng, refiner=UniversalPhotoRefiner(RefinerConfig(provider="none")))
    r_none = pipe_none.run(gax, width=128, height=128)
    assert r_none.refined_used is False
    assert r_none.rgba.shape == (128, 128, 4)

    # Unreachable refiner falls back gracefully to deterministic GraphAxis render
    def broken_refiner(**_kw):
        raise RuntimeError("refiner offline Bearer secret123")

    pipe_bad = HybridDirectorPipeline(engine=eng, refiner=UniversalPhotoRefiner(RefinerConfig(provider="custom"), custom_fn=broken_refiner))
    r_bad = pipe_bad.run(gax, width=128, height=128, fallback_to_math=True)
    assert r_bad.refined_used is False
    assert r_bad.warnings and "secret123" not in r_bad.warnings[0]


def test_refiner_ssrf_guards() -> None:
    for prov in ("comfyui", "a1111", "openai-compatible"):
        for bad_url in ("http://169.254.169.254:8188", "http://0xa9fea9fe:7860"):
            with pytest.raises(ValueError, match="SSRF|Blocked"):
                UniversalPhotoRefiner(RefinerConfig(provider=prov, base_url=bad_url))


def test_semantic_select_deterministic_and_any_llm_and_edit_op() -> None:
    arr = _grass_and_white_ball(96)

    # Bilingual deterministic zero-LLM mode
    sel_en = select_regions_semantic(arr, "green grass", n_regions=8)
    assert sel_en.method == "deterministic"
    assert sel_en.region_ids and sel_en.source_color is not None

    sel_es = select_regions_semantic(arr, "césped verde en el fondo", n_regions=8)
    assert sel_es.region_ids

    # Any-LLM mock client mode
    class _MockLLM:
        def complete(self, _messages):
            return json.dumps({"region_ids": sel_en.region_ids[:1], "source_color": "#488a38", "tolerance": 0.22, "rationale": "matched grass"})

    sel_llm = select_regions_semantic(arr, "lawn", llm_client=_MockLLM(), n_regions=8)
    assert sel_llm.method == "llm"
    assert sel_llm.region_ids == sel_en.region_ids[:1]

    # Bad LLM JSON gracefully falls back to deterministic
    class _BadLLM:
        def complete(self, _messages):
            return "not json at all"

    sel_fb = select_regions_semantic(arr, "green grass", llm_client=_BadLLM(), n_regions=8)
    assert sel_fb.method == "deterministic" and sel_fb.region_ids

    # End-to-end EditOp(query=...) leaves the white ball 100% untouched!
    ed_op = EditOp.from_dict({"op": "recolor", "query": "green grass", "color": "#2563eb", "feather_px": 0})
    editor = HybridImageEditor(arr, n_regions=8)
    ed = editor.apply([ed_op], device="cpu")
    # Center pixel (white ball) strictly bit-identical!
    assert np.array_equal(ed.rgba[48, 48, :3], arr[48, 48, :3])
    # Corner pixel (grass) shifted strongly toward blue!
    assert int(ed.rgba[4, 4, 2]) > int(arr[4, 4, 2]) + 40


def test_mcp_and_fastapi_v110_endpoints() -> None:
    gax = "META width=128 height=128\nN c z=0.2 type=sdf_circle r=0.4 fill=#38bdf8\n"
    with GraphAxisMCPServer(device="cpu", memory_path=":memory:") as srv:
        resp = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 10,
                "method": "tools/call",
                "params": {"name": "refine_scene", "arguments": {"gax": gax, "width": 128, "height": 128}},
            }
        )
        assert resp is not None and resp["result"]["isError"] is False
        assert json.loads(resp["result"]["content"][0]["text"])["refined_used"] is False

    app = create_app(device="cpu", memory_path=":memory:", api_key="k110")
    with TestClient(app) as client:
        assert client.post("/v1/graph/refine", json={"gax": gax}).status_code == 401
        hdrs = {"Authorization": "Bearer k110"}

        r_ok = client.post("/v1/graph/refine", json={"gax": gax, "width": 128, "height": 128}, headers=hdrs)
        assert r_ok.status_code == 200
        assert "rgb_png_b64" in r_ok.json()

        r_ssrf = client.post(
            "/v1/graph/refine",
            json={"gax": gax, "refiner_provider": "comfyui", "refiner_url": "http://169.254.169.254:8188"},
            headers=hdrs,
        )
        assert r_ssrf.status_code == 400

        buf = io.BytesIO()
        Image.fromarray(_grass_and_white_ball(64), mode="RGBA").save(buf, format="PNG")
        r_sel = client.post(
            "/v1/graph/select_regions",
            files={"image": ("gb.png", buf.getvalue(), "image/png")},
            data={"query": "green grass", "n_regions": "8"},
            headers=hdrs,
        )
        assert r_sel.status_code == 200
        assert r_sel.json()["region_ids"]
