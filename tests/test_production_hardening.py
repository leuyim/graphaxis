"""Production hardening, adversarial input, SSRF, MCP error code & concurrency stress tests."""

from __future__ import annotations

import base64
import io
import threading

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import GraphAxisEngine
from graphaxis.ir import apply_patch, heal_scene, parse_gax
from graphaxis.llm import AgenticGraphGenerator, LLMClient, LLMConfig
from graphaxis.llm.adapter import validate_llm_base_url
from graphaxis.mcp import GraphAxisMCPServer
from graphaxis.memory import GraphMemoryStore
from graphaxis.server import create_app


def _png_bytes(w: int = 64, h: int = 64) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.full((h, w, 4), (30, 60, 90, 255), dtype=np.uint8), mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def test_healer_prose_extraction_and_full_gax_normalization() -> None:
    llm_text = """Sure! Here is your scene:
```gax
META title="Prose" width=128 height=128 background=#111
N dot z=0.3 type=circle radius=-0.25 fill=#f00
```
Hope you enjoy it!"""
    sc, warnings = heal_scene(llm_text)
    assert len(sc.nodes) == 1
    assert sc.nodes[0].type == "sdf_circle"
    assert sc.nodes[0].params["r"] == pytest.approx(0.25)
    assert sc.nodes[0].fill == "#ff0000"
    assert sc.meta.background == "#111111"
    assert any("primitive alias" in w.lower() for w in warnings)
    assert any("clamped" in w.lower() for w in warnings)

    # Bare directives surrounded by prose (no code fences)
    bare = "Here you go:\nMETA width=128 height=128\nN b z=0.2 type=rect w=0.4 h=0.4 fill=#0f0\nEnjoy!"
    sc2, _ = heal_scene(bare)
    assert sc2.nodes[0].type == "sdf_box"
    assert sc2.nodes[0].fill == "#00ff00"


def test_rust_core_warns_on_bad_primitives_zero_scale_and_self_csg() -> None:
    eng = GraphAxisEngine(device="cpu")
    gax = """
    META width=64 height=64
    N u z=0.1 type=unknown_prim fill=99 mat=99
    N z0 z=0.2 type=sdf_circle sx=0 sy=0 r=0.2
    N sc z=0.3 type=sdf_circle r=0.2 csg=smooth_union csg_target=sc csg_k=0.1
    """
    res = eng.render(gax)
    joined = " | ".join(res.warnings).lower()
    assert "unknown primitive" in joined
    assert "palette index" in joined
    assert "material index" in joined
    assert "degenerate" in joined
    assert "itself as csg.target" in joined


def test_patch_and_parser_raise_clean_value_errors() -> None:
    base = parse_gax("N a type=sdf_circle r=0.2")
    for bad_patch in ("DEL", "SET", "MOVE", "SCALE", "ROTATE", "ADD", "SET a tx=abc"):
        with pytest.raises(ValueError):
            apply_patch(base, bad_patch)
    for bad_gax in ("M broken_no_colon", "L broken_no_colon", "N a z=notanum type=sdf_circle"):
        with pytest.raises(ValueError):
            parse_gax(bad_gax)


def test_ssrf_guard_on_llm_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError):
        validate_llm_base_url("file:///etc/passwd")
    with pytest.raises(ValueError):
        validate_llm_base_url("http://169.254.169.254/latest/meta-data")
    assert validate_llm_base_url("http://127.0.0.1:11434/v1") == "http://127.0.0.1:11434/v1"

    monkeypatch.setenv("GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS", "1")
    with pytest.raises(ValueError):
        validate_llm_base_url("http://127.0.0.1:11434/v1")
    with pytest.raises(ValueError):
        validate_llm_base_url("http://localhost:8080/v1")


def test_agentic_generator_auto_repairs_bad_first_output_and_deterministic_id() -> None:
    attempts = {"n": 0}

    def flaky_llm(_msgs: list[dict[str, str]]) -> str:
        attempts["n"] += 1
        if attempts["n"] == 1:
            return "Sorry, here is prose with broken line:\nM no_colon_here"
        return "META width=128 height=128 style=minimal_logo background=#0f172a\nN c z=0.3 type=circle r=0.3 fill=#38bdf8"

    store = GraphMemoryStore(path=":memory:")
    gen = AgenticGraphGenerator(
        LLMClient(LLMConfig(provider="mock", model="m"), mock_fn=flaky_llm),
        engine=GraphAxisEngine(device="cpu"),
        memory_store=store,
    )
    out = gen.generate("blue minimal dot", width=128, height=128, max_refine_rounds=0)
    assert attempts["n"] == 2
    assert out.verdict.passed
    assert out.indexed_in_memory
    store.close()


def test_fastapi_adversarial_inputs_return_clean_4xx_without_leaks() -> None:
    app = create_app(device="cpu", memory_path=":memory:")
    with TestClient(app, raise_server_exceptions=False) as cli:
        bad_calls = [
            cli.post("/v1/images/generations", json={"demo": "04_pixel_sprite", "size": "abcxdef"}),
            cli.post("/v1/graph/img2graph", files={"image": ("x.png", b"", "image/png")}),
            cli.post("/v1/graph/img2graph", files={"image": ("x.png", b"not-an-image", "image/png")}),
            cli.post("/v1/images/edits", files={"image": ("x.png", _png_bytes(), "image/png")}, data={"ops_json": "{bad"}),
            cli.post("/v1/images/edits", files={"image": ("x.png", _png_bytes(), "image/png")}, data={"ops_json": '{"op":"recolor"}'}),
            cli.post("/v1/graph/understand", json={"image_b64": "not-base64!!!"}),
            cli.post("/v1/graph/render", json={"gax": "N a type=sdf_circle", "device": "quantum"}),
            cli.post("/v1/graph/stream", json={"gax": "N a type=sdf_circle", "device": "quantum"}),
            cli.post("/v1/graph/patch", json={"gax": "N a type=sdf_circle", "patch": "UNKNOWN a"}),
            cli.post("/v1/images/generations", json={"prompt": "test", "llm_provider": "openai-compatible", "llm_base_url": "file:///etc/passwd", "llm_model": "x"}),
        ]
        for r in bad_calls:
            assert r.status_code in (400, 413, 422), f"Expected 4xx, got {r.status_code}: {r.text}"
            assert "0x7" not in r.text, f"Leaked memory address in error: {r.text}"


def test_mcp_exact_jsonrpc_error_codes() -> None:
    srv = GraphAxisMCPServer(device="cpu", memory_path=":memory:")
    r_missing = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "render_graph", "arguments": {}}})
    assert r_missing["error"]["code"] == -32602

    r_bad_ops = srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "edit_image", "arguments": {"image_b64": base64.b64encode(_png_bytes()).decode(), "ops": "bad"}}})
    assert r_bad_ops["error"]["code"] == -32602

    r_unknown_exp = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "list_and_stack_experts", "arguments": {"specs": ["nonexistent"]}}})
    assert r_unknown_exp["result"]["isError"] is True

    r_unknown_tool = srv.handle_request({"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "nope", "arguments": {}}})
    assert r_unknown_tool["error"]["code"] == -32601


def test_concurrent_gpu_cpu_qdrant_stress() -> None:
    from graphaxis.engine.router import probe_devices

    has_gpu = bool(probe_devices().get("gpus"))
    store = GraphMemoryStore(path=":memory:")
    errors: list[tuple[int, str]] = []

    def worker(idx: int) -> None:
        try:
            dev = "gpu" if (has_gpu and idx % 2 == 0) else "cpu"
            eng = GraphAxisEngine(device=dev, threads=4)
            scene_key = "05_sdf_sculpture" if idx % 2 == 0 else "01_cyber_sunset"
            for step in range(3):
                res = eng.render(DEMO_SCENES[scene_key], width=256, height=256)
                assert res.rgba.shape == (256, 256, 4)
                store.index_scene(
                    res.scene,
                    point_id=f"stress:{idx}:{step}",
                    prompt=f"sunset sculpture stress {idx}",
                    verified=True,
                )
                _ = store.search_by_prompt("sunset sculpture", limit=2, min_score=0.2)
        except Exception as exc:
            errors.append((idx, repr(exc)))

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert errors == [], f"Concurrency errors: {errors}"
    assert store.count() == 24
    store.close()
