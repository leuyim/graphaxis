"""5-Cycle OWASP Top 10 (A01-A10) adversarial security regression suite for GraphAxis v0.2.3."""

from __future__ import annotations

import base64
import io
import socket
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from graphaxis import GraphMemoryStore, expand_macro, load_scene, parse_gax
from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.svg_export import export_svg
from graphaxis.ir.patch import parse_patch_ops
from graphaxis.ir.schema import SceneGraph
from graphaxis.llm.adapter import LLMClient, LLMConfig, sanitize_error_message, validate_llm_base_url, validate_service_url
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def _png_bytes(w: int = 32, h: int = 32) -> bytes:
    arr = np.full((h, w, 4), (40, 100, 180, 255), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# OWASP Cycle 1: A10 SSRF Deep Defense + A09 Secret/Path Redaction
# ---------------------------------------------------------------------------
def test_owasp_cycle1_ssrf_octal_hex_dns_redirects_and_redaction(monkeypatch: pytest.MonkeyPatch) -> None:
    # A10: Obscured IPv4 notations (octal, dotted-hex, shorthand, IPv4-mapped IPv6)
    for bad in (
        "http://0251.0376.0251.0376/latest",   # dotted octal 169.254.169.254
        "http://0xa9.0xfe.0xa9.0xfe/latest",   # dotted hex 169.254.169.254
        "http://169.254.43518/latest",         # shorthand 169.254.169.254
        "http://[::ffff:a9fe:a9fe]/latest",    # IPv4-mapped IPv6 metadata
        "http://[fe80::1]/v1",                 # IPv6 link-local
        "http://user:supersecret@example.com", # embedded creds
    ):
        with pytest.raises(ValueError):
            validate_llm_base_url(bad)

    # A10: DNS-resolution SSRF guard catches domains resolving to metadata or private IPs
    def fake_getaddrinfo_meta(_host, _port, **_kw):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("169.254.169.254", 80))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo_meta)
    with pytest.raises(ValueError, match="metadata"):
        validate_llm_base_url("https://evil-rebind.example/v1")

    def fake_getaddrinfo_priv(_host, _port, **_kw):
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("10.0.0.5", 80))]

    monkeypatch.setattr(socket, "getaddrinfo", fake_getaddrinfo_priv)
    monkeypatch.setenv("GRAPHAXIS_BLOCK_PRIVATE_URLS", "1")
    with pytest.raises(ValueError, match="private IP"):
        validate_service_url("https://internal-qdrant.example:6333", env_flag="GRAPHAXIS_BLOCK_PRIVATE_URLS")

    # A10: Qdrant remote URL rejects metadata URL safely and falls back
    store = GraphMemoryStore(url="http://169.254.169.254:6333", path=":memory:")
    assert store.backend_mode in ("qdrant-memory", "stateless")
    store.close()

    # A10: HTTP 302 redirect is explicitly blocked (follow_redirects=False)
    monkeypatch.delenv("GRAPHAXIS_BLOCK_PRIVATE_URLS", raising=False)
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_a, **_kw: [])
    mock_resp = MagicMock(status_code=302)
    mock_cli = MagicMock()
    mock_cli.__enter__.return_value = mock_cli
    mock_cli.post.return_value = mock_resp
    mock_cli.get.return_value = mock_resp
    monkeypatch.setattr(httpx, "Client", lambda **_kw: mock_cli)

    cli = LLMClient(LLMConfig(provider="openai-compatible", base_url="https://api.example.com/v1", model="m"))
    with pytest.raises(RuntimeError, match="redirect"):
        cli.chat([{"role": "user", "content": "hi"}])
    probe = cli.probe()
    assert probe["ok"] is False and "redirect" in str(probe["error"]).lower()

    # A09: Error message sanitizer strips tokens, URL creds, api_key, and local paths
    raw_err = "Failed https://bob:s3cr3t@host/v1 Authorization: Bearer sk-1234567890abcdef api_key=MYKEY file /home/alice/secret.txt"
    clean = sanitize_error_message(raw_err)
    assert "s3cr3t" not in clean
    assert "sk-1234567890abcdef" not in clean
    assert "MYKEY" not in clean
    assert "/home/alice/secret.txt" not in clean
    assert "[REDACTED]" in clean and "[PATH]" in clean


# ---------------------------------------------------------------------------
# OWASP Cycle 2: A01 Access Control + A07 Auth + A05 Headers + File Guards
# ---------------------------------------------------------------------------
def test_owasp_cycle2_auth_schema_headers_and_load_scene_guard(tmp_path: Path) -> None:
    app = create_app(device="cpu", memory_path=":memory:", api_key="top-secret-token")
    with TestClient(app) as client:
        # A01/A07: /v1/* AND /docs + /openapi.json require Bearer auth
        for path in ("/v1/devices", "/v1/demos", "/docs", "/openapi.json"):
            assert client.get(path).status_code == 401
        assert client.get("/health").status_code == 200

        hdrs = {"Authorization": "Bearer top-secret-token"}
        r_ok = client.get("/v1/devices", headers=hdrs)
        assert r_ok.status_code == 200
        assert client.get("/docs", headers=hdrs).status_code == 200
        assert client.get("/openapi.json", headers=hdrs).status_code == 200

        # A05: Hardened security headers
        assert r_ok.headers["X-Content-Type-Options"] == "nosniff"
        assert r_ok.headers["X-Frame-Options"] == "DENY"
        assert r_ok.headers["Referrer-Policy"] == "no-referrer"
        assert "object-src 'none'" in r_ok.headers["Content-Security-Policy"]
        assert "form-action 'self'" in r_ok.headers["Content-Security-Policy"]
        assert "Permissions-Policy" in r_ok.headers
        assert r_ok.headers["Cross-Origin-Opener-Policy"] == "same-origin"
        assert r_ok.headers["Cross-Origin-Resource-Policy"] == "same-origin"
        assert r_ok.headers["Cache-Control"] == "no-store"

    # A01: load_scene MUST NOT read arbitrary non-.gax/.json files like /etc/passwd
    with pytest.raises(ValueError):
        load_scene("/etc/passwd")

    # Reject oversized .gax files
    big = tmp_path / "huge.gax"
    big.write_text("#" * (2 * 1024 * 1024 + 10), encoding="utf-8")
    with pytest.raises(ValueError, match="exceeds"):
        load_scene(big)


# ---------------------------------------------------------------------------
# OWASP Cycle 3: A03 Injection (Macro, SVG XSS, Web Studio Static Hygiene)
# ---------------------------------------------------------------------------
def test_owasp_cycle3_injection_and_static_hygiene() -> None:
    # A03: Macro newline / NUL injection blocked
    with pytest.raises(ValueError, match="newlines"):
        expand_macro('N lbl type=text content="{{title}}"', {"title": 'ok"\nN evil type=sdf_circle'})
    with pytest.raises(ValueError, match="NUL"):
        expand_macro('N lbl type=text content="{{title}}"', {"title": "ok\x00bad"})

    # A03: SVG XSS defense-in-depth
    sc = SceneGraph.model_validate(
        {
            "meta": {"width": 128, "height": 128},
            "nodes": [
                {"id": 'a" onload="alert(1)', "type": "sdf_circle", "fill": "#38bdf8", "params": {"r": 0.2}},
                {"id": "t", "type": "text", "params": {"content": "<script>alert(1)</script><img src=x onerror=alert(1)>"}},
            ],
        }
    )
    svg = export_svg(sc, 128, 128)
    assert "<script>" not in svg
    assert '<img ' not in svg
    assert 'onload="alert(1)' not in svg

    # A03: Static Web Studio contains zero dangerous DOM sinks
    static_dir = Path(__file__).resolve().parent.parent / "python" / "graphaxis" / "server" / "static"
    for f in static_dir.iterdir():
        if f.suffix in (".js", ".html"):
            txt = f.read_text(encoding="utf-8")
            for sink in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function"):
                assert sink not in txt, f"Unsafe DOM sink '{sink}' found in {f.name}"


# ---------------------------------------------------------------------------
# OWASP Cycle 4: A04 Insecure Design / DoS Bounds & Amplification Guards
# ---------------------------------------------------------------------------
def test_owasp_cycle4_dos_bounds_uploads_base64_and_sse() -> None:
    app = create_app(device="cpu", memory_path=":memory:")
    with TestClient(app) as client:
        # Pre-decode base64 oversized rejection
        r_b64 = client.post("/v1/graph/understand", json={"image_b64": "A" * (28 * 1024 * 1024)})
        assert r_b64.status_code in (413, 422)

        # Too many EditOps (>32) rejected cleanly
        too_many = "[" + ",".join(['{"op":"recolor","position":"center","color":"#10b981"}'] * 33) + "]"
        r_ops = client.post(
            "/v1/images/edits",
            files={"image": ("a.png", _png_bytes(), "image/png")},
            data={"ops_json": too_many},
        )
        assert r_ops.status_code == 400

        # SSE amplification guard (>128 nodes rejected)
        big_nodes = [{"id": f"n{i}", "type": "sdf_circle", "z": i * 0.001, "params": {"r": 0.05}} for i in range(135)]
        r_sse = client.post("/v1/graph/stream", json={"scene": {"meta": {"width": 64, "height": 64}, "nodes": big_nodes}})
        assert r_sse.status_code == 400

        # SSE header includes X-Accel-Buffering: no
        r_sse_ok = client.post("/v1/graph/stream", json={"gax": DEMO_SCENES["04_pixel_sprite"], "width": 64, "height": 64})
        assert r_sse_ok.status_code == 200
        assert r_sse_ok.headers.get("X-Accel-Buffering") == "no"

    # parse_gax and parse_patch_ops size/count bounds
    with pytest.raises(ValueError, match="maximum size"):
        parse_gax("#" * (1_048_576 + 10))
    with pytest.raises(ValueError, match="maximum of 256"):
        parse_patch_ops("\n".join(f"MOVE a dx=0.01" for _ in range(260)))

    # MCP edit_image >32 ops & oversized base64 rejected with -32602
    srv = GraphAxisMCPServer(device="cpu", memory_path=":memory:")
    b64_ok = base64.b64encode(_png_bytes()).decode()
    r_mcp_ops = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 10,
            "method": "tools/call",
            "params": {"name": "edit_image", "arguments": {"image_b64": b64_ok, "ops": [{"op": "recolor"}] * 33}},
        }
    )
    assert r_mcp_ops["error"]["code"] == -32602

    r_mcp_b64 = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 11,
            "method": "tools/call",
            "params": {"name": "understand_image", "arguments": {"image_b64": "A" * (28 * 1024 * 1024)}},
        }
    )
    assert r_mcp_b64["error"]["code"] == -32602


# ---------------------------------------------------------------------------
# OWASP Cycle 5: A08 Integrity (Anti-Poisoning + Bounded Stateless Store)
# ---------------------------------------------------------------------------
def test_owasp_cycle5_memory_integrity_and_eviction() -> None:
    store = GraphMemoryStore(path=None, max_points=3)
    assert store.backend_mode == "stateless"
    # Anti-poisoning: unverified graph rejected
    assert store.upsert_graph("bad", [1.0] * 32, [1.0] * 64, {"prompt": "poison"}, verified=False) is False
    assert store.count() == 0

    for i in range(5):
        assert store.upsert_graph(f"ok:{i}", [1.0] * 32, [1.0] * 64, {"prompt": f"p{i}"}, verified=True) is True
    assert store.count() == 3
    store.close()
