"""FastAPI endpoint integration tests + OWASP security verification."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from graphaxis.demos import DEMO_SCENES
from graphaxis.server import create_app


def _make_png_bytes(w: int = 128, h: int = 128) -> bytes:
    arr = np.full((h, w, 4), (20, 35, 60, 255), dtype=np.uint8)
    arr[h // 3 : 2 * h // 3, w // 3 : 2 * w // 3, :3] = (40, 150, 235)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def test_server_endpoints_and_security_headers() -> None:
    app = create_app(device="cpu", memory_path=":memory:")
    client = TestClient(app)

    r_home = client.get("/")
    assert r_home.status_code == 200
    assert "GraphAxis Studio" in r_home.text
    assert r_home.headers["x-content-type-options"] == "nosniff"
    assert r_home.headers["x-frame-options"] == "DENY"
    assert "default-src 'self'" in r_home.headers["content-security-policy"]

    assert client.get("/health").json()["status"] == "ok"
    assert client.get("/v1/devices").status_code == 200
    assert len(client.get("/v1/experts").json()) >= 5
    assert "01_cyber_sunset" in client.get("/v1/demos").json()["demos"]

    # Render with channels & SVG
    r_ren = client.post(
        "/v1/graph/render",
        json={
            "gax": DEMO_SCENES["04_pixel_sprite"],
            "width": 128,
            "height": 128,
            "include_channels": True,
            "include_svg": True,
        },
    )
    assert r_ren.status_code == 200
    body = r_ren.json()
    assert body["depth_png_b64"]
    assert body["normals_png_b64"]
    assert body["masks_png_b64"]
    assert "<svg" in body["svg"]

    # SSE stream
    r_sse = client.post(
        "/v1/graph/stream",
        json={"gax": DEMO_SCENES["04_pixel_sprite"], "width": 96, "height": 96},
    )
    assert r_sse.status_code == 200
    assert "text/event-stream" in r_sse.headers["content-type"]
    assert "rgb_png_b64" in r_sse.text and "event: done" in r_sse.text

    # Patch
    r_pat = client.post(
        "/v1/graph/patch",
        json={"gax": DEMO_SCENES["04_pixel_sprite"], "patch": "MOVE body dy=0.05", "width": 96, "height": 96},
    )
    assert r_pat.status_code == 200

    # OpenAI Drop-In /v1/images/generations
    r_gen = client.post(
        "/v1/images/generations",
        json={"demo": "04_pixel_sprite", "size": "128x128"},
    )
    assert r_gen.status_code == 200
    assert len(r_gen.json()["data"][0]["b64_json"]) > 100

    # img2graph + understand + /v1/images/edits
    png_b = _make_png_bytes()
    r_i2g = client.post(
        "/v1/graph/img2graph",
        files={"image": ("test.png", png_b, "image/png")},
        data={"mode": "hybrid", "n_primitives": "16"},
    )
    assert r_i2g.status_code == 200
    assert r_i2g.json()["ssim"] is not None

    r_und = client.post(
        "/v1/graph/understand",
        json={"image_b64": base64.b64encode(png_b).decode("ascii"), "n_regions": 6},
    )
    assert r_und.status_code == 200
    assert r_und.json()["region_count"] >= 2

    r_ed = client.post(
        "/v1/images/edits",
        files={"image": ("test.png", png_b, "image/png")},
        data={"ops_json": json.dumps([{"op": "recolor", "position": "center", "color": "#f97316", "feather_px": 0}])},
    )
    assert r_ed.status_code == 200
    assert r_ed.json()["graphaxis"]["untouched_preserved_ratio"] == 1.0

    # Memory search
    assert client.get("/v1/memory/search", params={"q": "sunset"}).status_code == 200

    # OWASP: invalid resolution / cycle -> 4xx (never 500)
    assert client.post("/v1/graph/render", json={"gax": "META width=9999 height=128"}).status_code in (400, 422)
    assert client.post("/v1/graph/render", json={"gax": "N a parent=b type=sdf_circle\nN b parent=a type=sdf_circle"}).status_code in (400, 422)


def test_bearer_auth_and_static_asset_hygiene() -> None:
    app = create_app(device="cpu", memory_path=":memory:", api_key="secret-test-key")
    client = TestClient(app)
    assert client.get("/health").status_code == 200
    assert client.get("/v1/devices").status_code == 401
    assert client.get("/v1/devices", headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.get("/v1/devices", headers={"Authorization": "Bearer secret-test-key"}).status_code == 200

    static_dir = Path(__file__).resolve().parent.parent / "python" / "graphaxis" / "server" / "static"
    for f in static_dir.iterdir():
        txt = f.read_text(encoding="utf-8")
        # Zero external CDN scripts/styles/images/fetch calls (allow attribution anchor to dimworks.org)
        scrubbed = txt.replace('href="https://www.dimworks.org"', "")
        assert "http://" not in scrubbed and "https://" not in scrubbed, f"Unexpected external URL found in {f.name}"
        assert "innerHTML" not in txt, f"innerHTML found in {f.name}"
        assert "eval(" not in txt, f"eval() found in {f.name}"
