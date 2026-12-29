"""Tests for GraphAxis v1.6.0:
- Zero-VRAM SAM-style point_prompt / negative_points segmentation (OKLab Dijkstra)
- Moore-neighbor + RDP contour polygon extraction & rasterization
- Multi-instance foreground objects[] detection in analyze_image()
- EditOp roi_polygon / point_prompt / negative_points integration
- FastAPI POST /v1/graph/segment_point & MCP understand_image(points=...)
"""

from __future__ import annotations

import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

import graphaxis
from graphaxis import (
    EditOp,
    HybridImageEditor,
    analyze_image,
    extract_contour_polygon,
    rasterize_polygon_mask,
    segment_by_points,
)
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def _make_two_objects_scene(w: int = 320, h: int = 240) -> np.ndarray:
    im = Image.new("RGBA", (w, h), (105, 138, 65, 255))
    draw = ImageDraw.Draw(im)
    # Left red circle object
    draw.ellipse([38, 62, 126, 150], fill=(220, 48, 48, 255))
    # Right blue square object (clearly separated)
    draw.rectangle([196, 66, 280, 152], fill=(42, 108, 224, 255))
    return np.asarray(im, dtype=np.uint8)


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_v150_version() -> None:
    assert graphaxis.__version__ == "1.6.0"


def test_v150_multi_instance_objects_detection() -> None:
    arr = _make_two_objects_scene()
    info = analyze_image(arr, n_regions=12)
    assert info["object_count"] == 2
    assert len(info["objects"]) == 2
    zones = {o["spatial_zone"] for o in info["objects"]}
    assert any("left" in z for z in zones)
    assert any("right" in z for z in zones)
    for o in info["objects"]:
        assert len(o["polygon_norm"]) >= 3
        assert len(o["bbox_px"]) == 4
        assert len(o["dimensions_px"]) == 2
        assert o["id"] in info["edit_targets"]
    assert "OBJECTS (2)" in info["llm_scene_brief"]
    assert "of image" in info["llm_scene_brief"]
    assert "of foreground" in info["llm_scene_brief"]
    for sl in info["layers"]["foreground"]["color_sublayers"]:
        assert "layer_area_ratio" in sl and sl["layer_area_ratio"] > 0.0


def test_v150_point_prompt_and_negative_points() -> None:
    arr = _make_two_objects_scene()
    # Click inside the left red circle
    pm = segment_by_points(
        arr,
        points=[[0.25, 0.44]],
        negative_points=[[0.74, 0.45], [0.50, 0.15]],
        threshold=0.28,
    )
    assert pm.pixel_count > 1000
    assert pm.color_name == "red"
    assert len(pm.polygon_norm) >= 4
    # Must cover left circle center and exclude right blue square and grass background
    assert bool(pm.mask[106, 82]) is True
    assert bool(pm.mask[108, 238]) is False
    assert bool(pm.mask[20, 160]) is False
    d = pm.to_dict()
    assert "roi_polygon" in d["recommended_edit_op"]
    assert "mask" not in d


def test_v150_contour_roundtrip_and_editor_polygon_point() -> None:
    arr = _make_two_objects_scene()
    pm = segment_by_points(arr, points=[[0.25, 0.44]], threshold=0.28)
    poly = extract_contour_polygon(pm.mask, max_vertices=16)
    assert 4 <= len(poly) <= 16
    rmask = rasterize_polygon_mask(poly, arr.shape[1], arr.shape[0])
    assert bool(rmask[106, 82]) is True
    assert bool(rmask[108, 238]) is False

    editor = HybridImageEditor(arr, n_regions=12)
    # 1) Recolor ONLY clicked left circle using point_prompt
    res_pt = editor.apply([
        EditOp.from_dict({
            "op": "recolor",
            "point_prompt": [[0.25, 0.44]],
            "negative_points": [[0.74, 0.45]],
            "color": "#f59e0b",
        })
    ])
    assert res_pt.untouched_preserved_ratio == 1.0
    assert int(res_pt.rgba[106, 82, 0]) > 165 and int(res_pt.rgba[106, 82, 1]) > 85 and int(res_pt.rgba[106, 82, 2]) < 65
    # Right blue square stays 100% bit-identical
    assert np.array_equal(res_pt.rgba[108, 238, :3], arr[108, 238, :3])

    # 2) Recolor using roi_polygon
    res_poly = editor.apply([
        EditOp.from_dict({"op": "recolor", "roi_polygon": poly, "color": "#10b981"})
    ])
    assert res_poly.untouched_preserved_ratio == 1.0
    assert int(res_poly.rgba[106, 82, 1]) > int(res_poly.rgba[106, 82, 0])
    assert np.array_equal(res_poly.rgba[108, 238, :3], arr[108, 238, :3])


def test_v150_fastapi_segment_point_and_mcp_points() -> None:
    arr = _make_two_objects_scene()
    b64 = _png_b64(arr)

    app = create_app(device="cpu")
    client = TestClient(app)
    r = client.post(
        "/v1/graph/segment_point",
        json={
            "image_b64": b64,
            "points": [[0.25, 0.44]],
            "negative_points": [[0.74, 0.45]],
            "include_mask_png": True,
        },
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["pixel_count"] > 1000
    assert body["color_name"] == "red"
    assert len(body["polygon_norm"]) >= 3
    assert body.get("mask_png_b64")

    # MCP understand_image with optional points
    mcp = GraphAxisMCPServer(device="cpu")
    resp = mcp.handle_request({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": "understand_image",
            "arguments": {"image_b64": b64, "points": [[0.25, 0.44]]},
        },
    })
    assert resp is not None and not resp["result"]["isError"]
    import json
    parsed = json.loads(resp["result"]["content"][0]["text"])
    assert parsed["object_count"] == 2
    assert "point_mask" in parsed
    assert parsed["point_mask"]["color_name"] == "red"
