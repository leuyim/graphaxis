"""Tests for stdio JSON-RPC 2.0 MCP Server."""

from __future__ import annotations

import base64
import io
import json

import numpy as np
from PIL import Image

from graphaxis.demos import DEMO_SCENES
from graphaxis.mcp import GraphAxisMCPServer


def _b64_png() -> str:
    arr = np.full((96, 96, 4), (20, 35, 60, 255), dtype=np.uint8)
    arr[28:68, 28:68, :3] = (40, 150, 235)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def test_mcp_protocol_and_all_tools() -> None:
    srv = GraphAxisMCPServer(device="cpu", memory_path=":memory:")

    init = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert init is not None and init["result"]["serverInfo"]["name"] == "graphaxis-mcp"
    assert srv.handle_request({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None
    assert srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"] == {}

    tools = srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/list"})["result"]["tools"]
    names = {t["name"] for t in tools}
    assert {
        "render_graph",
        "patch_graph",
        "understand_image",
        "img2graph",
        "edit_image",
        "list_and_stack_experts",
        "svg_to_gax",
        "fit_2dgs",
        "search_visual_atoms",
        "refine_scene",
        "render_mesh3d",
        "compose_2dgs",
        "render_reality_module",
    } == names
    assert srv.handle_request({"jsonrpc": "2.0", "id": 31, "method": "resources/list"})["result"] == {"resources": []}
    assert srv.handle_request({"jsonrpc": "2.0", "id": 32, "method": "resources/templates/list"})["result"] == {"resourceTemplates": []}
    assert srv.handle_request({"jsonrpc": "2.0", "id": 33, "method": "prompts/list"})["result"] == {"prompts": []}

    r_ren = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {"name": "render_graph", "arguments": {"gax": DEMO_SCENES["04_pixel_sprite"], "width": 128, "height": 128, "include_svg": True}},
        }
    )
    assert not r_ren["result"]["isError"]
    assert any(c["type"] == "image" for c in r_ren["result"]["content"])

    r_pat = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {"name": "patch_graph", "arguments": {"gax": DEMO_SCENES["04_pixel_sprite"], "patch": "MOVE body dy=0.05", "width": 96, "height": 96}},
        }
    )
    assert not r_pat["result"]["isError"]

    b64 = _b64_png()
    r_und = srv.handle_request(
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "understand_image", "arguments": {"image_b64": b64, "n_regions": 6}}}
    )
    assert json.loads(r_und["result"]["content"][0]["text"])["region_count"] >= 2

    r_i2g = srv.handle_request(
        {"jsonrpc": "2.0", "id": 7, "method": "tools/call", "params": {"name": "img2graph", "arguments": {"image_b64": b64, "mode": "hybrid", "n_primitives": 16}}}
    )
    assert not r_i2g["result"]["isError"]

    r_ed = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 8,
            "method": "tools/call",
            "params": {"name": "edit_image", "arguments": {"image_b64": b64, "ops": [{"op": "recolor", "position": "center", "color": "#ec4899"}]}},
        }
    )
    assert not r_ed["result"]["isError"]

    r_exp = srv.handle_request(
        {"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "list_and_stack_experts", "arguments": {"specs": ["marketing_ui:1.0"]}}}
    )
    assert "EXPERT STACK" in r_exp["result"]["content"][0]["text"]

    r_err = srv.handle_request(
        {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "nonexistent", "arguments": {}}}
    )
    assert r_err["error"]["code"] == -32601
