"""Tests for secure svg2gax importer, SVG-to-Expert-Pack, API/MCP integration & IR benchmark."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from graphaxis import (
    GraphAxisEngine,
    GraphMemoryStore,
    compute_ssim,
    create_expert_from_svgs,
    svg_to_graph,
    svg_to_macro_gax,
)
from graphaxis.benchmarks import estimate_tokens, format_markdown_report, run_svg_vs_gax_benchmark
from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.svg_export import export_svg
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


_RICH_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200" width="200" height="200">
  <defs>
    <linearGradient id="bgGrad" x1="0" y1="0" x2="0" y2="100">
      <stop offset="0%" stop-color="#0f172a"/>
      <stop offset="100%" stop-color="#1e293b"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="200" height="200" rx="16" fill="url(#bgGrad)"/>
  <g transform="translate(100,100) rotate(10)">
    <circle cx="0" cy="-20" r="34" fill="#38bdf8"/>
    <ellipse cx="0" cy="30" rx="45" ry="18" fill="rgb(249, 115, 22)"/>
  </g>
  <line x1="20" y1="180" x2="180" y2="180" stroke="#22c55e" stroke-width="6"/>
  <polygon points="100,10 112,40 144,40 118,58 128,88 100,70 72,88 82,58 56,40 88,40" fill="gold"/>
  <polyline points="20,20 40,50 60,30" fill="none" stroke="white" stroke-width="3"/>
  <path d="M 30 140 Q 100 100 170 140" fill="none" stroke="cyan" stroke-width="4"/>
  <path d="M 60 155 C 80 135 120 135 140 155 H 150 V 165 Z" fill="#ec4899"/>
  <text x="100" y="190" font-size="18" font-weight="bold" text-anchor="middle" fill="#f8fafc">DIM</text>
</svg>"""


def test_svg2gax_all_primitives_gradients_transforms_and_render() -> None:
    imp = svg_to_graph(_RICH_SVG, width=256, height=256, title="RichIcon")
    assert imp.imported_nodes >= 8
    types = {n.type for n in imp.scene.nodes}
    assert {"sdf_rbox", "sdf_circle", "sdf_ellipse", "sdf_capsule", "sdf_polygon", "text"}.issubset(types)
    assert any(n.fill2 is not None for n in imp.scene.nodes)

    eng = GraphAxisEngine(device="cpu")
    res = eng.render(imp.scene, width=256, height=256)
    assert res.rgba.shape == (256, 256, 4)
    assert res.audit.image_entropy > 0.5


def test_svg2gax_roundtrip_from_exported_svg() -> None:
    eng = GraphAxisEngine(device="cpu")
    orig = eng.render(DEMO_SCENES["04_pixel_sprite"], width=128, height=128)
    svg = export_svg(orig.scene, 128, 128)
    imp = svg_to_graph(svg, width=128, height=128)
    re_ren = eng.render(imp.scene, width=128, height=128)
    ssim = compute_ssim(orig.rgba, re_ren.rgba)
    assert math.isfinite(ssim) and ssim > 0.35


def test_svg2gax_security_xxe_script_size_and_decimation() -> None:
    with pytest.raises(ValueError, match="DTD/ENTITY"):
        svg_to_graph('<!DOCTYPE svg [<!ENTITY xxe SYSTEM "file:///etc/passwd">]><svg>&xxe;</svg>')

    with pytest.raises(ValueError, match="maximum size"):
        svg_to_graph("<svg>" + (" " * (2 * 1024 * 1024 + 10)) + "</svg>")

    evil = '<svg viewBox="0 0 100 100"><script>alert(1)</script><foreignObject/><circle cx="50" cy="50" r="20" fill="#38bdf8"/></svg>'
    imp = svg_to_graph(evil)
    assert imp.imported_nodes == 1
    assert any("script" in w for w in imp.warnings)

    # Polygon with 60 vertices gets cleanly decimated to <= 32
    pts = " ".join(f"{50 + 30 * math.cos(2 * math.pi * k / 60):.1f},{50 + 30 * math.sin(2 * math.pi * k / 60):.1f}" for k in range(60))
    imp_poly = svg_to_graph(f'<svg viewBox="0 0 100 100"><polygon points="{pts}" fill="#f43f5e"/></svg>')
    assert len(imp_poly.scene.nodes[0].params["points"]) == 32


def test_svg_to_macro_and_create_expert_from_svgs(tmp_path: Path) -> None:
    icon_a = tmp_path / "rocket.svg"
    icon_b = tmp_path / "shield.svg"
    icon_a.write_text('<svg viewBox="0 0 64 64"><circle cx="32" cy="32" r="20" fill="#38bdf8"/></svg>', encoding="utf-8")
    icon_b.write_text('<svg viewBox="0 0 64 64"><rect x="12" y="12" width="40" height="40" rx="8" fill="#10b981"/></svg>', encoding="utf-8")

    macro = svg_to_macro_gax(icon_a.read_text(encoding="utf-8"), prefix="rocket")
    assert "{{id_prefix}}" in macro and "{{color}}" in macro

    store = GraphMemoryStore(path=":memory:")
    pack = create_expert_from_svgs("vec_icons", "Vector Icons", [icon_a, icon_b], tmp_path / "pack", memory_store=store)
    assert len(pack.exemplars) == 2 and len(pack.macros) == 2
    assert store.count() == 2
    store.close()


def test_svg2gax_api_and_mcp_endpoints() -> None:
    app = create_app(device="cpu", memory_path=":memory:")
    with TestClient(app) as client:
        r = client.post("/v1/graph/svg2gax", json={"svg": _RICH_SVG, "width": 128, "height": 128, "include_channels": True})
        assert r.status_code == 200
        body = r.json()
        assert body["imported_nodes"] >= 8
        assert body["rgb_png_b64"] and body["depth_png_b64"]

        r_bad = client.post("/v1/graph/svg2gax", json={"svg": "<!DOCTYPE svg><svg/>"})
        assert r_bad.status_code == 400

    srv = GraphAxisMCPServer(device="cpu", memory_path=":memory:")
    tools = srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]["tools"]
    assert any(t["name"] == "svg_to_gax" for t in tools)
    r_mcp = srv.handle_request(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "svg_to_gax", "arguments": {"svg": _RICH_SVG, "width": 64, "height": 64}},
        }
    )
    assert r_mcp["result"]["isError"] is False
    assert any(c["type"] == "image" for c in r_mcp["result"]["content"])


def test_svg_vs_gax_benchmark_runs_and_formats() -> None:
    assert estimate_tokens("META width=512") > 0
    rep = run_svg_vs_gax_benchmark()
    assert len(rep.scene_rows) == 5
    assert rep.patch_savings_pct > 50.0
    assert rep.graphaxis_fault_pass_rate > rep.xml_fault_pass_rate
    md = format_markdown_report(rep)
    assert "Raw SVG vs GraphAxis" in md and "Dim Works" in md
