"""Comprehensive 10-cycle adversarial audit & regression test suite for GraphAxis v0.2.2."""

from __future__ import annotations

import base64
import io
import math
import threading
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from graphaxis import (
    DualVerifier,
    EditOp,
    ExpertRegistry,
    GraphAxisEngine,
    GraphMemoryStore,
    HybridImageEditor,
    LLMClient,
    LLMConfig,
    RefinementSession,
    SceneGraph,
    analyze_image,
    analyze_render,
    apply_patch,
    compute_mean_delta_e,
    compute_psnr,
    compute_ssim,
    create_expert_from_images,
    heal_scene,
    image_to_graph,
    parse_gax,
    segment_image,
    stack_experts,
)
from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import probe_devices
from graphaxis.engine.svg_export import export_svg
from graphaxis.ir.parser import scene_to_gax
from graphaxis.llm.adapter import validate_llm_base_url
from graphaxis.llm.agent import AgenticGraphGenerator
from graphaxis.mcp.server import GraphAxisMCPServer
from graphaxis.server.app import create_app


def _png_bytes(w: int = 96, h: int = 96, color: tuple[int, int, int, int] = (20, 80, 160, 255)) -> bytes:
    arr = np.full((h, w, 4), color, dtype=np.uint8)
    arr[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = (220, 100, 40, 255)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Cycle 1: Rust Core Math, Geometry, Color & Lighting Edge Cases
# ---------------------------------------------------------------------------
def test_cycle1_rust_core_extreme_geometry_and_color() -> None:
    eng = GraphAxisEngine(device="cpu")
    gax = """
    META title="Extreme" width=128 height=128 ambient=0.25 background="oklch(0.3 0.1 240)"
    M 0:rough=0.0,metal=2.0,elev=1.0,emissive=0.5,opacity=1.0,bevel=-1.0
    L 0:x=0.0,y=0.0,z=0.0,color="oklch(0.9 0.2 30)",intensity=2.0,radius=0.0,kind=directional
    N c0 z=0.1 type=sdf_circle r=0.0 fill="#fff" mat=0
    N e0 z=0.2 type=sdf_ellipse rx=0.0 ry=-0.2 fill="#38bdf8"
    N cap0 z=0.3 type=sdf_capsule ax=0.1 ay=0.1 bx=0.1 by=0.1 r=0.05 fill="#f43f5e"
    N star0 z=0.4 type=sdf_star r=0.2 inner=-0.5 points=2 fill="#fbbf24"
    N poly2 z=0.5 type=sdf_polygon points=[[0,0],[0.2,0.2]] fill="#a855f7"
    N bez0 z=0.6 type=bezier ax=0 ay=0 bx=0 by=0 cx=0 cy=0 width=0.03 fill="#10b981"
    N g0 z=0.7 type=gaussian2d sx=0.0 sy=0.0 rot_deg=45 amplitude=1.0 fill="#ffffff"
    N nf0 z=0.8 type=noise_field freq=0.0 octaves=20.0 mode=ripple threshold=0.4 scale_alpha=0.5
    N zero_s z=0.9 type=sdf_box w=0.3 h=0.3 sx=0.0 sy=0.0 fill="#ef4444"
    """
    res = eng.render(gax, width=64, height=64)
    assert res.rgba.shape == (64, 64, 4)
    assert np.all(np.isfinite(res.depth))
    assert any("degenerate" in w.lower() or "zero-scale" in w.lower() for w in res.warnings)

    # Extreme aspect ratios
    for w, h in ((16, 256), (256, 16)):
        r_ext = eng.render(DEMO_SCENES["01_cyber_sunset"], width=w, height=h)
        assert r_ext.rgba.shape == (h, w, 4)
        assert np.all(np.isfinite(r_ext.depth))

    # Non-finite material/light values rejected cleanly
    with pytest.raises(ValueError, match="Non-finite"):
        SceneGraph.model_validate(
            {"meta": {"width": 64, "height": 64}, "materials": [{"roughness": float("nan")}], "nodes": []}
        )


# ---------------------------------------------------------------------------
# Cycle 2: GPU Buffer Eviction, Empty Scenes & Concurrent CPU/GPU
# ---------------------------------------------------------------------------
def test_cycle2_gpu_bucket_eviction_and_empty_scene() -> None:
    has_gpu = bool(probe_devices().get("gpus"))
    dev = "gpu" if has_gpu else "cpu"
    eng = GraphAxisEngine(device=dev)

    # Empty 0-node scene on GPU/CPU
    empty = eng.render('META title="Empty" width=64 height=64 background=#112233\n')
    assert empty.rgba.shape == (64, 64, 4)
    assert empty.audit.nodes_total == 0

    # Cycle across 6 resolutions (>4 bucket limit) to exercise cache eviction
    for w, h in ((64, 64), (96, 64), (128, 128), (160, 120), (192, 128), (256, 256)):
        r = eng.render(DEMO_SCENES["05_sdf_sculpture"], width=w, height=h)
        assert r.rgba.shape == (h, w, 4)
        assert np.all(np.isfinite(r.depth))

    # Concurrent CPU renders with different thread counts must not deadlock or serialize wrongly
    errs: list[Exception] = []

    def cpu_job(tcount: int) -> None:
        try:
            e = GraphAxisEngine(device="cpu", threads=tcount)
            r = e.render(DEMO_SCENES["01_cyber_sunset"], width=64, height=64)
            assert r.rgba.shape == (64, 64, 4)
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=cpu_job, args=(n,)) for n in (1, 2, 3, 4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errs == []


# ---------------------------------------------------------------------------
# Cycle 3: Lossless .gax Round-Trip, Patch Integrity & Fuzzing
# ---------------------------------------------------------------------------
def test_cycle3_lossless_gax_round_trip_and_patch_integrity() -> None:
    original_gax = """
    META title="Quote \\"Test\\" & Amp" width=256 height=256 style=swiss_vector seed=99 ambient=0.4 background=#0f172a
    P 0:#38bdf8 1:#f43f5e
    M 0:rough=0.25,metal=0.8,elev=0.6,emissive=0.1,opacity=0.95,bevel=0.05
    L 0:x=0.3,y=0.6,z=0.9,color=#fff7ed,intensity=1.2,radius=1.5,kind=point
    N base z=0.1 type=sdf_rbox tx=-0.2 ty=0.1 rot=15 sx=1.1 sy=0.9 fill=0 fill2=1 angle=45 mat=0 softness=0.012 label="Base \\"Card\\"" visible=1.0
    N cut z=0.2 type=sdf_circle r=0.12 tx=0.0 ty=0.0 fill=#ffffff csg=subtract csg_target=base csg_k=0.05 mirror_x=true repeat_x=0.8
    N sub z=0.3 type=sdf_circle r=0.08 parent=base below=base gap=0.06 fill=1 polar_r=0.2 polar_theta_deg=30
    N gauss z=0.4 type=gaussian2d sx=0.3 sy=0.2 t_sx=1.2 t_sy=0.8 rot_deg=20 amplitude=0.7 fill=#22d3ee
    N hid z=0.5 type=sdf_box w=0.2 h=0.2 visible=0.0 fill=#000000
    """
    sc1 = parse_gax(original_gax)
    dumped = scene_to_gax(sc1)
    sc2 = parse_gax(dumped)

    assert sc2.meta.title == sc1.meta.title
    assert sc2.meta.style == "swiss_vector"
    assert len(sc2.nodes) == len(sc1.nodes)
    n_base = {n.id: n for n in sc2.nodes}["base"]
    n_cut = {n.id: n for n in sc2.nodes}["cut"]
    n_sub = {n.id: n for n in sc2.nodes}["sub"]
    n_gauss = {n.id: n for n in sc2.nodes}["gauss"]
    n_hid = {n.id: n for n in sc2.nodes}["hid"]

    assert n_base.softness == pytest.approx(0.012)
    assert n_base.label == 'Base "Card"'
    assert n_cut.csg is not None and n_cut.csg.op == "subtract" and n_cut.csg.target == "base"
    assert n_cut.csg.mirror_x is True and n_cut.csg.repeat_x == pytest.approx(0.8)
    assert n_sub.parent == "base" and n_sub.layout is not None and n_sub.layout.relation == "below"
    assert n_sub.transform.polar_r == pytest.approx(0.2) and n_sub.transform.polar_theta_deg == pytest.approx(30.0)
    assert n_gauss.transform.sx == pytest.approx(1.2) and n_gauss.params["sx"] == pytest.approx(0.3)
    assert n_hid.visible == 0.0

    # DEL cleans up parent, layout, and CSG references cleanly
    patched = apply_patch(sc2, "DEL base")
    ids = {n.id: n for n in patched.nodes}
    assert "base" not in ids
    assert ids["sub"].parent is None
    assert ids["sub"].layout is None
    assert ids["cut"].csg is not None and ids["cut"].csg.target is None and ids["cut"].csg.op == "none"

    # SET parent cycle is rejected cleanly
    with pytest.raises(ValueError, match="Cycle"):
        apply_patch(sc2, "SET base parent=sub")


# ---------------------------------------------------------------------------
# Cycle 4: NumPy Parity, Text Edge Cases & SVG Security/XML Well-Formedness
# ---------------------------------------------------------------------------
def test_cycle4_svg_xss_control_chars_and_text_edge_cases() -> None:
    sc = SceneGraph.model_validate(
        {
            "meta": {"title": "XSS\x00Test", "width": 256, "height": 256},
            "nodes": [
                {"id": "bg", "type": "bg_grad", "z": 0.0, "fill": "#0b1020", "fill2": "#1e293b"},
                {"id": 'evil"<script>', "type": "sdf_star", "z": 0.2, "fill": "#38bdf8", "params": {"r": 0.3, "inner": 0.45, "points": 5}},
                {"id": "txt", "type": "text", "z": 0.9, "fill": "#f8fafc", "params": {"content": "<script>alert(1)</script> & \"hi\"\x07\nline2", "size": -1.0, "align": "bogus"}},
            ],
        }
    )
    svg = export_svg(sc, 256, 256)
    assert "<script>" not in svg
    assert "\x00" not in svg and "\x07" not in svg
    root = ET.fromstring(svg)
    assert root.tag.endswith("svg")

    eng = GraphAxisEngine(device="cpu")
    res = eng.render(sc, width=128, height=128, include_svg=True)
    assert res.rgba.shape == (128, 128, 4)
    assert res.svg is not None
    ET.fromstring(res.svg)


# ---------------------------------------------------------------------------
# Cycle 5: img2graph & Metrics Edge Cases (solid, grayscale, transparent, tiny)
# ---------------------------------------------------------------------------
def test_cycle5_img2graph_and_metrics_edge_cases() -> None:
    solid = np.full((32, 32, 4), (42, 120, 200, 255), dtype=np.uint8)
    gray2d = np.full((32, 32), 128, dtype=np.uint8)
    transparent = np.zeros((32, 32, 4), dtype=np.uint8)
    tiny = np.random.default_rng(7).integers(0, 255, size=(16, 16, 3), dtype=np.uint8)

    assert math.isfinite(compute_ssim(solid, solid)) and compute_ssim(solid, solid) == pytest.approx(1.0)
    assert math.isfinite(compute_ssim(gray2d, gray2d))
    assert math.isfinite(compute_psnr(solid, transparent))
    assert math.isfinite(compute_mean_delta_e(solid, transparent))

    seg_g = segment_image(gray2d, n_regions=9999)
    assert len(seg_g.regions) >= 1
    dec_solid = image_to_graph(solid, mode="hybrid", n_primitives=8, width=64, height=64, verify=True, device="cpu")
    assert dec_solid.ssim is not None and math.isfinite(dec_solid.ssim)
    dec_tiny = image_to_graph(tiny, mode="gaussians", n_primitives=4, width=32, height=32, verify=True, device="cpu")
    assert dec_tiny.preview_rgba is not None and dec_tiny.preview_rgba.shape == (32, 32, 4)


# ---------------------------------------------------------------------------
# Cycle 6: Hybrid Editor EditOp.from_dict & Inpaint Edge Cases
# ---------------------------------------------------------------------------
def test_cycle6_editor_from_dict_and_edge_cases() -> None:
    # Unknown kwargs are ignored cleanly; bad op raises ValueError
    op = EditOp.from_dict({"op": "recolor", "position": "center", "color": "#22c55e", "unexpected_llm_key": 123})
    assert op.op == "recolor" and op.color == "#22c55e"
    with pytest.raises(ValueError):
        EditOp.from_dict({"op": "rm_rf_root"})
    with pytest.raises(ValueError):
        EditOp.from_dict({"op": "warp", "scale": "not_a_float"})

    gray = np.full((64, 64), 140, dtype=np.uint8)
    gray[20:44, 20:44] = 220
    ed = HybridImageEditor(gray, n_regions=8)
    res = ed.apply([op, EditOp(op="warp", position="center", dx=5.0, scale=0.0)], device="cpu")
    assert res.rgba.shape == (64, 64, 4)
    assert res.untouched_preserved_ratio == 1.0
    assert any("clamped" in w for w in res.warnings)

    # 100%-masked inpaint and 0%-masked inpaint do not crash or NaN
    from graphaxis.edit.inpaint import inpaint_harmonic_patch

    all_mask = np.ones((32, 32), dtype=bool)
    no_mask = np.zeros((32, 32), dtype=bool)
    sample = np.full((32, 32, 4), (50, 90, 130, 255), dtype=np.uint8)
    assert np.array_equal(inpaint_harmonic_patch(sample, no_mask), sample)
    assert inpaint_harmonic_patch(sample, all_mask).shape == sample.shape


# ---------------------------------------------------------------------------
# Cycle 7: Spatial Understanding & RefinementSession Rollback
# ---------------------------------------------------------------------------
def test_cycle7_understand_grayscale_and_refinement_rollback() -> None:
    gray = np.full((64, 64), 80, dtype=np.uint8)
    info = analyze_image(gray, n_regions=6)
    assert info["region_count"] >= 1

    eng = GraphAxisEngine(device="cpu")
    sc = parse_gax(DEMO_SCENES["01_cyber_sunset"])
    session = RefinementSession(eng, sc, style="unknown_custom_style", width=64, height=64)
    s1 = session.propose_patch("NOT_A_VALID_VERB foo bar")
    assert s1.rolled_back is True and not s1.accepted
    best_sc, best_res, best_ver, hist = session.finalize()
    assert len(best_sc.nodes) == len(sc.nodes)
    assert best_res.rgba.shape == (64, 64, 4)
    assert best_ver.style_profile == "unknown_custom_style"
    assert len(hist) == 2


# ---------------------------------------------------------------------------
# Cycle 8: Expert Creator Path Sanitization, Duplicate Merging & Qdrant Guards
# ---------------------------------------------------------------------------
def test_cycle8_expert_security_stacking_and_qdrant(tmp_path: Path) -> None:
    img_path = tmp_path / "weird name!!..png"
    img_path.write_bytes(_png_bytes(64, 64))

    with pytest.raises(ValueError, match="Invalid expert_id"):
        create_expert_from_images("../../evil", "Evil", [img_path], tmp_path / "bad_exp", device="cpu")

    exp = create_expert_from_images("clean_exp_1", "Clean", [img_path], tmp_path / "good_exp", n_primitives=6, device="cpu")
    assert exp.manifest.id == "clean_exp_1"
    assert all("/" not in k and ".." not in k for k in exp.exemplars.keys())

    reg = ExpertRegistry(extra_dirs=[tmp_path / "good_exp"])
    stacked = stack_experts(["clean_exp_1:0.3", "clean_exp_1:0.7"], registry=reg)
    assert len(stacked.entries) == 1
    assert stacked.entries[0].weight == pytest.approx(1.0)

    with pytest.raises(ValueError, match=">= 0"):
        stack_experts(["clean_exp_1:-1.0"], registry=reg)

    store = GraphMemoryStore(path=":memory:")
    with pytest.raises(ValueError, match="vector_name"):
        store.search([0.0] * 32, vector_name="bogus")
    store.close()


# ---------------------------------------------------------------------------
# Cycle 9: SSRF Bypass Guards & LLM Unknown EditOp Key Safety
# ---------------------------------------------------------------------------
def test_cycle9_ssrf_guards_and_llm_edit_resilience(monkeypatch: pytest.MonkeyPatch) -> None:
    for bad in (
        "http://169.254.169.254/latest",
        "http://[::ffff:169.254.169.254]/v1",
        "http://2852039166/v1",       # 169.254.169.254 decimal
        "http://0xa9fea9fe/v1",       # 169.254.169.254 hex
        "http://100.100.100.200/v1",
        "http://user:pass@example.com/v1",
        "file:///etc/passwd",
    ):
        with pytest.raises(ValueError):
            validate_llm_base_url(bad)

    monkeypatch.setenv("GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS", "1")
    for priv in ("http://127.0.0.1:11434/v1", "http://[::1]:11434/v1", "http://0.0.0.0:11434/v1", "http://2130706433/v1", "http://localhost./v1"):
        with pytest.raises(ValueError):
            validate_llm_base_url(priv)

    # Agent edit_with_llm handles extra unexpected keys gracefully via EditOp.from_dict
    def mock_llm(_msgs):
        return '[{"op":"recolor","position":"center","color":"#10b981","extra_hallucinated":true},{"op":"invalid_op"}]'

    eng = GraphAxisEngine(device="cpu")
    agent = AgenticGraphGenerator(LLMClient(LLMConfig(provider="mock"), mock_fn=mock_llm), engine=eng)
    img = np.asarray(Image.open(io.BytesIO(_png_bytes(64, 64))).convert("RGBA"))
    ed = agent.edit_with_llm(img, "turn center green", n_regions=8)
    assert ed.untouched_preserved_ratio == 1.0


# ---------------------------------------------------------------------------
# Cycle 10: FastAPI OpenAI `n>1`, EditOp.from_dict, MCP `id: 0` & Validation
# ---------------------------------------------------------------------------
def test_cycle10_api_n_variants_and_mcp_strict_validation() -> None:
    app = create_app(device="cpu", memory_path=":memory:")
    with TestClient(app) as client:
        r_gen = client.post(
            "/v1/images/generations",
            json={"demo": "01_cyber_sunset", "size": "64x64", "n": 3},
        )
        assert r_gen.status_code == 200
        body = r_gen.json()
        assert len(body["data"]) == 3

        # Unknown EditOp key succeeds cleanly (filtered) instead of HTTP 500
        r_edit = client.post(
            "/v1/images/edits",
            files={"image": ("t.png", _png_bytes(64, 64), "image/png")},
            data={"ops_json": '[{"op":"recolor","position":"center","color":"#38bdf8","extra_ok":1}]', "n_regions": "8"},
        )
        assert r_edit.status_code == 200

        # Invalid op returns clean 400
        r_bad = client.post(
            "/v1/images/edits",
            files={"image": ("t.png", _png_bytes(64, 64), "image/png")},
            data={"ops_json": '[{"op":"destroy"}]'},
        )
        assert r_bad.status_code == 400

    srv = GraphAxisMCPServer(device="cpu", memory_path=":memory:")
    # Falsy int id=0 MUST return a response, not be treated as a notification
    r_id0 = srv.handle_request({"jsonrpc": "2.0", "id": 0, "method": "ping"})
    assert r_id0 is not None and r_id0["id"] == 0 and "result" in r_id0

    # Non-dict params & arguments return -32602
    assert srv.handle_request({"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": []})["error"]["code"] == -32602
    assert srv.handle_request({"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "render_graph", "arguments": "bad"}})["error"]["code"] == -32602
    assert srv.handle_request({"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "render_graph", "arguments": {"gax": DEMO_SCENES["01_cyber_sunset"], "width": 99999}}})["error"]["code"] == -32602
