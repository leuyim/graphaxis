"""Tests for GraphAxis v1.4.0: D->C->B->A Photo-Realism Cascade, LoRAs & arcos_queretaro Reality Module."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import graphaxis
from graphaxis import (
    LoraAdapter,
    MeshCamera,
    MeshMaterial,
    ParametricMesh3DPlugin,
    PhotoRealismCascade,
    RealityModule,
    RealityModuleRegistry,
    RefinerConfig,
    UniversalPhotoRefiner,
    VisualAtomStore,
    generate_arcos_queretaro_glb,
    generate_eiffel_tower_glb,
)
from graphaxis.mcp.server import TOOL_SCHEMAS, GraphAxisMCPServer
from graphaxis.plugins.refiner import _apply_lora_prompt
from graphaxis.server.app import create_app


def test_version_and_builtin_arcos_queretaro():
    assert graphaxis.__version__ == "1.6.0"
    reg = RealityModuleRegistry()
    mods = reg.list_modules()
    ids = {m.module_id for m in mods}
    assert {"arcos_queretaro", "eiffel_tower"}.issubset(ids)
    arcos = reg.get("arcos_queretaro")
    assert arcos is not None
    assert arcos.summary()["capabilities"]["has_mesh3d"] is True
    assert arcos.summary()["capabilities"]["has_gax"] is True
    assert arcos.summary()["capabilities"]["has_loras"] is True

    hits = reg.search("queretaro aqueduct")
    assert len(hits) >= 1 and hits[0].module_id == "arcos_queretaro"

    glb = generate_arcos_queretaro_glb()
    assert glb[:4] == b"glTF"
    assert 10_000 < len(glb) < 1_000_000


def test_builtin_eiffel_tower_module_and_cascade():
    reg = RealityModuleRegistry()
    eiffel = reg.get("eiffel_tower")
    assert eiffel is not None
    hits = reg.search("paris eiffel")
    assert len(hits) >= 1 and hits[0].module_id == "eiffel_tower"
    glb = generate_eiffel_tower_glb()
    assert glb[:4] == b"glTF"
    assert 50_000 < len(glb) < 1_500_000

    # Path A zero-VRAM renders across golden_hour and blue_hour
    cascade = PhotoRealismCascade()
    r_gh = cascade.render(module_id="eiffel_tower", preset="golden_hour", width=160, height=200, quality="ultra_fast")
    r_bh = cascade.render(module_id="eiffel_tower", preset="blue_hour", width=160, height=200, quality="ultra_fast")
    assert r_gh.path_used == "A" and r_bh.path_used == "A"
    assert np.any(r_gh.masks == 1)
    assert not np.array_equal(r_gh.rgba, r_bh.rgba)

    # Path D with mock refiner verifies LoRA trigger injection
    seen_prompt: dict[str, str] = {}

    def mock_ref(*, prompt, rgba, **_kw):
        seen_prompt["p"] = prompt
        return rgba

    res_d = PhotoRealismCascade(
        refiner=UniversalPhotoRefiner(RefinerConfig(provider="custom"), custom_fn=mock_ref)
    ).render(module_id="eiffel_tower", preset="golden_hour", width=160, height=200, quality="ultra_fast")
    assert res_d.path_used == "D"
    assert "eiffel_tower_paris_v1" in res_d.loras_applied
    assert "wrought iron lattice" in seen_prompt["p"].lower()


def test_parametric_mesh3d_plugin_contract_and_new_skies():
    glb = generate_arcos_queretaro_glb(n_arches=3)
    plugin = ParametricMesh3DPlugin(
        mesh_bytes=glb,
        camera=MeshCamera(pos=[0.9, 0.35, 1.3], look_at=[0.0, 0.25, 0.0], rot_y_deg=-18.0),
        material=MeshMaterial(sky="golden_hour", sss=0.2, surface_detail=0.7, reflections=False),
    )
    out = plugin.render_3d({}, width=160, height=120)
    assert set(out.keys()) == {"rgba", "depth", "normals", "masks"}
    assert out["rgba"].shape == (120, 160, 4)
    assert np.any(out["masks"] == 1)


def test_lora_adapter_owasp_and_formatting():
    la = LoraAdapter(name="arcos_cantera_v1", weight=0.75, trigger="pink cantera stone")
    p_a1111 = _apply_lora_prompt("architectural photo", [la], include_a1111_tags=True)
    assert "pink cantera stone" in p_a1111
    assert "<lora:arcos_cantera_v1:0.75>" in p_a1111
    # Deduplicated trigger
    p_dup = _apply_lora_prompt("pink cantera stone arches", [la], include_a1111_tags=False)
    assert p_dup.lower().count("pink cantera stone") == 1

    for bad in ("../evil", "a<script>", "bad\nname", "a/b", ""):
        with pytest.raises(ValueError):
            LoraAdapter(name=bad)


def test_cascade_d_to_a_and_reuse_no_error():
    seen: dict[str, object] = {}

    def mock_refiner(*, prompt, rgba, depth, normals, masks, edit_mask, strength):
        seen["prompt"] = prompt
        seen["depth_shape"] = depth.shape
        seen["normals_shape"] = normals.shape
        seen["masks_shape"] = masks.shape
        out = rgba.copy()
        out[:, :, 0] = np.clip(out[:, :, 0].astype(np.int16) + 12, 0, 255).astype(np.uint8)
        return out

    ref_ok = UniversalPhotoRefiner(RefinerConfig(provider="custom"), custom_fn=mock_refiner)
    cascade = PhotoRealismCascade(refiner=ref_ok)

    # Path D succeeds and receives aligned Depth + Normals + Masks + LoRA triggers
    res_d = cascade.render(
        module_id="arcos_queretaro",
        preset="golden_hour",
        width=160,
        height=120,
        quality="ultra_fast",
        overlay_title="Querétaro",
    )
    assert res_d.path_used == "D"
    assert res_d.refined_used is True
    assert "arcos_queretaro_cantera_v1" in res_d.loras_applied
    assert "pink cantera stone" in str(seen["prompt"]).lower()
    assert seen["depth_shape"] == (120, 160)
    assert seen["normals_shape"] == (120, 160, 3)

    # Path D fails -> C skipped -> B fails -> A succeeds (0 VRAM pure-Rust BVH PBR)
    def broken_refiner(**_kw):
        raise RuntimeError("GPU OOM")

    ref_bad = UniversalPhotoRefiner(RefinerConfig(provider="custom"), custom_fn=broken_refiner)
    cascade_fb = PhotoRealismCascade(refiner=ref_bad)
    res_a = cascade_fb.render(
        module_id="arcos_queretaro",
        preset="blue_hour",
        width=160,
        height=120,
        quality="ultra_fast",
    )
    assert res_a.path_used == "A"
    assert res_a.refined_used is False
    stages = {s.stage: s.status for s in res_a.fallback_chain}
    assert stages["D"] == "failed"
    assert stages["A"] == "succeeded"

    # allow_fallback=False raises cleanly
    with pytest.raises(RuntimeError):
        cascade_fb.render(
            module_id="arcos_queretaro",
            preferred_path="D",
            allow_fallback=False,
            width=96,
            height=96,
        )


def test_cascade_fallback_to_qdrant_path_c_and_path_b():
    img = np.full((64, 64, 4), (40, 80, 120, 255), dtype=np.uint8)
    img[16:48, 16:48] = (230, 130, 80, 255)
    with VisualAtomStore(path=":memory:", preload_builtins=False) as store:
        store.register_2dgs_image(
            "landmark/arcos_photo",
            img,
            name="arcos queretaro photo",
            tags=["arcos", "queretaro"],
            n_gaussians=96,
            steps=30,
            max_dim=64,
        )
        mod = RealityModule(
            module_id="arcos_qdrant_only",
            name="Arcos Qdrant",
            qdrant_atom_ids=["landmark/arcos_photo"],
        )
        cascade = PhotoRealismCascade(atom_store=store)
        res_c = cascade.render(module=mod, width=128, height=128)
        assert res_c.path_used == "C"
        assert res_c.refiner_provider == "qdrant-2dgs"

    # Path B succeeds when only .gax + working refiner exist
    def ok_ref(*, rgba, **_kw):
        return rgba

    cascade_b = PhotoRealismCascade(refiner=UniversalPhotoRefiner(RefinerConfig(provider="custom"), custom_fn=ok_ref))
    res_b = cascade_b.render(
        gax="META width=128 height=128\nN bg z=0 type=bg_grad fill=#112233 fill2=#334455\nN c z=1 type=sdf_circle r=0.4 fill=#f97316\n",
        width=128,
        height=128,
    )
    assert res_b.path_used == "B"
    assert res_b.refined_used is True


def test_registry_manifest_blocks_path_traversal(tmp_path: Path):
    evil_dir = tmp_path / "evil_mod"
    evil_dir.mkdir()
    (evil_dir / "module.yaml").write_text(
        "module_id: evil\nname: Evil\nmesh_path: ../../etc/passwd\n",
        encoding="utf-8",
    )
    reg = RealityModuleRegistry(preload_builtins=False, extra_dirs=[tmp_path])
    assert reg.get("evil") is None


def test_fastapi_and_mcp_reality_endpoints():
    app = create_app(device="cpu", api_key="reality-key-140")
    with TestClient(app) as client:
        assert client.get("/v1/reality/modules").status_code == 401
        hdr = {"Authorization": "Bearer reality-key-140"}
        lst = client.get("/v1/reality/modules", headers=hdr)
        assert lst.status_code == 200
        ids = [m["module_id"] for m in lst.json()["modules"]]
        assert "arcos_queretaro" in ids

        rnd = client.post(
            "/v1/reality/render",
            headers=hdr,
            json={
                "module_id": "arcos_queretaro",
                "preset": "golden_hour",
                "width": 160,
                "height": 120,
                "quality": "ultra_fast",
            },
        )
        assert rnd.status_code == 200
        body = rnd.json()
        assert body["path_used"] == "A"
        assert body["module_id"] == "arcos_queretaro"
        assert len(body["rgb_png_b64"]) > 200

    assert len(TOOL_SCHEMAS) == 13
    with GraphAxisMCPServer(device="cpu") as srv:
        r_list = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "render_reality_module", "arguments": {"action": "list"}},
            }
        )
        assert r_list is not None and r_list["result"]["isError"] is False
        r_ren = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "render_reality_module",
                    "arguments": {
                        "action": "render",
                        "module_id": "arcos_queretaro",
                        "width": 160,
                        "height": 120,
                        "quality": "ultra_fast",
                    },
                },
            }
        )
        assert r_ren is not None and r_ren["result"]["isError"] is False

        # v1.4.2: render_graph & patch_graph resolve atom_id directly
        r_atom_ren = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "render_graph",
                    "arguments": {"atom_id": "studio_3d/soccer_ball_3d", "width": 128, "height": 128, "quality": "ultra_fast"},
                },
            }
        )
        assert r_atom_ren is not None and r_atom_ren["result"]["isError"] is False
        r_atom_patch = srv.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "tools/call",
                "params": {
                    "name": "patch_graph",
                    "arguments": {
                        "atom_id": "studio_3d/soccer_ball_3d",
                        "patch": "SET ball fill=#dc2626",
                        "width": 128,
                        "height": 128,
                    },
                },
            }
        )
        assert r_atom_patch is not None and r_atom_patch["result"]["isError"] is False


def test_v142_fastapi_atom_id_resolution():
    app = create_app(device="cpu", api_key="atom-key-142")
    with TestClient(app) as client:
        hdr = {"Authorization": "Bearer atom-key-142"}
        r1 = client.post("/v1/graph/render", headers=hdr, json={"atom_id": "studio_3d/soccer_ball_3d", "width": 128, "height": 128, "quality": "ultra_fast"})
        assert r1.status_code == 200
        assert "mode=3d" in r1.json()["gax"].lower()
        r2 = client.post("/v1/graph/render", headers=hdr, json={"gax": "studio_3d/soccer_ball_3d", "width": 128, "height": 128, "quality": "ultra_fast"})
        assert r2.status_code == 200
        r3 = client.post("/v1/graph/patch", headers=hdr, json={"atom_id": "studio_3d/soccer_ball_3d", "patch": "SET ball fill=#dc2626", "width": 128, "height": 128})
        assert r3.status_code == 200


def test_v143_achromatic_recolor_roi_box_and_unknown_key_warning():
    from graphaxis import EditOp, HybridImageEditor

    # Build synthetic scene: dark shaded square inside ROI + identical dark shadow outside ROI + white stripe
    arr = np.full((96, 96, 4), (70, 120, 50, 255), dtype=np.uint8)
    # Dark shadow outside ROI (top-left) must remain 100% bit-identical
    arr[4:20, 4:20] = (12, 12, 14, 255)
    # Shaded black object inside ROI [0.25..0.75]
    yy, xx = np.mgrid[28:68, 28:68]
    grad = ((xx - 28) / 39.0 * 32.0).astype(np.uint8)
    arr[28:68, 28:68, 0] = 8 + grad
    arr[28:68, 28:68, 1] = 8 + grad
    arr[28:68, 28:68, 2] = 10 + grad
    arr[28:68, 28:68, 3] = 255
    # Bright white patch to verify white -> navy recolor
    white_arr = np.full((64, 64, 4), (245, 245, 245, 255), dtype=np.uint8)

    editor = HybridImageEditor(arr, n_regions=8)
    res_norm = editor.apply([
        EditOp.from_dict({
            "op": "recolor",
            "source_color": "#0c0c0c",
            "color": "#e30613",
            "tolerance": 0.25,
            "roi_box": [0.25, 0.25, 0.75, 0.75],
            "feather_px": 1.0,
            "foo_param": 123,
        })
    ])
    # 1. Unknown key warning surfaced cleanly
    assert any("foo_param" in w for w in res_norm.warnings)
    # 2. Black shaded patch became vibrant red with preserved internal shading variance
    patch = res_norm.rgba[28:68, 28:68, :3].astype(np.float32)
    assert patch[:, :, 0].mean() > 150.0, f"expected vibrant red, got mean={patch.mean(axis=(0,1))}"
    assert (patch[:, :, 0] - patch[:, :, 1]).mean() > 90.0
    assert patch[:, :, 0].std() > 10.0, f"expected preserved shading variance, got std={patch[:,:,0].std():.2f}"
    # 3. Dark shadow outside roi_box is 100% bit-identical
    assert np.array_equal(res_norm.rgba[4:20, 4:20, :3], arr[4:20, 4:20, :3])

    # 4. Pixel roi_box works identically
    res_px = editor.apply([
        EditOp.from_dict({
            "op": "recolor",
            "source_color": "#0c0c0c",
            "color": "#e30613",
            "tolerance": 0.25,
            "roi_box": [24, 24, 72, 72],
            "feather_px": 0.0,
        })
    ])
    assert np.array_equal(res_px.rgba[4:20, 4:20, :3], arr[4:20, 4:20, :3])
    assert res_px.rgba[48, 48, 0] > 150

    # 5. White -> navy recolor lowers lightness cleanly and boosts blue dominance
    w_res = HybridImageEditor(white_arr, n_regions=4).apply([
        EditOp.from_dict({"op": "recolor", "source_color": "#f5f5f5", "color": "#1d4ed8", "tolerance": 0.20, "feather_px": 0.0})
    ])
    px_navy = w_res.rgba[32, 32, :3].astype(np.int16)
    assert px_navy[2] > px_navy[0] + 60
    assert px_navy.mean() < 170
