"""Tests for Phase 3 Expert Packs (.gpack), weighted stacking, macros, and create-expert."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import GraphAxisEngine
from graphaxis.experts import (
    ExpertRegistry,
    apply_style_dna,
    create_expert_from_images,
    expand_macro,
    stack_experts,
)
from graphaxis.ir.parser import parse_gax
from graphaxis.memory import GraphMemoryStore
from graphaxis.understand import DualVerifier


def test_all_builtin_experts_load_and_exemplars_verify() -> None:
    reg = ExpertRegistry()
    experts = reg.list_experts()
    ids = {e.manifest.id for e in experts}
    assert {
        "marketing_ui",
        "tech_diagrams",
        "illustration_landscape",
        "pixel_art",
        "photo_editor",
    }.issubset(ids)

    engine = GraphAxisEngine(device="cpu")
    verifier = DualVerifier()
    for exp in experts:
        assert len(exp.exemplars) >= 1, f"{exp.manifest.id} missing exemplars"
        for ex_id, gax in exp.exemplars.items():
            sc = parse_gax(gax)
            res = engine.render(sc)
            ver = verifier.verify(res)
            assert ver.passed, f"{exp.manifest.id}/{ex_id} failed verification: {ver.issues}"


def test_stack_experts_macro_expansion_and_qdrant_context() -> None:
    reg = ExpertRegistry()
    stacked = stack_experts(["marketing_ui:1.0", "illustration_landscape:0.5"], reg)
    # Strictest rules win
    assert stacked.verification.min_contrast_ratio == 4.5
    assert stacked.verification.min_entropy == 1.2
    assert stacked.verification.max_occluded_ratio == 0.25
    assert "glass_card" in stacked.macros

    expanded = expand_macro(
        stacked.macros["glass_card"],
        {"id": "my_card", "tx": 0.0, "ty": 0.0, "w": 1.1, "h": 1.2, "fill": "#0f172a", "fill2": "#162447"},
    )
    assert "my_card" in expanded and "{{" not in expanded

    styled = apply_style_dna(parse_gax(DEMO_SCENES["04_pixel_sprite"]), stacked.style_dna)
    assert styled.meta.style == "swiss_vector"

    store = GraphMemoryStore(path=":memory:")
    eng = GraphAxisEngine(device="cpu")
    for exp in reg.list_experts():
        for eref in exp.manifest.exemplars:
            sc = parse_gax(exp.exemplars[eref.id])
            store.index_scene(
                sc,
                point_id=f"{exp.manifest.id}:{eref.id}",
                prompt=" ".join(eref.tags),
                tags=eref.tags,
                expert_id=exp.manifest.id,
                verified=True,
                rgba=eng.render(sc, width=128, height=128).rgba,
            )
    ctx = stacked.build_llm_context("sunset launch poster", memory_store=store, max_exemplars=2)
    assert "EXPERT STACK" in ctx
    assert "RAG EXEMPLAR" in ctx
    store.close()


def test_create_expert_from_images(tmp_path: Path) -> None:
    eng = GraphAxisEngine(device="cpu")
    ref_dir = tmp_path / "refs"
    ref_dir.mkdir()
    p1 = ref_dir / "sunset.png"
    p2 = ref_dir / "sculpture.png"
    Image.fromarray(eng.render(DEMO_SCENES["01_cyber_sunset"], width=192, height=192).rgba).save(p1)
    Image.fromarray(eng.render(DEMO_SCENES["05_sdf_sculpture"], width=192, height=192).rgba).save(p2)

    store = GraphMemoryStore(path=":memory:")
    pack_dir = tmp_path / "my_pack"
    loaded = create_expert_from_images(
        "custom_demo",
        "Custom Demo Style",
        [p1, p2],
        pack_dir,
        mode="hybrid",
        n_primitives=24,
        device="cpu",
        memory_store=store,
    )
    assert loaded.manifest.id == "custom_demo"
    assert len(loaded.exemplars) == 2
    assert (pack_dir / "expert.yaml").exists()
    assert store.count() == 2

    reg = ExpertRegistry(extra_dirs=[pack_dir])
    assert reg.get("custom_demo").manifest.name == "Custom Demo Style"
    store.close()
