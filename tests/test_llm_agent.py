"""Tests for universal LLM adapter, AgenticGraphGenerator refine loop, Qdrant cache & edit_with_llm."""

from __future__ import annotations

import numpy as np

from graphaxis.engine.router import GraphAxisEngine
from graphaxis.llm import AgenticGraphGenerator, LLMClient, LLMConfig
from graphaxis.memory import GraphMemoryStore


def test_agentic_generator_refines_low_contrast_and_caches_in_qdrant() -> None:
    calls: list[str] = []

    def fake_llm(messages: list[dict[str, str]]) -> str:
        user = messages[-1]["content"]
        calls.append(user)
        # First pass intentionally returns low-contrast headline
        if len(calls) == 1:
            return """```gax
META title="Promo" width=512 height=512 style=swiss_vector background=#0f172a
N bg z=0.0 type=bg_grad fill=#0f172a fill2=#1e293b angle=-90
N card z=0.2 type=sdf_rbox tx=0.0 ty=0.0 w=1.2 h=0.8 corner=0.08 fill=#0f172a
N headline z=0.5 type=text tx=0.0 ty=0.0 content="SALE" size=0.18 bold=true color=#1e293b
```"""
        # Refinement patch fixes headline contrast
        if "LOW_CONTRAST" in user:
            return "SET headline color=#f8fafc"
        # Cache-hit follow-up returns tiny patch
        return "SET headline content=\"LAUNCH\""

    store = GraphMemoryStore(path=":memory:")
    gen = AgenticGraphGenerator(
        LLMClient(LLMConfig(provider="mock", model="mock-v1"), mock_fn=fake_llm),
        engine=GraphAxisEngine(device="cpu"),
        memory_store=store,
    )

    out1 = gen.generate("vertical launch promo banner", experts=["marketing_ui:1.0"], width=256, height=256, max_refine_rounds=2)
    assert out1.verdict.passed is True
    assert out1.indexed_in_memory is True
    assert out1.cache_hit is False
    assert len(out1.history) >= 2
    assert store.count() == 1

    # Second identical prompt should hit Qdrant cache!
    out2 = gen.generate("vertical launch promo banner", experts=["marketing_ui:1.0"], width=256, height=256)
    assert out2.cache_hit is True
    assert out2.verdict.passed is True
    store.close()


def test_edit_with_llm_non_destructive() -> None:
    photo = np.full((128, 128, 4), (30, 40, 65, 255), dtype=np.uint8)
    photo[40:88, 40:88, :3] = (40, 140, 235)

    def fake_edit_llm(_messages: list[dict[str, str]]) -> str:
        return '```json\n[{"op":"recolor","position":"center","color":"#ec4899","strength":1.0,"feather_px":0.0}]\n```'

    gen = AgenticGraphGenerator(
        LLMClient(LLMConfig(provider="mock", model="mock-edit"), mock_fn=fake_edit_llm),
        engine=GraphAxisEngine(device="cpu"),
    )
    ed = gen.edit_with_llm(photo, "recolor the center box pink", n_regions=6)
    assert ed.untouched_preserved_ratio == 1.0
    assert ed.rgba.shape == photo.shape
