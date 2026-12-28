"""Tests for Phase 3 Qdrant Visual Graph-RAG store, Named Vectors, and anti-poisoning gates."""

from __future__ import annotations

from pathlib import Path

import pytest

from graphaxis.demos import DEMO_SCENES
from graphaxis.ir.parser import parse_gax
from graphaxis.memory import GraphMemoryStore, compute_structural_vector, compute_text_vector


def test_qdrant_memory_bilingual_named_vectors_and_gates() -> None:
    store = GraphMemoryStore(path=":memory:")
    assert store.backend_mode == "qdrant-memory"

    sunset = parse_gax(DEMO_SCENES["01_cyber_sunset"])
    poster = parse_gax(DEMO_SCENES["02_marketing_poster"])

    # Anti-poisoning gate: unverified graph must be rejected
    assert not store.index_scene(
        poster,
        point_id="bad:unverified",
        prompt="bad poster",
        verified=False,
    )
    assert store.count() == 0

    assert store.index_scene(
        sunset,
        point_id="landscape:sunset",
        prompt="sunset over mountains with water reflection",
        tags=["sunset", "mountains", "atardecer", "landscape"],
        expert_id="illustration_landscape",
        verified=True,
    )
    assert store.index_scene(
        poster,
        point_id="marketing:poster",
        prompt="vertical launch marketing poster card cta",
        tags=["marketing", "poster", "cartel"],
        expert_id="marketing_ui",
        verified=True,
    )
    assert store.count() == 2

    # Bilingual semantic query (Spanish -> finds English-indexed sunset!)
    hits_es = store.search_by_prompt("atardecer sobre montañas", limit=2, min_score=0.30)
    assert len(hits_es) >= 1
    assert hits_es[0].point_id == "landscape:sunset"

    # Strict anti-FP cutoff: unrelated query returns empty list
    hits_none = store.search_by_prompt("receta de pasta italiana", limit=2, min_score=0.75)
    assert hits_none == []

    # Structural vector lookup finds identical scene with score ~1.0
    hits_struct = store.search_similar_structure(sunset, limit=1, min_score=0.95)
    assert len(hits_struct) == 1
    assert hits_struct[0].point_id == "landscape:sunset"
    assert hits_struct[0].score > 0.99

    store.close()


def test_qdrant_embedded_disk_persistence(tmp_path: Path) -> None:
    db_dir = tmp_path / "qdrant_db"
    s1 = GraphMemoryStore(path=db_dir)
    assert s1.backend_mode == "qdrant-embedded"
    sprite = parse_gax(DEMO_SCENES["04_pixel_sprite"])
    assert s1.index_scene(sprite, point_id="pixel:bot", prompt="symmetric pixel robot sprite", verified=True)
    s1.close()

    s2 = GraphMemoryStore(path=db_dir)
    assert s2.count() == 1
    hit = s2.cache_lookup("symmetric pixel robot sprite", min_score=0.90)
    assert hit is not None and hit.point_id == "pixel:bot"
    s2.close()


def test_unreachable_qdrant_server_falls_back_gracefully() -> None:
    with pytest.warns(RuntimeWarning, match="unreachable"):
        store = GraphMemoryStore(url="http://127.0.0.1:19999", path=":memory:")
    assert store.backend_mode in ("qdrant-memory", "stateless")
    assert len(store.init_warnings) >= 1
    store.close()


def test_offline_vector_dimensions_and_normalization() -> None:
    scene = parse_gax(DEMO_SCENES["03_tech_diagram"])
    sv = compute_structural_vector(scene)
    tv = compute_text_vector("diagrama de arquitectura pipeline")
    assert len(sv) == 32
    assert len(tv) == 64
    assert abs(sum(x * x for x in sv) - 1.0) < 1e-3
    assert abs(sum(x * x for x in tv) - 1.0) < 1e-3
