"""Tests for GraphAxis v1.8.0: pure-Rust math embeddings, 1-bit BQ POPCNT, Rayon search & RemoteEmbedder."""

from __future__ import annotations

import time

import numpy as np

import graphaxis
from graphaxis import (
    HIGH_RES_SEMANTIC_DIM,
    HIGH_RES_STRUCTURAL_DIM,
    ExpertRegistry,
    GraphMemoryStore,
    RemoteEmbedder,
    VisualAtomStore,
    binary_quantize_vectors,
    compute_structural_vector,
    compute_text_vector,
    compute_text_vectors_batch,
    fast_cosine_search,
)
from graphaxis.demos import DEMO_SCENES
from graphaxis.ir.parser import parse_gax


def _cosine(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    aa = np.asarray(a, dtype=np.float32)
    bb = np.asarray(b, dtype=np.float32)
    return float(np.dot(aa, bb) / (np.linalg.norm(aa) * np.linalg.norm(bb)))


def test_diacritic_folding_and_bilingual_alignment() -> None:
    a = compute_text_vector("balón de fútbol 3D", dim=64)
    b = compute_text_vector("balon de futbol 3d", dim=64)
    assert _cosine(a, b) > 0.9999

    c = compute_text_vector("Arcos de Querétaro monumento", dim=HIGH_RES_SEMANTIC_DIM)
    d = compute_text_vector("arcos de queretaro monumento", dim=HIGH_RES_SEMANTIC_DIM)
    assert _cosine(c, d) > 0.9999

    es = compute_text_vector("atardecer sobre montañas con reflejo en agua", dim=64)
    en = compute_text_vector("sunset over mountains with water reflection", dim=64)
    bad = compute_text_vector("receta de pasta italiana", dim=64)
    assert _cosine(es, en) > 0.55
    assert _cosine(es, bad) < 0.35


def test_bilingual_atom_store_spanish_to_english_retrieval() -> None:
    with VisualAtomStore(path=":memory:", preload_builtins=True) as store:
        hits = store.search("balón de fútbol 3d", kind="gax_3d", limit=3)
        assert hits and hits[0]["atom_id"] == "studio_3d/soccer_ball_3d"


def test_3d_structural_vector_discrimination() -> None:
    reg = ExpertRegistry()
    soccer = parse_gax(reg.get("studio_3d").exemplars["soccer_ball_3d"])
    poster = parse_gax(DEMO_SCENES["02_marketing_poster"])

    s32 = compute_structural_vector(soccer, dim=32)
    p32 = compute_structural_vector(poster, dim=32)
    assert len(s32) == 32 and len(p32) == 32
    assert any(x > 0 for x in s32[:13]), "3D primitives must populate geometry family bins"
    assert _cosine(s32, p32) < 0.90

    s64 = compute_structural_vector(soccer, dim=HIGH_RES_STRUCTURAL_DIM)
    p64 = compute_structural_vector(poster, dim=HIGH_RES_STRUCTURAL_DIM)
    assert len(s64) == 64 and s64[54] > 0.0 and p64[54] == 0.0
    assert _cosine(s64, p64) < 0.85


def test_bq_popcnt_compression_and_5000_vec_search() -> None:
    rng = np.random.default_rng(7)
    n, dim = 5000, HIGH_RES_SEMANTIC_DIM
    mat = rng.standard_normal((n, dim)).astype(np.float32)
    mat /= np.linalg.norm(mat, axis=1, keepdims=True)
    target_idx = 2718
    query = (mat[target_idx] + 0.12 * rng.standard_normal(dim)).astype(np.float32)
    query /= np.linalg.norm(query)

    packed, wpv = binary_quantize_vectors(mat)
    assert wpv == dim // 64
    assert packed.shape == (n, wpv)
    assert mat.nbytes // packed.nbytes == 32  # Exact 32x RAM compression

    t0 = time.perf_counter()
    hits = fast_cosine_search(query, mat, top_k=5, min_score=-1.0, use_bq_prefilter=True, prefilter_factor=16)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert hits and hits[0][0] == target_idx
    assert elapsed_ms < 50.0, f"5000-vec search too slow: {elapsed_ms:.2f} ms"

    # Batch embedding shape & determinism
    texts = [f"diagrama arquitectura nodo {i}" for i in range(64)]
    bmat = compute_text_vectors_batch(texts, dim=HIGH_RES_SEMANTIC_DIM)
    assert bmat.shape == (64, HIGH_RES_SEMANTIC_DIM)
    assert np.allclose(bmat[0], compute_text_vector(texts[0], dim=HIGH_RES_SEMANTIC_DIM), atol=1e-4)


def test_stateless_qdrant_fallback_uses_fast_matrix_search() -> None:
    store = GraphMemoryStore(path=None, max_points=100)
    sunset = parse_gax(DEMO_SCENES["01_cyber_sunset"])
    poster = parse_gax(DEMO_SCENES["02_marketing_poster"])
    assert store.index_scene(sunset, point_id="s1", prompt="sunset over mountains water", verified=True)
    assert store.index_scene(poster, point_id="p1", prompt="vertical marketing poster cta", verified=True)
    hits = store.search_by_prompt("atardecer montañas agua", limit=1, min_score=0.35)
    assert hits and hits[0].point_id == "s1"
    store.close()


def test_remote_embedder_ssrf_guard_and_fallback() -> None:
    # Cloud metadata endpoint must be rejected by SSRF guard
    try:
        RemoteEmbedder("http://169.254.169.254/latest/meta-data/")
        raise AssertionError("SSRF URL should have been rejected")
    except ValueError:
        pass

    # Unreachable local endpoint gracefully falls back to pure-Rust embedder
    emb = RemoteEmbedder("http://127.0.0.1:19998/v1/embeddings", dim=64, timeout=0.5, fallback_to_rust=True)
    vec = emb("balón de fútbol")
    assert len(vec) == 64
    assert emb.last_error is not None
    assert _cosine(vec, compute_text_vector("balon de futbol", dim=64)) > 0.9999
    assert graphaxis.__version__ == "1.8.0"
