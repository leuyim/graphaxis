"""Tests for Phase 2c deterministic understanding, dual verifier, and best-so-far rollback."""

from __future__ import annotations

from graphaxis.demos import DEMO_SCENES
from graphaxis.engine.router import GraphAxisEngine
from graphaxis.ir.parser import parse_gax
from graphaxis.understand import (
    DualVerifier,
    RefinementSession,
    analyze_image,
    analyze_render,
    summarize_for_llm,
)


def test_spatial_relations_symmetry_and_llm_summary() -> None:
    engine = GraphAxisEngine(device="cpu")
    res = engine.render(DEMO_SCENES["04_pixel_sprite"], width=256, height=256)
    audit = analyze_render(res)
    assert audit.extra["symmetry_x_score"] > 0.96
    assert len(audit.relations) > 0
    summary = summarize_for_llm(audit)
    assert "Bilateral symmetry X" in summary
    assert "Nodes:" in summary

    img_info = analyze_image(res.rgba, n_regions=10)
    assert img_info["region_count"] >= 4
    assert img_info["symmetry_x_score"] > 0.95


def test_dual_verifier_anti_fn_minimal_logo_and_anti_fp_blank() -> None:
    engine = GraphAxisEngine(device="cpu")
    verifier = DualVerifier()

    # Minimal logo should pass under minimal_logo profile (no false negative)
    logo = parse_gax(
        """
        META width=256 height=256 style=minimal_logo background=#ffffff
        N mark z=0.3 type=sdf_circle tx=0.0 ty=0.0 r=0.20 fill=#0f172a
        """
    )
    v_logo = verifier.verify(engine.render(logo), style="minimal_logo")
    assert v_logo.passed

    # Blank solid scene must fail under default profile (no false positive)
    blank = parse_gax(
        """
        META width=128 height=128 style=default background=#111111
        M 0:elev=0.0,rough=1.0
        N invisible_same z=0.1 type=sdf_box w=0.5 h=0.5 fill=#111111 mat=0
        """
    )
    v_blank = verifier.verify(engine.render(blank), style="default")
    assert not v_blank.passed
    assert any(i.code == "LOW_ENTROPY" for i in v_blank.issues)


def test_refinement_session_rolls_back_bad_patch() -> None:
    engine = GraphAxisEngine(device="cpu")
    scene = parse_gax(DEMO_SCENES["02_marketing_poster"])
    sess = RefinementSession(engine, scene, verifier=DualVerifier(), width=432, height=540)
    initial_score = sess.best_verdict.score
    assert sess.best_verdict.passed

    # Degrade contrast intentionally — must roll back automatically!
    step_bad = sess.propose_patch("SET headline color=#162447")
    assert step_bad.rolled_back is True
    assert step_bad.accepted is False
    assert sess.best_verdict.score == initial_score

    # Propose harmless valid improvement — should stay accepted
    step_ok = sess.propose_patch("SET headline color=#ffffff")
    assert step_ok.accepted is True
    assert step_ok.rolled_back is False

    best_scene, _, best_verdict, history = sess.finalize()
    assert len(history) == 3
    assert best_verdict.passed
    hl = [n for n in best_scene.nodes if n.id == "headline"][0]
    assert hl.params["color"] == "#ffffff"
