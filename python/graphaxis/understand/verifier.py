"""Dual Verifier (Anti-FP / Anti-FN) + Best-So-Far RefinementSession with automatic rollback."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from ..img2graph.metrics import compute_mean_delta_e, compute_psnr, compute_ssim
from ..ir.patch import apply_patch
from ..ir.schema import SceneGraph
from .analyzer import analyze_render
from .contracts import AuditReport

if TYPE_CHECKING:
    from ..engine.router import GraphAxisEngine, RenderResult

STYLE_PROFILES: dict[str, dict[str, float]] = {
    "default": {"min_entropy": 0.25, "min_coverage": 0.05, "min_contrast": 3.0, "max_occluded_ratio": 0.45},
    "minimal_logo": {"min_entropy": 0.08, "min_coverage": 0.02, "min_contrast": 3.0, "max_occluded_ratio": 0.50},
    "swiss_vector": {"min_entropy": 0.55, "min_coverage": 0.20, "min_contrast": 4.5, "max_occluded_ratio": 0.25},
    "cinematic_3d": {"min_entropy": 1.20, "min_coverage": 0.30, "min_contrast": 3.0, "max_occluded_ratio": 0.30},
    "pixel_crisp": {"min_entropy": 0.40, "min_coverage": 0.10, "min_contrast": 3.0, "max_occluded_ratio": 0.25},
}


@dataclass
class VerificationIssue:
    code: str
    severity: str  # error | warning
    message: str
    fix_hint: str


@dataclass
class VerificationVerdict:
    passed: bool
    score: float
    style_profile: str
    audit: AuditReport
    ssim: Optional[float] = None
    psnr: Optional[float] = None
    delta_e: Optional[float] = None
    issues: list[VerificationIssue] = field(default_factory=list)


class DualVerifier:
    """Two-layer deterministic verifier calibrated per style profile."""

    def verify(
        self,
        result: RenderResult,
        *,
        style: Optional[str] = None,
        reference_rgba: Optional[np.ndarray] = None,
        min_ssim: Optional[float] = None,
    ) -> VerificationVerdict:
        style_key = (style or result.scene.meta.style or "default").lower()
        prof = STYLE_PROFILES.get(style_key, STYLE_PROFILES["default"])
        audit = analyze_render(result)
        issues: list[VerificationIssue] = []
        score = 1.0

        # Layer 1: Blank / collapsed render check (style-calibrated to prevent false negatives)
        if audit.image_entropy < prof["min_entropy"] and audit.nodes_total > 0:
            issues.append(
                VerificationIssue(
                    code="LOW_ENTROPY",
                    severity="error",
                    message=f"Image entropy {audit.image_entropy:.2f} below '{style_key}' minimum {prof['min_entropy']:.2f}.",
                    fix_hint="Add contrast, visible primitives, or lighting variation.",
                )
            )
            score -= 0.55

        if audit.coverage_ratio < prof["min_coverage"] and audit.nodes_total > 0:
            issues.append(
                VerificationIssue(
                    code="LOW_COVERAGE",
                    severity="warning",
                    message=f"Canvas coverage {audit.coverage_ratio:.2f} below '{style_key}' minimum {prof['min_coverage']:.2f}.",
                    fix_hint="Scale up foreground nodes or add a backdrop.",
                )
            )
            score -= 0.15

        # Layer 1b: Occlusion ratio
        if audit.nodes_total > 0:
            occ_ratio = audit.nodes_occluded / max(audit.nodes_total, 1)
            if occ_ratio > prof["max_occluded_ratio"]:
                occ_labels = [
                    f"{na.node_id} (by {', '.join(na.occluded_by)})" if na.occluded_by else na.node_id
                    for na in audit.node_audits
                    if na.occluded
                ]
                occ_str = ", ".join(occ_labels)
                issues.append(
                    VerificationIssue(
                        code="HIGH_OCCLUSION",
                        severity="error",
                        message=f"Occluded node ratio {occ_ratio:.2f} exceeds {prof['max_occluded_ratio']:.2f} ({occ_str}).",
                        fix_hint=f"Raise z-order or reposition occluded nodes (or lower their occluder z): {occ_str}.",
                    )
                )
                score -= 0.30
            elif audit.nodes_occluded > 0:
                occ_labels = [
                    f"{na.node_id} (by {', '.join(na.occluded_by)})" if na.occluded_by else na.node_id
                    for na in audit.node_audits
                    if na.occluded
                ]
                occ_str = ", ".join(occ_labels)
                issues.append(
                    VerificationIssue(
                        code="OCCLUDED_NODES",
                        severity="warning",
                        message=f"Some nodes are occluded: {occ_str}.",
                        fix_hint=f"Check z-index ordering (raise occluded node z or lower occluder z): {occ_str}.",
                    )
                )
                score -= 0.08 * audit.nodes_occluded

        # Layer 2: Real pixel-level WCAG contrast beneath text
        for na in audit.node_audits:
            if na.contrast_ratio is not None and na.contrast_ratio < prof["min_contrast"]:
                issues.append(
                    VerificationIssue(
                        code="LOW_CONTRAST",
                        severity="error",
                        message=f"Text '{na.node_id}' WCAG contrast {na.contrast_ratio:.2f} < {prof['min_contrast']:.2f}.",
                        fix_hint=f"Darken background behind '{na.node_id}' or change its text color.",
                    )
                )
                score -= 0.25

        # Layer 2b: Optional edge clipping check
        clipped = audit.extra.get("edge_clipped_nodes", [])
        if clipped:
            issues.append(
                VerificationIssue(
                    code="EDGE_CLIPPED",
                    severity="warning",
                    message=f"Node(s) touch canvas edge: {', '.join(clipped)}.",
                    fix_hint="Move clipped nodes inward or reduce scale slightly.",
                )
            )
            score -= 0.05 * min(len(clipped), 3)

        # Layer 2c: Reference fidelity (for img2graph or edit validation)
        ssim = psnr = delta_e = None
        if reference_rgba is not None:
            ssim = compute_ssim(reference_rgba, result.rgba)
            psnr = compute_psnr(reference_rgba, result.rgba)
            delta_e = compute_mean_delta_e(reference_rgba, result.rgba)
            if min_ssim is not None and ssim < min_ssim:
                issues.append(
                    VerificationIssue(
                        code="LOW_SSIM",
                        severity="error",
                        message=f"Reconstruction SSIM {ssim:.3f} < required {min_ssim:.3f}.",
                        fix_hint="Add more Gaussian/region primitives or refine positions.",
                    )
                )
                score -= 0.35
            score = score * 0.5 + ssim * 0.5

        has_error = any(i.severity == "error" for i in issues)
        final_score = round(max(0.0, min(1.0, score)), 4)
        return VerificationVerdict(
            passed=(not has_error),
            score=final_score,
            style_profile=style_key,
            audit=audit,
            ssim=ssim,
            psnr=psnr,
            delta_e=delta_e,
            issues=issues,
        )


@dataclass
class RefinementStep:
    step_index: int
    accepted: bool
    rolled_back: bool
    score: float
    best_score_after: float
    issue_count: int
    reason: str


class RefinementSession:
    """ReAct best-so-far loop that automatically rolls back any patch degrading quality."""

    def __init__(
        self,
        engine: GraphAxisEngine,
        initial_scene: SceneGraph,
        *,
        verifier: Optional[DualVerifier] = None,
        style: Optional[str] = None,
        reference_rgba: Optional[np.ndarray] = None,
        width: Optional[int] = None,
        height: Optional[int] = None,
    ) -> None:
        self.engine = engine
        self.verifier = verifier or DualVerifier()
        self.style = style
        self.reference_rgba = reference_rgba
        self.width = width
        self.height = height

        self.best_scene = initial_scene
        self.best_result = self.engine.render(initial_scene, width=width, height=height)
        self.best_verdict = self.verifier.verify(self.best_result, style=style, reference_rgba=reference_rgba)
        self.history: list[RefinementStep] = [
            RefinementStep(
                step_index=0,
                accepted=True,
                rolled_back=False,
                score=self.best_verdict.score,
                best_score_after=self.best_verdict.score,
                issue_count=len(self.best_verdict.issues),
                reason="initial render",
            )
        ]

    def propose_patch(self, patch: str | list[dict[str, Any]]) -> RefinementStep:
        step_idx = len(self.history)
        try:
            cand_scene = apply_patch(self.best_scene, patch)
            cand_res = self.engine.render(cand_scene, width=self.width, height=self.height)
            cand_verdict = self.verifier.verify(cand_res, style=self.style, reference_rgba=self.reference_rgba)
        except Exception as exc:
            step = RefinementStep(
                step_index=step_idx,
                accepted=False,
                rolled_back=True,
                score=0.0,
                best_score_after=self.best_verdict.score,
                issue_count=1,
                reason=f"patch error rolled back: {exc}",
            )
            self.history.append(step)
            return step

        worse_pass_state = self.best_verdict.passed and not cand_verdict.passed
        if (not worse_pass_state) and cand_verdict.score >= self.best_verdict.score:
            self.best_scene = cand_scene
            self.best_result = cand_res
            self.best_verdict = cand_verdict
            step = RefinementStep(
                step_index=step_idx,
                accepted=True,
                rolled_back=False,
                score=cand_verdict.score,
                best_score_after=self.best_verdict.score,
                issue_count=len(cand_verdict.issues),
                reason="accepted (score maintained/improved)",
            )
        else:
            step = RefinementStep(
                step_index=step_idx,
                accepted=False,
                rolled_back=True,
                score=cand_verdict.score,
                best_score_after=self.best_verdict.score,
                issue_count=len(cand_verdict.issues),
                reason=f"rolled back ({cand_verdict.score:.3f} < {self.best_verdict.score:.3f})",
            )
        self.history.append(step)
        return step

    def finalize(self) -> tuple[SceneGraph, RenderResult, VerificationVerdict, list[RefinementStep]]:
        return self.best_scene, self.best_result, self.best_verdict, self.history
