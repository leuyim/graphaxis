"""Agentic ReAct SceneGraph generator & LLM-assisted hybrid editor."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from ..edit import EditOp, EditResult, HybridImageEditor
from ..engine.router import GraphAxisEngine, RenderResult
from ..experts import ExpertRegistry, apply_style_dna, stack_experts
from ..ir.healer import heal_scene, strip_markdown_fences
from ..ir.parser import parse_gax, scene_to_gax
from ..ir.schema import SceneGraph
from ..memory import GraphMemoryStore
from ..understand import DualVerifier, RefinementSession, RefinementStep, VerificationVerdict, analyze_image, summarize_for_llm
from .adapter import LLMClient

SYSTEM_PROMPT_GAX = """You are a GraphAxis visual architect. Output ONLY valid compact `.gax` scene graph directives (no explanations).
Coordinate system: centered Cartesian y in [-1, 1] bottom-to-top, x in [-aspect, +aspect], origin (0,0) at center, z in [0, 1] (higher=front).
Directives:
META title="..." width=W height=H style=default|swiss_vector|cinematic_3d|pixel_crisp|minimal_logo seed=42 ambient=0.3 background=#0b1120
P 0:#0b1120 1:#38bdf8 2:#f8fafc ...
M 0:rough=0.9,elev=0.0 1:rough=0.25,metal=0.2,elev=0.45,emissive=0.2
L 0:x=0.3,y=0.6,z=1.0,color=2,intensity=1.2,radius=1.8,kind=point
N id z=0.2 type=bg_grad|sdf_circle|sdf_box|sdf_rbox|sdf_capsule|sdf_ellipse|sdf_star|sdf_polygon|bezier|gaussian2d|fbm_ridge|noise_field|text tx=0 ty=0 fill=1 mat=1 ...
Relative layout helpers: below=TARGET gap=0.05 | above=TARGET | center_in=TARGET | mirror_x=true.
Text nodes: type=text content="..." size=0.08 bold=true color=2 box_w=1.1.
"""

SYSTEM_PROMPT_PATCH = """You are a GraphAxis refinement agent. Respond ONLY with differential PATCH commands (one per line, no prose):
ADD N id z=... type=... ...
SET id key=value ...
MOVE id dx=... dy=... [dz=...]
SCALE id factor=...
ROTATE id deg=...
DEL id
"""

SYSTEM_PROMPT_EDIT = """You are a GraphAxis non-destructive photo editor.
Given the image region inventory (R0..Rn) and user instruction, respond ONLY with a JSON array of EditOp objects.
Allowed ops: recolor (regions|position, color, strength), relight (exposure, warmth, contrast), bokeh (regions|position, blur_radius), replace_bg (regions|position, bg_color), inpaint (regions|position), warp (regions|position, dx, dy, scale, rot_deg).
Example: [{"op":"recolor","position":"center","color":"#ec4899","strength":0.9},{"op":"bokeh","position":"foreground","blur_radius":8}]
"""

_JSON_ARR_RE = re.compile(r"\[.*\]", re.DOTALL)


@dataclass
class GenerationOutcome:
    prompt: str
    scene: SceneGraph
    result: RenderResult
    verdict: VerificationVerdict
    cache_hit: bool = False
    indexed_in_memory: bool = False
    history: list[RefinementStep] = field(default_factory=list)
    experts_used: list[str] = field(default_factory=list)


class AgenticGraphGenerator:
    def __init__(
        self,
        llm: LLMClient,
        *,
        engine: Optional[GraphAxisEngine] = None,
        memory_store: Optional[GraphMemoryStore] = None,
        expert_registry: Optional[ExpertRegistry] = None,
        verifier: Optional[DualVerifier] = None,
    ) -> None:
        self.llm = llm
        self.engine = engine or GraphAxisEngine()
        self.memory_store = memory_store
        self.registry = expert_registry or ExpertRegistry()
        self.verifier = verifier or DualVerifier()

    def generate(
        self,
        prompt: str,
        *,
        experts: Optional[list[str]] = None,
        width: int = 1024,
        height: int = 1024,
        max_refine_rounds: int = 1,
        use_cache: bool = True,
    ) -> GenerationOutcome:
        stacked = stack_experts(experts, self.registry) if experts else None
        expert_ctx = (
            stacked.build_llm_context(prompt, memory_store=self.memory_store, max_exemplars=2)
            if stacked is not None
            else ""
        )

        cache_hit = False
        base_scene: Optional[SceneGraph] = None

        # 1. Near-exact semantic cache -> ask LLM for small differential PATCH
        if use_cache and self.memory_store is not None:
            cached = self.memory_store.cache_lookup(prompt, min_score=0.92)
            if cached is not None and cached.payload.get("gax"):
                cache_hit = True
                cached_scene = parse_gax(str(cached.payload["gax"]))
                patch_raw = self.llm.chat(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT_PATCH},
                        {
                            "role": "user",
                            "content": f"Base graph:\n```gax\n{scene_to_gax(cached_scene)}```\nUser request: {prompt}\nEmit minimal PATCH commands (or leave unchanged).",
                        },
                    ]
                )
                patch_clean = strip_markdown_fences(patch_raw)
                if patch_clean.strip():
                    sess_c = RefinementSession(self.engine, cached_scene, verifier=self.verifier, width=width, height=height)
                    sess_c.propose_patch(patch_clean)
                    base_scene = sess_c.best_scene
                else:
                    base_scene = cached_scene

        # 2. Fresh generation from LLM + Expert Pack + Qdrant RAG exemplars (with 1 auto-repair retry)
        if base_scene is None:
            user_msg = f"Target size: {width}x{height}\n"
            if expert_ctx:
                user_msg += f"{expert_ctx}\n\n"
            user_msg += f"Create a GraphAxis `.gax` scene for: {prompt}"
            convo = [
                {"role": "system", "content": SYSTEM_PROMPT_GAX},
                {"role": "user", "content": user_msg},
            ]
            raw_out = self.llm.chat(convo)
            try:
                scene_healed, _ = heal_scene(raw_out)
            except Exception as parse_err:
                convo.append({"role": "assistant", "content": raw_out})
                convo.append(
                    {
                        "role": "user",
                        "content": (
                            f"Your output failed GraphAxis parsing ({parse_err}). "
                            "Reply ONLY with valid `.gax` lines starting with META, P, M, L, or N."
                        ),
                    }
                )
                raw_retry = self.llm.chat(convo)
                scene_healed, _ = heal_scene(raw_retry)
            data = scene_healed.model_dump()
            data["meta"]["width"] = int(width)
            data["meta"]["height"] = int(height)
            base_scene = SceneGraph.model_validate(data)
            if stacked is not None:
                base_scene = apply_style_dna(base_scene, stacked.style_dna)

        # 3. Deterministic Verify + Best-So-Far RefinementSession (auto-rollback)
        session = RefinementSession(
            self.engine,
            base_scene,
            verifier=self.verifier,
            width=width,
            height=height,
        )

        for _round in range(max(0, max_refine_rounds)):
            if session.best_verdict.passed and len(session.best_verdict.issues) == 0:
                break
            summary = summarize_for_llm(session.best_verdict.audit)
            hints = "\n".join(f"- [{i.code}] {i.message} FIX: {i.fix_hint}" for i in session.best_verdict.issues)
            patch_raw = self.llm.chat(
                [
                    {"role": "system", "content": SYSTEM_PROMPT_PATCH},
                    {
                        "role": "user",
                        "content": (
                            f"Current graph:\n```gax\n{scene_to_gax(session.best_scene)}```\n"
                            f"{summary}\nIssues to fix:\n{hints}\nEmit minimal PATCH commands:"
                        ),
                    },
                ]
            )
            patch_clean = strip_markdown_fences(patch_raw)
            if not patch_clean.strip():
                break
            session.propose_patch(patch_clean)

        best_scene, best_res, best_verdict, history = session.finalize()

        # 4. Anti-poisoning writeback: index only verified passing graphs into Qdrant (deterministic ID)
        indexed = False
        if self.memory_store is not None and best_verdict.passed:
            digest = hashlib.blake2b(f"{prompt}\n{scene_to_gax(best_scene)}".encode("utf-8"), digest_size=8).hexdigest()
            pid = f"gen:{digest}"
            indexed = self.memory_store.index_scene(
                best_scene,
                point_id=pid,
                prompt=prompt,
                tags=list(experts or []) + [best_scene.meta.style],
                expert_id=(experts[0].split(":")[0] if experts else ""),
                verified=True,
                rgba=best_res.rgba,
            )

        return GenerationOutcome(
            prompt=prompt,
            scene=best_scene,
            result=best_res,
            verdict=best_verdict,
            cache_hit=cache_hit,
            indexed_in_memory=indexed,
            history=history,
            experts_used=list(experts or []),
        )

    def edit_with_llm(
        self,
        image_rgba: np.ndarray,
        prompt: str,
        *,
        n_regions: int = 16,
    ) -> EditResult:
        """Let any text-only LLM plan deterministic non-destructive EditOps using region inventory."""
        editor = HybridImageEditor(image_rgba, n_regions=n_regions)
        info = analyze_image(image_rgba, n_regions=n_regions)
        raw = self.llm.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT_EDIT},
                {
                    "role": "user",
                    "content": (
                        f"Region inventory: {json.dumps(info['regions'][:16])}\n"
                        f"Instruction: {prompt}\nOutput JSON array of EditOp objects:"
                    ),
                },
            ]
        )
        cleaned = strip_markdown_fences(raw)
        m = _JSON_ARR_RE.search(cleaned)
        if not m:
            raise ValueError(f"LLM did not return a JSON EditOp array: {cleaned[:200]}")
        ops_raw = json.loads(m.group(0))
        if not isinstance(ops_raw, list):
            raise ValueError("LLM EditOp payload must be a JSON array.")
        allowed_ops = {"recolor", "relight", "bokeh", "replace_bg", "inpaint", "warp", "overlay"}
        ops = [
            EditOp(**op)
            for op in ops_raw
            if isinstance(op, dict) and str(op.get("op", "")).lower() in allowed_ops
        ]
        if not ops:
            raise ValueError("LLM did not return any valid EditOp entries.")
        return editor.apply(ops)
