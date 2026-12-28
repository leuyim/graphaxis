"""Automatic D -> C -> B -> A Photo-Realism Cascade built on GraphAxis v1.4.0 contracts."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel

from ..config import GraphAxisConfig, normalize_quality
from ..engine.router import GraphAxisEngine
from ..engine.text_overlay import composite_text_nodes
from ..ir.schema import NodeDef, SceneGraph
from ..llm.adapter import sanitize_error_message
from ..memory.atom_store import VisualAtomStore
from ..mesh3d.renderer import MeshCamera, MeshMaterial, render_mesh_bytes
from ..plugins.contracts import Parametric3DPlugin, PhotoRefinerPlugin
from ..plugins.refiner import HybridDirectorPipeline, LoraAdapter, _apply_lora_prompt, _normalize_rgba
from ..splat2d.composer import AtomPlacement, compose_2dgs_scene
from .module import RealityModule, RealityModuleRegistry

CascadePath = Literal["auto", "D", "C", "B", "A"]


class ParametricMesh3DPlugin(Parametric3DPlugin):
    """Pure-Rust BVH PBR implementation of the `Parametric3DPlugin` contract (0 MB VRAM)."""

    def __init__(
        self,
        *,
        mesh_bytes: bytes,
        mesh_format: str = "glb",
        camera: Optional[MeshCamera] = None,
        material: Optional[MeshMaterial] = None,
    ) -> None:
        self.mesh_bytes = mesh_bytes
        self.mesh_format = mesh_format
        self.camera = camera or MeshCamera()
        self.material = material or MeshMaterial()

    def render_3d(
        self,
        params: dict[str, Any],
        *,
        width: int,
        height: int,
    ) -> dict[str, np.ndarray]:
        cam = self.camera
        mat = self.material
        if isinstance(params.get("camera"), MeshCamera):
            cam = params["camera"]
        if isinstance(params.get("material"), MeshMaterial):
            mat = params["material"]
        res = render_mesh_bytes(
            self.mesh_bytes,
            self.mesh_format,
            width=width,
            height=height,
            camera=cam,
            material=mat,
            texture_rgba=params.get("texture_rgba"),
            hdri_rgba=params.get("hdri_rgba"),
        )
        return {
            "rgba": res.rgba,
            "depth": res.depth,
            "normals": res.normals,
            "masks": res.masks,
        }


class CascadeStepTrace(BaseModel):
    stage: str
    status: Literal["succeeded", "skipped", "failed"]
    ms: float
    detail: str


@dataclass
class PhotoCascadeResult:
    rgba: np.ndarray
    depth: np.ndarray
    normals: np.ndarray
    masks: np.ndarray
    width: int
    height: int
    path_used: str
    fallback_chain: list[CascadeStepTrace]
    total_ms: float
    quality: str
    module_id: Optional[str] = None
    refined_used: bool = False
    refiner_provider: str = "none"
    loras_applied: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _active_refiner_provider(refiner: Optional[PhotoRefinerPlugin]) -> str:
    if refiner is None:
        return "none"
    cfg = getattr(refiner, "config", None)
    prov = getattr(cfg, "provider", None)
    if prov is not None:
        return str(prov).strip().lower()
    return type(refiner).__name__.lower()


def _stamp_overlay_title(rgba: np.ndarray, depth: np.ndarray, masks: np.ndarray, title: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    clean = title.strip()[:120]
    if not clean:
        return rgba, depth, masks
    h, w = rgba.shape[:2]
    sc = SceneGraph(
        nodes=[
            NodeDef(
                id="reality_overlay_title",
                type="text",
                z=0.95,
                fill="#ffffff",
                params={"content": clean, "size": max(18, int(round(h * 0.055)))},
            )
        ]
    )
    sc.meta.width = w
    sc.meta.height = h
    sc.nodes[0].transform.ty = 0.80
    out_rgba, out_depth, out_masks, _ = composite_text_nodes(sc, rgba, depth, masks)
    return out_rgba, out_depth, out_masks


class PhotoRealismCascade:
    """Modular, fault-tolerant photo-realism router with automatic `D -> C -> B -> A` fallback."""

    def __init__(
        self,
        *,
        engine: Optional[GraphAxisEngine] = None,
        config: Optional[GraphAxisConfig] = None,
        refiner: Optional[PhotoRefinerPlugin] = None,
        atom_store: Optional[VisualAtomStore] = None,
        registry: Optional[RealityModuleRegistry] = None,
    ) -> None:
        self.config = config or GraphAxisConfig.from_env()
        self.engine = engine or GraphAxisEngine(config=self.config)
        self.refiner = refiner
        self.atom_store = atom_store
        self.registry = registry or RealityModuleRegistry()

    def _stage_order(self, preferred: CascadePath, allow_fallback: bool) -> list[str]:
        all_stages = ["D", "C", "B", "A"]
        if preferred == "auto":
            return all_stages
        idx = all_stages.index(preferred)
        return all_stages[idx:] if allow_fallback else [preferred]

    def _resolve_gs2d_atoms(
        self,
        explicit_ids: Optional[list[str]],
        module: Optional[RealityModule],
        prompt: str,
    ) -> list[str]:
        if self.atom_store is None:
            return []
        candidates = list(explicit_ids or (module.qdrant_atom_ids if module else []))
        valid: list[str] = []
        for aid in candidates[:8]:
            atom = self.atom_store.get(aid)
            if atom is not None and atom.kind == "gs2d" and atom.gs2d:
                valid.append(aid)
        if valid:
            return valid
        if prompt.strip():
            hits = self.atom_store.search(prompt.strip(), kind="gs2d", limit=3)
            for h in hits:
                aid = str(h.get("atom_id", ""))
                score = float(h.get("score", 0.0))
                if aid and score >= 0.45:
                    valid.append(aid)
        return valid

    def render(
        self,
        prompt: str = "",
        *,
        module_id: Optional[str] = None,
        module: Optional[RealityModule] = None,
        preset: str = "golden_hour",
        gax: Optional[str] = None,
        mesh_bytes: Optional[bytes] = None,
        mesh_format: str = "glb",
        qdrant_atom_ids: Optional[list[str]] = None,
        refiner: Optional[PhotoRefinerPlugin] = None,
        loras: Optional[list[LoraAdapter]] = None,
        preferred_path: CascadePath = "auto",
        allow_fallback: bool = True,
        width: int = 640,
        height: int = 640,
        quality: Optional[str] = None,
        strength: Optional[float] = None,
        overlay_title: Optional[str] = None,
        preserve_text: bool = True,
    ) -> PhotoCascadeResult:
        t_total = time.perf_counter()
        w = max(16, min(2048, int(width)))
        h = max(16, min(2048, int(height)))
        q_norm = normalize_quality(quality, fallback=self.config.effective_render_quality())
        eff_strength = float(self.config.refiner_strength if strength is None else max(0.05, min(0.95, strength)))
        eff_refiner = refiner if refiner is not None else self.refiner
        prov = _active_refiner_provider(eff_refiner)

        mod = module
        if mod is None and module_id:
            mod = self.registry.get(module_id)
            if mod is None:
                raise KeyError(f"Unknown RealityModule '{module_id}'.")

        eff_prompt = mod.resolve_prompt(preset, prompt) if mod is not None else (prompt.strip() or "editorial studio scene")
        merged_loras: list[LoraAdapter] = []
        if mod is not None:
            merged_loras.extend(mod.lora_adapters)
        if loras:
            merged_loras.extend(loras)
        merged_loras = merged_loras[:8]
        lora_names = [la.name for la in merged_loras]
        eff_prompt_with_triggers = _apply_lora_prompt(eff_prompt, merged_loras, include_a1111_tags=False) if merged_loras else eff_prompt

        eff_gax = gax or (mod.gax_scene if mod is not None else None)
        eff_mesh_bytes: Optional[bytes] = mesh_bytes
        eff_mesh_fmt = mesh_format
        if eff_mesh_bytes is None and mod is not None and mod.has_mesh3d():
            loaded = mod.load_mesh_bytes()
            if loaded is not None:
                eff_mesh_bytes, eff_mesh_fmt = loaded

        cam_cfg = (
            mod.camera_presets.get(preset) or next(iter(mod.camera_presets.values()), MeshCamera())
            if mod is not None
            else MeshCamera()
        )
        base_mat = (
            mod.material_presets.get(preset) or next(iter(mod.material_presets.values()), MeshMaterial())
            if mod is not None
            else MeshMaterial()
        )
        mat_cfg = base_mat.model_copy(update={"quality": q_norm})

        chain: list[CascadeStepTrace] = []
        warnings: list[str] = []
        cached_3d: Optional[dict[str, np.ndarray]] = None

        def _ensure_3d_pass() -> dict[str, np.ndarray]:
            nonlocal cached_3d
            if cached_3d is None:
                assert eff_mesh_bytes is not None
                plugin = ParametricMesh3DPlugin(
                    mesh_bytes=eff_mesh_bytes,
                    mesh_format=eff_mesh_fmt,
                    camera=cam_cfg,
                    material=mat_cfg,
                )
                cached_3d = plugin.render_3d({}, width=w, height=h)
            return cached_3d

        for stage in self._stage_order(preferred_path, allow_fallback):
            t_s = time.perf_counter()

            # Stage D: Parametric 3D + Optional Micro-Refiner / FLUX / LoRA + Text Re-Stamp
            if stage == "D":
                if eff_mesh_bytes is None:
                    chain.append(CascadeStepTrace(stage="D", status="skipped", ms=0.0, detail="No 3D mesh supplied."))
                    continue
                if eff_refiner is None or prov == "none":
                    chain.append(CascadeStepTrace(stage="D", status="skipped", ms=0.0, detail="No external micro-refiner configured."))
                    continue
                try:
                    base_3d = _ensure_3d_pass()
                    # Attach merged LoRAs cleanly when adapter exposes RefinerConfig
                    ref_cfg = getattr(eff_refiner, "config", None)
                    orig_loras = None
                    if ref_cfg is not None and hasattr(ref_cfg, "loras") and merged_loras:
                        orig_loras = list(ref_cfg.loras)
                        ref_cfg.loras = merged_loras
                    try:
                        ref_out = eff_refiner.refine(
                            eff_prompt,
                            rgba=base_3d["rgba"],
                            depth=base_3d["depth"],
                            normals=base_3d["normals"],
                            masks=base_3d["masks"],
                            strength=eff_strength,
                        )
                    finally:
                        if orig_loras is not None and ref_cfg is not None:
                            ref_cfg.loras = orig_loras
                    rgba_out = _normalize_rgba(ref_out, (w, h))
                    dep_out, msk_out = base_3d["depth"], base_3d["masks"]
                    if preserve_text and overlay_title:
                        rgba_out, dep_out, msk_out = _stamp_overlay_title(rgba_out, dep_out, msk_out, overlay_title)
                    ms = round((time.perf_counter() - t_s) * 1000.0, 2)
                    chain.append(CascadeStepTrace(stage="D", status="succeeded", ms=ms, detail=f"3D BVH + {prov} refined."))
                    return PhotoCascadeResult(
                        rgba=rgba_out,
                        depth=dep_out,
                        normals=base_3d["normals"],
                        masks=msk_out,
                        width=w,
                        height=h,
                        path_used="D",
                        fallback_chain=chain,
                        total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                        quality=q_norm,
                        module_id=mod.module_id if mod else None,
                        refined_used=True,
                        refiner_provider=prov,
                        loras_applied=lora_names,
                        warnings=warnings,
                    )
                except Exception as exc:
                    msg = f"Stage D failed ({sanitize_error_message(exc)}); falling back."
                    warnings.append(msg)
                    chain.append(CascadeStepTrace(stage="D", status="failed", ms=round((time.perf_counter() - t_s) * 1000.0, 2), detail=msg))
                    continue

            # Stage C: Qdrant VisualAtomStore 2DGS Photographic Composition (0 VRAM)
            if stage == "C":
                atom_ids = self._resolve_gs2d_atoms(qdrant_atom_ids, mod, eff_prompt)
                if not atom_ids:
                    chain.append(CascadeStepTrace(stage="C", status="skipped", ms=0.0, detail="No verified 2DGS atoms in Qdrant."))
                    continue
                try:
                    n = len(atom_ids)
                    placements: list[AtomPlacement] = []
                    for i, aid in enumerate(atom_ids):
                        dx = 0.0 if n == 1 else -0.35 + (0.70 * i / max(1, n - 1))
                        placements.append(AtomPlacement(atom_id=aid, dx=dx, scale=0.85 if n == 1 else 0.58, drop_shadow=True))
                    comp = compose_2dgs_scene(
                        placements,
                        backdrop_gax=eff_gax,
                        store=self.atom_store,
                        width=w,
                        height=h,
                        device=self.engine.device,
                    )
                    if comp.atoms_composed == 0:
                        chain.append(CascadeStepTrace(stage="C", status="skipped", ms=comp.compose_ms, detail="2DGS atoms could not be loaded."))
                        continue
                    rgba_out = comp.rgba
                    dep_out = np.full((h, w), 0.5, dtype=np.float32)
                    nrm_out = np.full((h, w, 3), (128, 128, 255), dtype=np.uint8)
                    msk_out = np.ones((h, w), dtype=np.uint32)
                    if preserve_text and overlay_title:
                        rgba_out, dep_out, msk_out = _stamp_overlay_title(rgba_out, dep_out, msk_out, overlay_title)
                    ms = round((time.perf_counter() - t_s) * 1000.0, 2)
                    chain.append(CascadeStepTrace(stage="C", status="succeeded", ms=ms, detail=f"Composed {comp.atoms_composed} verified 2DGS atom(s)."))
                    return PhotoCascadeResult(
                        rgba=rgba_out,
                        depth=dep_out,
                        normals=nrm_out,
                        masks=msk_out,
                        width=w,
                        height=h,
                        path_used="C",
                        fallback_chain=chain,
                        total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                        quality=q_norm,
                        module_id=mod.module_id if mod else None,
                        refined_used=False,
                        refiner_provider="qdrant-2dgs",
                        loras_applied=[],
                        warnings=warnings + comp.warnings,
                    )
                except Exception as exc:
                    msg = f"Stage C failed ({sanitize_error_message(exc)}); falling back."
                    warnings.append(msg)
                    chain.append(CascadeStepTrace(stage="C", status="failed", ms=round((time.perf_counter() - t_s) * 1000.0, 2), detail=msg))
                    continue

            # Stage B: GraphAxis .gax Director + Optional Micro-Refiner / LoRA + Text Re-Stamp
            if stage == "B":
                if not eff_gax:
                    chain.append(CascadeStepTrace(stage="B", status="skipped", ms=0.0, detail="No .gax scene supplied."))
                    continue
                if eff_refiner is None or prov == "none":
                    chain.append(CascadeStepTrace(stage="B", status="skipped", ms=0.0, detail="No external micro-refiner configured."))
                    continue
                try:
                    pipe = HybridDirectorPipeline(engine=self.engine, refiner=eff_refiner)
                    ref_res = pipe.run(
                        eff_gax,
                        prompt=eff_prompt_with_triggers,
                        width=w,
                        height=h,
                        strength=eff_strength,
                        preserve_text=preserve_text,
                        fallback_to_math=False,
                    )
                    rgba_out = ref_res.rgba
                    dep_out = ref_res.base_render.depth
                    msk_out = ref_res.base_render.masks
                    if preserve_text and overlay_title:
                        rgba_out, dep_out, msk_out = _stamp_overlay_title(rgba_out, dep_out, msk_out, overlay_title)
                    ms = round((time.perf_counter() - t_s) * 1000.0, 2)
                    chain.append(CascadeStepTrace(stage="B", status="succeeded", ms=ms, detail=f".gax Director + {prov} refined."))
                    return PhotoCascadeResult(
                        rgba=rgba_out,
                        depth=dep_out,
                        normals=ref_res.base_render.normals,
                        masks=msk_out,
                        width=w,
                        height=h,
                        path_used="B",
                        fallback_chain=chain,
                        total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                        quality=q_norm,
                        module_id=mod.module_id if mod else None,
                        refined_used=True,
                        refiner_provider=prov,
                        loras_applied=lora_names,
                        warnings=warnings + ref_res.warnings,
                    )
                except Exception as exc:
                    msg = f"Stage B failed ({sanitize_error_message(exc)}); falling back."
                    warnings.append(msg)
                    chain.append(CascadeStepTrace(stage="B", status="failed", ms=round((time.perf_counter() - t_s) * 1000.0, 2), detail=msg))
                    continue

            # Stage A: Pure-Math Deterministic Rust Render (0 VRAM, Guaranteed Fallback)
            if stage == "A":
                try:
                    if eff_mesh_bytes is not None:
                        reused = cached_3d is not None
                        out_3d = _ensure_3d_pass()
                        rgba_out, dep_out, msk_out = out_3d["rgba"], out_3d["depth"], out_3d["masks"]
                        nrm_out = out_3d["normals"]
                        detail = "Pure-Rust BVH PBR (reused Stage D pass, 0 VRAM)." if reused else "Pure-Rust BVH PBR (0 VRAM)."
                        provider_lbl = "rust-mesh3d-bvh"
                    elif eff_gax:
                        rnd = self.engine.render(eff_gax, width=w, height=h, quality=q_norm)
                        rgba_out, dep_out, msk_out = rnd.rgba, rnd.depth, rnd.masks
                        nrm_out = rnd.normals
                        warnings.extend(rnd.warnings)
                        detail = f"Pure-math .gax render via {rnd.audit.render_device}."
                        provider_lbl = rnd.audit.render_device
                    else:
                        chain.append(CascadeStepTrace(stage="A", status="skipped", ms=0.0, detail="No mesh or .gax scene available."))
                        continue

                    if preserve_text and overlay_title:
                        rgba_out, dep_out, msk_out = _stamp_overlay_title(rgba_out, dep_out, msk_out, overlay_title)
                    ms = round((time.perf_counter() - t_s) * 1000.0, 2)
                    chain.append(CascadeStepTrace(stage="A", status="succeeded", ms=ms, detail=detail))
                    return PhotoCascadeResult(
                        rgba=rgba_out,
                        depth=dep_out,
                        normals=nrm_out,
                        masks=msk_out,
                        width=w,
                        height=h,
                        path_used="A",
                        fallback_chain=chain,
                        total_ms=round((time.perf_counter() - t_total) * 1000.0, 2),
                        quality=q_norm,
                        module_id=mod.module_id if mod else None,
                        refined_used=False,
                        refiner_provider=provider_lbl,
                        loras_applied=[],
                        warnings=warnings,
                    )
                except Exception as exc:
                    msg = f"Stage A failed ({sanitize_error_message(exc)})."
                    warnings.append(msg)
                    chain.append(CascadeStepTrace(stage="A", status="failed", ms=round((time.perf_counter() - t_s) * 1000.0, 2), detail=msg))
                    continue

        summary = "; ".join(f"{c.stage}:{c.status}({c.detail})" for c in chain)
        raise RuntimeError(f"PhotoRealismCascade could not fulfill request (allow_fallback={allow_fallback}): {summary}")
