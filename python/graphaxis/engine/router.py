"""Device router, multi-channel output manager, streaming & timelapse exporter."""

from __future__ import annotations

import functools
import hashlib
import json
import math
import os
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Optional

import numpy as np
from PIL import Image

from ..config import GraphAxisConfig, normalize_quality
from ..ir.healer import heal_scene
from ..ir.schema import MAX_DIM, MIN_DIM, SceneGraph
from ..understand.contracts import AuditReport, NodeAudit
from .numpy_backend import render_numpy
from .svg_export import export_svg
from .text_overlay import composite_text_nodes

try:
    from .. import _native  # type: ignore[attr-defined]
except ImportError:
    _native = None


@dataclass
class RenderResult:
    width: int
    height: int
    rgba: np.ndarray        # uint8 [H, W, 4]
    depth: np.ndarray       # float32 [H, W]
    normals: np.ndarray     # uint8 [H, W, 3]
    masks: np.ndarray       # uint32 [H, W]
    scene: SceneGraph
    audit: AuditReport
    svg: Optional[str] = None
    warnings: list[str] = field(default_factory=list)

    def save_outputs(
        self,
        out_png: str | Path,
        *,
        save_channels: bool = False,
        save_svg: bool = False,
        save_webp: bool = False,
        save_audit: bool = True,
    ) -> dict[str, Path]:
        out_path = Path(out_png)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        written: dict[str, Path] = {}

        Image.fromarray(self.rgba, mode="RGBA").save(out_path, format="PNG")
        written["rgb"] = out_path

        if save_webp:
            wp = out_path.with_suffix(".webp")
            Image.fromarray(self.rgba, mode="RGBA").save(wp, format="WEBP", quality=92)
            written["webp"] = wp

        if save_channels:
            stem = out_path.with_suffix("")
            d_u8 = (np.clip(self.depth, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            dp = Path(f"{stem}_depth.png")
            Image.fromarray(d_u8, mode="L").save(dp, format="PNG")
            written["depth"] = dp

            np_path = Path(f"{stem}_normals.png")
            Image.fromarray(self.normals, mode="RGB").save(np_path, format="PNG")
            written["normals"] = np_path

            mp = Path(f"{stem}_masks.png")
            Image.fromarray(colorize_masks(self.masks), mode="RGB").save(mp, format="PNG")
            written["masks"] = mp

        if save_svg:
            sp = out_path.with_suffix(".svg")
            sp.write_text(self.svg or export_svg(self.scene, self.width, self.height), encoding="utf-8")
            written["svg"] = sp

        if save_audit:
            ap = out_path.with_suffix(".audit.json")
            ap.write_text(self.audit.model_dump_json(indent=2), encoding="utf-8")
            written["audit"] = ap

        return written


def colorize_masks(masks: np.ndarray) -> np.ndarray:
    """Deterministic vivid false-color visualization for node mask IDs."""
    h, w = masks.shape
    out = np.zeros((h, w, 3), dtype=np.uint8)
    ids = masks.astype(np.uint32)
    nz = ids > 0
    if np.any(nz):
        vals = ids[nz]
        out[nz, 0] = ((vals * 97 + 41) % 210 + 40).astype(np.uint8)
        out[nz, 1] = ((vals * 173 + 83) % 210 + 40).astype(np.uint8)
        out[nz, 2] = ((vals * 233 + 19) % 210 + 40).astype(np.uint8)
    return out


def _image_entropy(rgba: np.ndarray) -> float:
    gray = (0.299 * rgba[..., 0] + 0.587 * rgba[..., 1] + 0.114 * rgba[..., 2]).astype(np.uint8)
    hist = np.bincount(gray.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total <= 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(-np.sum(p * np.log2(p)))


_VALID_DEVICES = {"auto", "gpu", "cpu", "npu", "numpy"}


@functools.lru_cache(maxsize=1)
def _probe_devices_cached() -> dict[str, object]:
    info: dict[str, object] = {
        "cpu_cores": os.cpu_count() or 1,
        "native_available": _native is not None,
        "numpy_fallback": True,
        "gpus": [],
        "npu_onnx_providers": [],
    }
    if _native is not None:
        hw = _native.probe_hardware()
        info["cpu_cores"] = hw["cpu_cores"]
        info["gpus"] = hw["gpus"]
    try:
        import onnxruntime as ort  # type: ignore[import-not-found]
        info["npu_onnx_providers"] = list(ort.get_available_providers())
    except ImportError:
        info["npu_onnx_providers"] = []
    return info


def probe_devices(*, refresh: bool = False) -> dict[str, object]:
    """Probe CPU, Vulkan/WebGPU adapters, and optional NPU/ONNX runtime (cached)."""
    if refresh:
        _probe_devices_cached.cache_clear()
    return dict(_probe_devices_cached())


def validate_device_name(device: str) -> str:
    dev = (device or "auto").strip().lower()
    if dev not in _VALID_DEVICES:
        raise ValueError(f"Unsupported device '{device}'. Expected one of: auto, gpu, cpu, npu, numpy.")
    return dev


class GraphAxisEngine:
    def __init__(
        self,
        device: Optional[str] = None,
        render_device: Optional[str] = None,
        aux_ml_device: Optional[str] = None,
        gpu_index: Optional[int] = None,
        threads: Optional[int] = None,
        config: Optional[GraphAxisConfig] = None,
        cache_max_entries: Optional[int] = None,
    ) -> None:
        cfg = config or GraphAxisConfig.from_env()
        self.config = cfg
        resolved_dev = device if device is not None else cfg.device
        self.device = resolved_dev
        self.render_device = render_device or resolved_dev
        self.aux_ml_device = aux_ml_device or ("npu" if resolved_dev == "npu" else "auto")
        self.gpu_index = gpu_index
        self.threads = threads if threads is not None else cfg.threads
        self.cache_max_entries = max(
            0,
            min(256, int(cache_max_entries if cache_max_entries is not None else cfg.cache_max_entries)),
        )
        self._cache_lock = threading.Lock()
        self._render_cache: OrderedDict[str, RenderResult] = OrderedDict()
        self._cache_hits = 0
        self._cache_misses = 0

    def clear_cache(self) -> None:
        with self._cache_lock:
            self._render_cache.clear()
            self._cache_hits = 0
            self._cache_misses = 0

    def cache_stats(self) -> dict[str, int]:
        with self._cache_lock:
            return {
                "entries": len(self._render_cache),
                "max_entries": self.cache_max_entries,
                "hits": self._cache_hits,
                "misses": self._cache_misses,
            }

    @staticmethod
    def _clone_result(res: RenderResult) -> RenderResult:
        return RenderResult(
            width=res.width,
            height=res.height,
            rgba=res.rgba.copy(),
            depth=res.depth.copy(),
            normals=res.normals.copy(),
            masks=res.masks.copy(),
            scene=res.scene.model_copy(deep=True),
            audit=res.audit.model_copy(deep=True),
            svg=res.svg,
            warnings=list(res.warnings),
        )

    def _resolve_aux_label(self) -> str:
        hw = probe_devices()
        providers = hw.get("npu_onnx_providers", [])
        if self.aux_ml_device == "npu":
            for cand in ("OpenVINOExecutionProvider", "VitisAIExecutionProvider", "QNNExecutionProvider", "CoreMLExecutionProvider"):
                if isinstance(providers, list) and cand in providers:
                    return f"npu ({cand})"
            return "cpu (no NPU ONNX provider installed)"
        if self.aux_ml_device == "cpu":
            return "cpu"
        return "auto"

    def render(
        self,
        scene_or_raw: SceneGraph | dict | str,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        device: Optional[str] = None,
        quality: Optional[str] = None,
        include_svg: bool = False,
        force_numpy: bool = False,
    ) -> RenderResult:
        scene, heal_warnings = heal_scene(scene_or_raw)
        if quality is not None:
            scene.meta.quality = normalize_quality(quality, fallback=self.config.effective_render_quality())
        elif not scene.meta.quality or scene.meta.quality == "balanced":
            scene.meta.quality = self.config.effective_render_quality()
        w = int(width if width is not None else scene.meta.width)
        h = int(height if height is not None else scene.meta.height)
        if not (MIN_DIM <= w <= MAX_DIM and MIN_DIM <= h <= MAX_DIM):
            raise ValueError(f"Render dimensions {w}x{h} out of bounds [{MIN_DIM}, {MAX_DIM}].")
        req_dev = validate_device_name(device or self.render_device)

        cache_key: Optional[str] = None
        if self.cache_max_entries > 0:
            key_blob = (
                f"{w}x{h}|{req_dev}|np={int(force_numpy)}|svg={int(include_svg)}|"
                f"th={self.threads}|gi={self.gpu_index}|{scene.to_native_json()}"
            )
            cache_key = hashlib.blake2b(key_blob.encode("utf-8"), digest_size=16).hexdigest()
            with self._cache_lock:
                cached = self._render_cache.get(cache_key)
                if cached is not None:
                    self._render_cache.move_to_end(cache_key)
                    self._cache_hits += 1
                    return self._clone_result(cached)
                self._cache_misses += 1

        warnings = list(heal_warnings)
        if not scene.nodes:
            warnings.append("Scene has no nodes; rendered background only.")

        if force_numpy or req_dev == "numpy":
            raw = render_numpy(scene, w, h)
        elif _native is not None:
            raw = _native.render_scene(
                scene.to_native_json(),
                w,
                h,
                req_dev,
                self.gpu_index,
                self.threads,
            )
            rgba = np.frombuffer(raw["rgba"], dtype=np.uint8).reshape((h, w, 4)).copy()
            depth = np.frombuffer(raw["depth"], dtype=np.float32).reshape((h, w)).copy()
            normals = np.frombuffer(raw["normals"], dtype=np.uint8).reshape((h, w, 3)).copy()
            masks = np.frombuffer(raw["masks"], dtype=np.uint32).reshape((h, w)).copy()
            raw = {
                "width": w,
                "height": h,
                "rgba": rgba,
                "depth": depth,
                "normals": normals,
                "masks": masks,
                "backend_used": raw["backend_used"],
                "render_ms": float(raw["render_ms"]),
                "warnings": list(raw["warnings"]),
                "node_pixel_counts": list(raw["node_pixel_counts"]),
            }
        else:
            warnings.append("Native Rust module not built; using python-numpy fallback.")
            raw = render_numpy(scene, w, h)

        warnings.extend(raw["warnings"])
        rgba, depth, masks, contrasts = composite_text_nodes(scene, raw["rgba"], raw["depth"], raw["masks"])

        csg_targets = {
            n.csg.target
            for n in scene.nodes
            if n.visible > 0.0 and n.csg and n.csg.target and n.csg.op in ("smooth_union", "smin", "subtract", "diff", "intersect", "union")
        }

        counts = [int(np.sum(masks == (i + 1))) for i in range(len(scene.nodes))]
        node_audits: list[NodeAudit] = []
        visible_n = 0
        occluded_n = 0
        for i, n in enumerate(scene.nodes):
            px_count = counts[i]
            mat = scene.materials[n.material] if (n.material is not None and 0 <= n.material < len(scene.materials)) else None
            mat_opacity = mat.opacity if mat is not None else 1.0
            is_soft_ambient = n.type == "gaussian2d" and mat_opacity <= 0.4
            is_csg_consumed = n.id in csg_targets
            is_occ = (
                n.visible > 0.0
                and px_count == 0
                and n.type != "bg_grad"
                and not is_csg_consumed
                and not is_soft_ambient
            )
            if n.visible > 0.0 and px_count > 0:
                visible_n += 1
            if is_occ:
                occluded_n += 1
            node_audits.append(
                NodeAudit(
                    node_id=n.id,
                    node_index=i + 1,
                    primitive=n.type,
                    visible_pixels=px_count,
                    occluded=is_occ,
                    contrast_ratio=contrasts.get(n.id),
                )
            )

        entropy = round(_image_entropy(rgba), 3)
        coverage = round(float(np.mean(masks > 0)), 4)
        contrast_min = min(contrasts.values()) if contrasts else None
        is_blank = (entropy < 0.08 and len(scene.nodes) > 0) or (len(scene.nodes) == 0)

        if contrast_min is not None and contrast_min < 3.0:
            warnings.append(f"Low text contrast detected (min WCAG ratio = {contrast_min:.2f}).")
        if occluded_n > 0:
            occ_ids = [na.node_id for na in node_audits if na.occluded]
            warnings.append(f"{occluded_n} node(s) fully occluded or out-of-frame: {', '.join(occ_ids)}.")

        audit = AuditReport(
            render_device=str(raw["backend_used"]),
            aux_ml_device=self._resolve_aux_label(),
            render_ms=round(float(raw["render_ms"]), 3),
            width=w,
            height=h,
            nodes_total=len(scene.nodes),
            nodes_visible=visible_n,
            nodes_occluded=occluded_n,
            image_entropy=entropy,
            coverage_ratio=coverage,
            contrast_min=contrast_min,
            is_blank_or_collapsed=is_blank,
            passed=(not is_blank),
            warnings=warnings,
            node_audits=node_audits,
        )

        svg_str = export_svg(scene, w, h) if include_svg else None
        result = RenderResult(
            width=w,
            height=h,
            rgba=rgba,
            depth=depth,
            normals=raw["normals"],
            masks=masks,
            scene=scene,
            audit=audit,
            svg=svg_str,
            warnings=warnings,
        )
        if cache_key is not None and self.cache_max_entries > 0:
            with self._cache_lock:
                self._render_cache[cache_key] = self._clone_result(result)
                self._render_cache.move_to_end(cache_key)
                while len(self._render_cache) > self.cache_max_entries:
                    self._render_cache.popitem(last=False)
        return result

    def render_stream(
        self,
        scene_or_raw: SceneGraph | dict | str,
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        device: Optional[str] = None,
    ) -> Iterator[RenderResult]:
        """Yield progressive frames adding nodes in ascending painter (z, order) sequence."""
        scene, _ = heal_scene(scene_or_raw)
        dev = validate_device_name(device or self.render_device)
        order = sorted(range(len(scene.nodes)), key=lambda i: (scene.nodes[i].z, i))
        enabled: set[int] = set()
        for idx in order:
            enabled.add(idx)
            step_data = scene.model_dump()
            for i, nd in enumerate(step_data["nodes"]):
                nd["visible"] = scene.nodes[i].visible if i in enabled else 0.0
            yield self.render(step_data, width=width, height=height, device=dev)

    def save_timelapse_gif(
        self,
        scene_or_raw: SceneGraph | dict | str,
        out_gif: str | Path,
        *,
        width: int = 480,
        height: Optional[int] = None,
        frame_ms: int = 180,
        hold_final_ms: int = 1100,
        device: Optional[str] = None,
    ) -> Path:
        scene, _ = heal_scene(scene_or_raw)
        w_clamped = max(MIN_DIM, min(MAX_DIM, int(width)))
        aspect = scene.meta.width / max(scene.meta.height, 1)
        h = max(MIN_DIM, min(MAX_DIM, int(height))) if height is not None else max(MIN_DIM, min(MAX_DIM, int(round(w_clamped / aspect))))
        frame_ms = max(20, int(frame_ms))
        hold_final_ms = max(20, int(hold_final_ms))
        order = sorted(range(len(scene.nodes)), key=lambda i: (scene.nodes[i].z, i))
        if len(order) > 120:
            step_idxs = sorted({int(round(i * (len(order) - 1) / 119)) for i in range(120)})
            checkpoints = set(step_idxs)
        else:
            checkpoints = set(range(len(order)))
        frames: list[Image.Image] = []
        enabled: set[int] = set()
        for step_pos, idx in enumerate(order):
            enabled.add(idx)
            if step_pos not in checkpoints:
                continue
            step_data = scene.model_dump()
            for i, nd in enumerate(step_data["nodes"]):
                nd["visible"] = scene.nodes[i].visible if i in enabled else 0.0
            res = self.render(step_data, width=w_clamped, height=h, device=device)
            frames.append(Image.fromarray(res.rgba, mode="RGBA").convert("P", palette=Image.Palette.ADAPTIVE, colors=256))
        if not frames:
            frames.append(Image.new("P", (w_clamped, h)))
        durations = [frame_ms] * len(frames)
        durations[-1] = hold_final_ms
        out_path = Path(out_gif)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(
            out_path,
            format="GIF",
            save_all=True,
            append_images=frames[1:],
            duration=durations,
            loop=0,
            optimize=True,
        )
        return out_path
