"""Hybrid non-destructive image editor preserving untouched pixels bit-identically."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageFilter

from ..engine.numpy_backend import parse_color_rgba
from ..engine.router import GraphAxisEngine
from ..img2graph.metrics import compute_psnr, oklch_to_rgb_array, rgb_to_oklch_array
from ..img2graph.segmenter import SegmentationResult, segment_image, select_regions_by_query
from ..ir.schema import SceneGraph
from .inpaint import inpaint_harmonic_patch


ALLOWED_EDIT_OPS = frozenset({"recolor", "relight", "bokeh", "replace_bg", "inpaint", "warp", "overlay"})
_OP_ALIASES: dict[str, str] = {
    "tint": "recolor",
    "color_shift": "recolor",
    "hue_shift": "recolor",
}
_EDIT_FLOAT_FIELDS = (
    "strength",
    "exposure",
    "warmth",
    "contrast",
    "hue_shift",
    "saturation",
    "blur_radius",
    "dx",
    "dy",
    "scale",
    "rot_deg",
    "feather_px",
    "tolerance",
)


def edit_ops_reference() -> str:
    """Return a compact, canonical EditOp JSON schema for LLMs and agents."""
    return (
        "EditOp JSON (use exact key 'color', NOT 'to'; optional 'query' selects regions without SAM/DINO):\n"
        "- recolor: {op:'recolor', query?:'green grass', regions:[0,1] or ['R0','R1'], position?, color:'#hex', "
        "source_color?:'#hex', tolerance?:0.30, strength?:1.0, feather_px?:2.5}\n"
        "- relight: {op:'relight', query?, regions?, exposure?:0.0, warmth?:0.0, contrast?:1.0, "
        "hue_shift?:0.0, saturation?:1.0, color?:'#hex', strength?:1.0}\n"
        "- bokeh: {op:'bokeh', query?, regions:[fg_ids], blur_radius?:10.0}\n"
        "- replace_bg: {op:'replace_bg', query?, regions:[fg_ids] OR (source_color:'#hex', tolerance?:0.30), bg_color?:'#hex', bg_scene?:'.gax'}\n"
        "- inpaint: {op:'inpaint', query?, regions:[hole_ids]}\n"
        "- warp: {op:'warp', query?, regions:[id], dx?:0, dy?:0, scale?:1, rot_deg?:0}\n"
        "- overlay: {op:'overlay', overlay_scene:'.gax'}"
    )


def _parse_region_id(raw: Any) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"Invalid region id: {raw!r}")
    if isinstance(raw, int):
        return raw
    s = str(raw).strip()
    if s and (s[0] == "r" or s[0] == "R"):
        s = s[1:]
    return int(s)


@dataclass
class EditOp:
    op: str  # recolor | relight | bokeh | replace_bg | inpaint | warp | overlay
    regions: Optional[list[int]] = None
    position: Optional[str] = None
    query: Optional[str] = None
    color: Optional[str] = None
    source_color: Optional[str] = None
    tolerance: float = 0.0
    strength: float = 1.0
    exposure: float = 0.0
    warmth: float = 0.0
    contrast: float = 1.0
    hue_shift: float = 0.0
    saturation: float = 1.0
    blur_radius: float = 10.0
    dx: float = 0.0
    dy: float = 0.0
    scale: float = 1.0
    rot_deg: float = 0.0
    auto_inpaint: bool = True
    feather_px: float = 2.5
    overlay_scene: Optional[SceneGraph | dict[str, Any] | str] = None
    bg_scene: Optional[SceneGraph | dict[str, Any] | str] = None
    bg_color: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EditOp":
        """Safely construct an EditOp from untrusted LLM/HTTP/MCP JSON dicts."""
        if not isinstance(data, dict):
            raise ValueError(f"EditOp must be a dict, got {type(data).__name__}.")
        op_name = str(data.get("op", "")).strip().lower()
        op_name = _OP_ALIASES.get(op_name, op_name)
        if op_name not in ALLOWED_EDIT_OPS:
            raise ValueError(
                f"Unsupported EditOp '{op_name}'. Allowed: {sorted(ALLOWED_EDIT_OPS)}. "
                f"Aliases: {sorted(_OP_ALIASES.keys())}."
            )

        kwargs: dict[str, Any] = {"op": op_name}
        raw_regions = data.get("regions")
        if raw_regions is None and data.get("region") is not None:
            raw_regions = [data["region"]]
        if raw_regions is not None:
            if not isinstance(raw_regions, list):
                raise ValueError("'regions' must be a list of integers or 'R0'..'RN' ids.")
            kwargs["regions"] = [_parse_region_id(r) for r in raw_regions]

        color_val = data.get("color")
        for alias in ("to", "target_color", "new_color", "hex"):
            if color_val is None and data.get(alias) is not None:
                color_val = data[alias]
        if color_val is not None:
            kwargs["color"] = str(color_val)

        src_val = data.get("source_color")
        for alias in ("from", "from_color", "match_color"):
            if src_val is None and data.get(alias) is not None:
                src_val = data[alias]
        if src_val is not None:
            kwargs["source_color"] = str(src_val)

        bg_val = data.get("bg_color")
        for alias in ("target_bg", "background_color"):
            if bg_val is None and data.get(alias) is not None:
                bg_val = data[alias]
        if bg_val is not None:
            kwargs["bg_color"] = str(bg_val)

        if data.get("position") is not None:
            kwargs["position"] = str(data["position"])
        q_val = data.get("query")
        for alias in ("semantic_query", "target"):
            if q_val is None and data.get(alias) is not None:
                q_val = data[alias]
        if q_val is not None and str(q_val).strip():
            kwargs["query"] = str(q_val).strip()[:256]
        if "auto_inpaint" in data and data["auto_inpaint"] is not None:
            kwargs["auto_inpaint"] = bool(data["auto_inpaint"])
        for ffield in _EDIT_FLOAT_FIELDS:
            raw_fv = data.get(ffield)
            if raw_fv is None and ffield == "hue_shift":
                for alias in ("hue", "hue_deg"):
                    if data.get(alias) is not None:
                        raw_fv = data[alias]
                        break
            elif raw_fv is None and ffield == "saturation" and data.get("sat") is not None:
                raw_fv = data["sat"]
            if raw_fv is not None:
                try:
                    fv = float(raw_fv)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Invalid float for EditOp.{ffield}: {raw_fv!r}") from exc
                if not math.isfinite(fv):
                    raise ValueError(f"Non-finite float for EditOp.{ffield}: {fv}")
                kwargs[ffield] = fv
        for sc_field in ("overlay_scene", "bg_scene"):
            if sc_field in data and data[sc_field] is not None:
                kwargs[sc_field] = data[sc_field]
        return cls(**kwargs)


@dataclass
class EditResult:
    rgba: np.ndarray
    segmentation: SegmentationResult
    edited_mask: np.ndarray
    untouched_preserved_ratio: float
    psnr_untouched: float
    edit_ms: float
    warnings: list[str] = field(default_factory=list)


def _feather_mask(mask_bool: np.ndarray, radius: float) -> np.ndarray:
    if radius <= 0.2:
        return mask_bool.astype(np.float32)
    pil_m = Image.fromarray((mask_bool.astype(np.uint8) * 255), mode="L")
    blurred = pil_m.filter(ImageFilter.GaussianBlur(radius=float(radius)))
    return np.asarray(blurred, dtype=np.float32) / 255.0


class HybridImageEditor:
    """Applies deterministic graph + OKLCH + harmonic edits over segmented regions."""

    def __init__(self, rgba: np.ndarray, *, n_regions: int = 16, segmentation: Optional[SegmentationResult] = None) -> None:
        arr = np.asarray(rgba).copy()
        if arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)
        if arr.dtype != np.uint8:
            arr = (np.nan_to_num(np.clip(arr.astype(np.float32), 0.0, 1.0), nan=0.0) * 255.0 + 0.5).astype(np.uint8)
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = np.repeat(arr, 3, axis=2)
        if arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=2)
        self.original = arr
        self.seg = segmentation or segment_image(arr, n_regions=n_regions)

    def _resolve_mask(self, op: EditOp) -> np.ndarray:
        if op.regions is None and op.position is None:
            return np.zeros((self.seg.height, self.seg.width), dtype=bool)
        rids = select_regions_by_query(
            self.seg,
            region_ids=op.regions,
            position=op.position,
        )
        return self.seg.mask_for(rids)

    def apply(self, ops: list[EditOp], *, device: str = "auto", llm_client: Optional[Any] = None) -> EditResult:
        start = time.perf_counter()
        cur = self.original.copy()
        h, w = cur.shape[:2]
        total_edited = np.zeros((h, w), dtype=bool)
        warnings: list[str] = []
        engine = GraphAxisEngine(device=device)

        resolved_ops: list[EditOp] = []
        for raw_op in ops:
            if raw_op.query and raw_op.regions is None and raw_op.position is None and raw_op.op.lower() != "overlay":
                from dataclasses import replace as _dc_replace
                from ..understand.semantic_select import select_regions_semantic

                sel = select_regions_semantic(self.seg, raw_op.query, llm_client=llm_client)
                updates: dict[str, Any] = {"regions": sel.region_ids}
                if raw_op.source_color is None and sel.source_color and raw_op.op.lower() in ("recolor", "replace_bg"):
                    updates["source_color"] = sel.source_color
                    if float(raw_op.tolerance) <= 0.0:
                        updates["tolerance"] = sel.tolerance
                resolved_ops.append(_dc_replace(raw_op, **updates))
                if not sel.region_ids:
                    warnings.append(f"semantic query '{raw_op.query}' matched 0 regions ({sel.method}).")
            else:
                resolved_ops.append(raw_op)

        for op in resolved_ops:
            kind = op.op.lower()
            if kind == "recolor":
                if not op.color:
                    warnings.append("recolor: missing 'color' parameter; defaulted to #38bdf8.")
                if op.source_color:
                    mask_b = (
                        self._resolve_mask(op)
                        if (op.regions is not None or op.position is not None)
                        else np.ones((h, w), dtype=bool)
                    )
                else:
                    mask_b = self._resolve_mask(op)
                if not np.any(mask_b):
                    warnings.append(f"recolor skipped: empty region mask (regions={op.regions}, pos={op.position}).")
                    continue
                target_rgba = parse_color_rgba(op.color or "#38bdf8", [], (0.22, 0.74, 0.97, 1.0))
                target_ok = rgb_to_oklch_array(target_rgba[:3][None, None, :])[0, 0]
                ok = rgb_to_oklch_array(cur[..., :3])
                alpha_m = _feather_mask(mask_b, op.feather_px) * float(np.clip(op.strength, 0.0, 1.0))
                if op.source_color:
                    src_rgba = parse_color_rgba(op.source_color, [], (0.3, 0.6, 0.3, 1.0))
                    src_rgb = src_rgba[:3][None, None, :]
                    pix_rgb = cur[..., :3].astype(np.float32) / 255.0
                    dist_rgb = np.linalg.norm(pix_rgb - src_rgb, axis=-1) / math.sqrt(3.0)
                    tol = float(op.tolerance) if float(op.tolerance) > 0.0 else 0.30
                    tol = max(0.02, min(1.0, tol))
                    # Smooth falloff inside tolerance; strictly 0 outside so white/black panels stay untouched
                    color_gate = np.clip((tol - dist_rgb) / max(tol * 0.45, 0.02), 0.0, 1.0)
                    alpha_m = alpha_m * color_gate
                    if not np.any(alpha_m > 1e-3):
                        warnings.append(
                            f"recolor skipped: no pixels matched source_color={op.source_color} within tolerance={tol:.2f}."
                        )
                        continue
                # Preserve pixel L (real shading/folds/texture), transfer C and H toward target
                new_ok = ok.copy()
                new_ok[..., 1] = ok[..., 1] * (1.0 - alpha_m) + (target_ok[1] * 0.85 + ok[..., 1] * 0.15) * alpha_m
                # Shortest angular interpolation for hue
                dh = ((target_ok[2] - ok[..., 2] + 540.0) % 360.0) - 180.0
                new_ok[..., 2] = (ok[..., 2] + dh * alpha_m) % 360.0
                rgb_new = (np.clip(oklch_to_rgb_array(new_ok), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                cur[..., :3] = np.where((alpha_m > 1e-3)[..., None], rgb_new, cur[..., :3])
                total_edited |= alpha_m > 1e-3

            elif kind == "relight":
                if (
                    abs(float(op.exposure)) < 1e-4
                    and abs(float(op.warmth)) < 1e-4
                    and abs(float(op.contrast) - 1.0) < 1e-4
                    and abs(float(op.hue_shift)) < 0.01
                    and abs(float(op.saturation) - 1.0) < 0.005
                    and op.color is None
                ):
                    warnings.append("relight: no non-neutral lighting/hue/color parameters provided.")
                mask_b = self._resolve_mask(op) if (op.regions is not None or op.position is not None) else np.ones((h, w), dtype=bool)
                alpha_m = _feather_mask(mask_b, op.feather_px) * float(np.clip(op.strength, 0.0, 1.0))
                rgb_f = cur[..., :3].astype(np.float32) / 255.0
                gain = 2.0 ** float(op.exposure)
                lit = (rgb_f * gain - 0.5) * float(op.contrast) + 0.5
                warm = float(op.warmth) * 0.15
                lit[..., 0] += warm
                lit[..., 2] -= warm
                lit = np.clip(lit, 0.0, 1.0)
                if abs(float(op.hue_shift)) > 0.01 or abs(float(op.saturation) - 1.0) > 0.005:
                    ok_l = rgb_to_oklch_array((lit * 255.0 + 0.5).astype(np.uint8))
                    ok_l[..., 1] = np.clip(ok_l[..., 1] * max(0.0, float(op.saturation)), 0.0, 0.45)
                    ok_l[..., 2] = (ok_l[..., 2] + float(op.hue_shift)) % 360.0
                    lit = np.clip(oklch_to_rgb_array(ok_l), 0.0, 1.0)
                if op.color is not None:
                    tint_rgb = parse_color_rgba(op.color, [], (1.0, 0.85, 0.7, 1.0))[:3][None, None, :]
                    lit = np.clip(lit * 0.65 + tint_rgb * 0.35, 0.0, 1.0)
                blend = rgb_f * (1.0 - alpha_m[..., None]) + lit * alpha_m[..., None]
                cur[..., :3] = np.where(
                    (alpha_m > 1e-3)[..., None],
                    (np.clip(blend, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8),
                    cur[..., :3],
                )
                total_edited |= alpha_m > 1e-3

            elif kind == "bokeh":
                fg_mask = self._resolve_mask(op)
                if not np.any(fg_mask):
                    warnings.append("bokeh: no foreground mask resolved; blurring entire frame slightly.")
                bg_mask = ~fg_mask
                blurred = np.asarray(
                    Image.fromarray(cur[..., :3], mode="RGB").filter(ImageFilter.GaussianBlur(radius=float(max(0.5, op.blur_radius)))),
                    dtype=np.float32,
                )
                bg_w = _feather_mask(bg_mask, op.feather_px)[..., None]
                orig_f = cur[..., :3].astype(np.float32)
                comp = orig_f * (1.0 - bg_w) + blurred * bg_w
                cur[..., :3] = np.where(bg_w > 1e-3, np.clip(comp + 0.5, 0, 255).astype(np.uint8), cur[..., :3])
                total_edited |= (bg_w[..., 0] > 1e-3)

            elif kind == "replace_bg":
                if op.regions is not None or op.position is not None:
                    fg_mask = self._resolve_mask(op)
                elif op.source_color:
                    src_rgba = parse_color_rgba(op.source_color, [], (0.3, 0.6, 0.3, 1.0))
                    src_rgb = src_rgba[:3][None, None, :]
                    pix_rgb = cur[..., :3].astype(np.float32) / 255.0
                    dist_rgb = np.linalg.norm(pix_rgb - src_rgb, axis=-1) / math.sqrt(3.0)
                    tol = float(op.tolerance) if float(op.tolerance) > 0.0 else 0.30
                    tol = max(0.02, min(1.0, tol))
                    fg_mask = dist_rgb > tol
                else:
                    fg_mask = np.zeros((h, w), dtype=bool)
                if not np.any(fg_mask) and not op.source_color:
                    warnings.append("replace_bg skipped: no foreground region or source_color selected.")
                    continue
                if op.bg_scene is not None:
                    bg_rgba = engine.render(op.bg_scene, width=w, height=h).rgba[..., :3].astype(np.float32)
                else:
                    col = parse_color_rgba(op.bg_color or op.color or "#0f172a", [], (0.06, 0.09, 0.16, 1.0))[:3] * 255.0
                    bg_rgba = np.broadcast_to(col[None, None, :], (h, w, 3)).astype(np.float32)
                fg_w = _feather_mask(fg_mask, op.feather_px)[..., None]
                comp = bg_rgba * (1.0 - fg_w) + cur[..., :3].astype(np.float32) * fg_w
                cur[..., :3] = np.where(fg_w < 0.999, np.clip(comp + 0.5, 0, 255).astype(np.uint8), cur[..., :3])
                total_edited |= (fg_w[..., 0] < 0.999)

            elif kind == "inpaint":
                mask_b = self._resolve_mask(op)
                if not np.any(mask_b):
                    warnings.append("inpaint skipped: empty region mask.")
                    continue
                cur = inpaint_harmonic_patch(cur, mask_b)
                total_edited |= mask_b

            elif kind == "warp":
                mask_b = self._resolve_mask(op)
                if not np.any(mask_b):
                    warnings.append("warp skipped: empty region mask.")
                    continue
                aspect = w / max(h, 1)
                # Center of region in pixels
                ys_i, xs_i = np.where(mask_b)
                cx_px = float(xs_i.mean())
                cy_px = float(ys_i.mean())
                dx_px = float(op.dx) * (w / (2.0 * aspect))
                dy_px = -float(op.dy) * (h / 2.0)

                base = inpaint_harmonic_patch(cur, mask_b) if op.auto_inpaint else cur.copy()
                fg_layer = np.zeros((h, w, 4), dtype=np.uint8)
                fg_layer[..., :3] = cur[..., :3]
                fg_layer[..., 3] = (_feather_mask(mask_b, op.feather_px) * 255.0 + 0.5).astype(np.uint8)

                # Build inverse affine transform for PIL Image.transform
                rad = math.radians(float(op.rot_deg)) if math.isfinite(float(op.rot_deg)) else 0.0
                raw_scale = float(op.scale) if math.isfinite(float(op.scale)) else 1.0
                if abs(raw_scale) < 0.05:
                    warnings.append(f"warp scale={raw_scale} clamped to >=0.05.")
                inv_s = 1.0 / max(abs(raw_scale), 0.05)
                c, s = math.cos(rad) * inv_s, math.sin(rad) * inv_s
                tx_c = cx_px + dx_px
                ty_c = cy_px + dy_px
                # Map destination (x, y) -> source (u, v)
                a, b_c = c, s
                d, e = -s, c
                c_off = cx_px - a * tx_c - b_c * ty_c
                f_off = cy_px - d * tx_c - e * ty_c
                warped = Image.fromarray(fg_layer, mode="RGBA").transform(
                    (w, h),
                    Image.Transform.AFFINE,
                    (a, b_c, c_off, d, e, f_off),
                    resample=Image.Resampling.BILINEAR,
                )
                comp = Image.alpha_composite(Image.fromarray(base, mode="RGBA"), warped)
                cur = np.asarray(comp, dtype=np.uint8).copy()
                warped_alpha = np.asarray(warped)[..., 3] > 2
                total_edited |= mask_b | warped_alpha

            elif kind == "overlay":
                if op.overlay_scene is None:
                    warnings.append("overlay skipped: missing overlay_scene.")
                    continue
                res_ov = engine.render(op.overlay_scene, width=w, height=h)
                # Keep only pixels touched by overlay nodes (mask > 0) for clean transparent compositing
                ov_arr = res_ov.rgba.copy()
                ov_hit = res_ov.masks > 0
                # Preserve anti-aliased text/shape alpha only where overlay drew
                ov_arr[..., 3] = np.where(ov_hit, 255, 0).astype(np.uint8)
                base_pil = Image.fromarray(cur, mode="RGBA")
                ov_pil = Image.fromarray(ov_arr, mode="RGBA")
                cur = np.asarray(Image.alpha_composite(base_pil, ov_pil), dtype=np.uint8).copy()
                total_edited |= ov_hit
                if res_ov.audit.contrast_min is not None and res_ov.audit.contrast_min < 4.5:
                    warnings.append(f"overlay low text contrast: {res_ov.audit.contrast_min:.2f}")
            else:
                warnings.append(f"Unknown edit op '{op.op}'.")

        untouched = ~total_edited
        if np.any(untouched):
            exact_eq = np.all(cur[..., :3][untouched] == self.original[..., :3][untouched], axis=-1)
            preserved_ratio = float(np.mean(exact_eq))
            psnr_un = compute_psnr(
                np.where(untouched[..., None], self.original[..., :3], 0),
                np.where(untouched[..., None], cur[..., :3], 0),
            )
        else:
            preserved_ratio = 1.0
            psnr_un = 100.0

        edit_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return EditResult(
            rgba=cur,
            segmentation=self.seg,
            edited_mask=total_edited,
            untouched_preserved_ratio=round(preserved_ratio, 6),
            psnr_untouched=psnr_un,
            edit_ms=edit_ms,
            warnings=warnings,
        )
