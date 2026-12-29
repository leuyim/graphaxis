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
from ..img2graph.point_mask import _edge_magnitude, _fill_interior_holes, rasterize_polygon_mask, segment_by_points
from ..img2graph.segmenter import SegmentationResult, segment_image, select_regions_by_query
from ..ir.schema import SceneGraph
from .inpaint import inpaint_harmonic_patch


ALLOWED_EDIT_OPS = frozenset({"recolor", "relight", "bokeh", "replace_bg", "inpaint", "warp", "overlay"})
_OP_ALIASES: dict[str, str] = {
    "tint": "recolor",
    "color_shift": "recolor",
    "hue_shift": "recolor",
    "replace_color": "recolor",
    "change_color": "recolor",
    "swap_color": "recolor",
    "recolor_region": "recolor",
    "fill_color": "recolor",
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


_KNOWN_EDIT_KEYS = frozenset({
    "op",
    "regions",
    "region",
    "position",
    "query",
    "semantic_query",
    "target",
    "color",
    "to",
    "target_color",
    "new_color",
    "hex",
    "source_color",
    "from",
    "from_color",
    "match_color",
    "bg_color",
    "target_bg",
    "background_color",
    "roi_box",
    "bbox",
    "roi",
    "box",
    "roi_ellipse",
    "roi_circle",
    "roi_shape",
    "ellipse",
    "circle",
    "roi_polygon",
    "polygon",
    "roi_poly",
    "contour",
    "point_prompt",
    "points",
    "point",
    "positive_points",
    "click",
    "negative_points",
    "neg_points",
    "exclude_points",
    "point_threshold",
    "auto_inpaint",
    "overlay_scene",
    "bg_scene",
    "hue",
    "hue_deg",
    "sat",
    *_EDIT_FLOAT_FIELDS,
})


def edit_ops_reference() -> str:
    """Return a compact, canonical EditOp JSON schema for LLMs and agents."""
    return (
        "EditOp JSON (use exact key 'color', NOT 'to'; call 'understand' first for objects[]/edit_targets/roi_ellipse/polygon_norm):\n"
        "- recolor: {op:'recolor', query?, regions:[0,1], point_prompt?:[[x,y]], negative_points?:[[x,y]], "
        "roi_polygon?:[[x,y],...], roi_ellipse?:[cx,cy,rx,ry], roi_box?:[x1,y1,x2,y2], roi_shape?:'ellipse'|'rect', "
        "color:'#hex', source_color?:'#hex', tolerance?:0.30, point_threshold?:0.28, strength?:1.0, feather_px?:2.5}\n"
        "- relight: {op:'relight', query?, regions?, point_prompt?, roi_polygon?, roi_ellipse?, roi_box?, exposure?:0.0, warmth?:0.0, contrast?:1.0, "
        "hue_shift?:0.0, saturation?:1.0, color?:'#hex', strength?:1.0}\n"
        "- bokeh: {op:'bokeh', query?, regions:[fg_ids], point_prompt?, roi_polygon?, roi_ellipse?, roi_box?, blur_radius?:10.0}\n"
        "- replace_bg: {op:'replace_bg', query?, regions:[fg_ids] OR point_prompt? OR (source_color:'#hex', tolerance?:0.30), roi_polygon?, roi_ellipse?, roi_box?, bg_color?:'#hex', bg_scene?:'.gax'}\n"
        "- inpaint: {op:'inpaint', query?, regions:[hole_ids], point_prompt?, roi_polygon?, roi_ellipse?, roi_box?}\n"
        "- warp: {op:'warp', query?, regions:[id], point_prompt?, roi_polygon?, roi_ellipse?, roi_box?, dx?:0, dy?:0, scale?:1, rot_deg?:0}\n"
        "- overlay: {op:'overlay', overlay_scene:'.gax'}"
    )


def _parse_polygon(raw: Any) -> list[list[float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) < 3 or len(raw) > 256:
        raise ValueError("roi_polygon must contain between 3 and 256 [x, y] vertices.")
    out: list[list[float]] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"Invalid polygon vertex: {item!r}")
        fx, fy = float(item[0]), float(item[1])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError(f"Non-finite polygon vertex: {item!r}")
        out.append([fx, fy])
    return out


def _parse_points(raw: Any) -> list[list[float]]:
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError("points must be a non-empty list of [x, y] coordinates.")
    # Allow single point [x, y] shortcut
    if len(raw) == 2 and isinstance(raw[0], (int, float)) and isinstance(raw[1], (int, float)):
        raw = [raw]
    if len(raw) > 32:
        raise ValueError("At most 32 points are allowed.")
    out: list[list[float]] = []
    for item in raw:
        if isinstance(item, dict) and "x" in item and "y" in item:
            fx, fy = float(item["x"]), float(item["y"])
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            fx, fy = float(item[0]), float(item[1])
        else:
            raise ValueError(f"Invalid point coordinate: {item!r}")
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError(f"Non-finite point coordinate: {item!r}")
        out.append([fx, fy])
    return out


def _parse_roi_ellipse(raw: Any, *, is_circle: bool = False) -> list[float]:
    if isinstance(raw, dict):
        if is_circle and all(k in raw for k in ("cx", "cy", "r")):
            vals = [raw["cx"], raw["cy"], raw["r"], raw["r"]]
        elif all(k in raw for k in ("cx", "cy", "rx", "ry")):
            vals = [raw["cx"], raw["cy"], raw["rx"], raw["ry"]]
        elif all(k in raw for k in ("cx", "cy", "r")):
            vals = [raw["cx"], raw["cy"], raw["r"], raw["r"]]
        else:
            raise ValueError("roi_ellipse dict must contain {cx,cy,rx,ry} (or {cx,cy,r} for roi_circle).")
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = list(raw)
    elif isinstance(raw, (list, tuple)) and len(raw) == 3:
        vals = [raw[0], raw[1], raw[2], raw[2]]
    else:
        raise ValueError("roi_ellipse must be [cx,cy,rx,ry] (or [cx,cy,r] for roi_circle).")
    out: list[float] = []
    for item in vals:
        fv = float(item)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float in roi_ellipse: {item!r}")
        out.append(fv)
    if out[2] <= 1e-6 or out[3] <= 1e-6:
        raise ValueError(f"Degenerate roi_ellipse with non-positive radii: {out}")
    return out


def _roi_ellipse_mask(roi_ellipse: list[float], w: int, h: int) -> np.ndarray:
    cx, cy, rx, ry = roi_ellipse
    if max(abs(v) for v in roi_ellipse) <= 1.5:
        pcx, pcy = cx * max(w - 1, 1), cy * max(h - 1, 1)
        prx, pry = rx * max(w - 1, 1), ry * max(h - 1, 1)
    else:
        pcx, pcy, prx, pry = cx, cy, rx, ry
    yy, xx = np.ogrid[:h, :w]
    return ((xx - pcx) / max(prx, 1e-3)) ** 2 + ((yy - pcy) / max(pry, 1e-3)) ** 2 <= 1.0


def _effective_roi_mask(
    roi_box: Optional[list[float]],
    roi_ellipse: Optional[list[float]],
    roi_shape: Optional[str],
    w: int,
    h: int,
    roi_polygon: Optional[list[list[float]]] = None,
) -> Optional[np.ndarray]:
    mask: Optional[np.ndarray] = None
    if roi_ellipse is not None:
        mask = _roi_ellipse_mask(roi_ellipse, w, h)
    elif roi_box is not None:
        if (roi_shape or "").strip().lower() in ("ellipse", "circle", "oval", "round"):
            x1, y1, x2, y2 = roi_box
            cx = (x1 + x2) * 0.5
            cy = (y1 + y2) * 0.5
            rx = max(abs(x2 - x1) * 0.5, 1e-4)
            ry = max(abs(y2 - y1) * 0.5, 1e-4)
            mask = _roi_ellipse_mask([cx, cy, rx, ry], w, h)
        else:
            mask = _roi_mask(roi_box, w, h)
    if roi_polygon is not None:
        poly_m = rasterize_polygon_mask(roi_polygon, w, h)
        mask = poly_m if mask is None else (mask & poly_m)
    return mask


def _parse_roi_box(raw: Any) -> list[float]:
    if isinstance(raw, dict):
        if all(k in raw for k in ("x1", "y1", "x2", "y2")):
            vals = [raw["x1"], raw["y1"], raw["x2"], raw["y2"]]
        elif all(k in raw for k in ("x", "y", "w", "h")):
            x = float(raw["x"])
            y = float(raw["y"])
            vals = [x, y, x + float(raw["w"]), y + float(raw["h"])]
        else:
            raise ValueError("roi_box dict must contain {x1,y1,x2,y2} or {x,y,w,h}.")
    elif isinstance(raw, (list, tuple)) and len(raw) == 4:
        vals = list(raw)
    else:
        raise ValueError("roi_box must be [x1, y1, x2, y2] (normalized 0..1 or pixels) or {x1,y1,x2,y2}.")
    out: list[float] = []
    for item in vals:
        fv = float(item)
        if not math.isfinite(fv):
            raise ValueError(f"Non-finite float in roi_box: {item!r}")
        out.append(fv)
    if abs(out[2] - out[0]) < 1e-6 or abs(out[3] - out[1]) < 1e-6:
        raise ValueError(f"Degenerate roi_box with zero area: {out}")
    return out


def _roi_mask(roi_box: list[float], w: int, h: int) -> np.ndarray:
    x1, y1, x2, y2 = roi_box
    if max(abs(v) for v in roi_box) <= 1.05:
        px1, px2 = x1 * w, x2 * w
        py1, py2 = y1 * h, y2 * h
    else:
        px1, px2 = x1, x2
        py1, py2 = y1, y2
    ix0 = max(0, min(w, int(round(min(px1, px2)))))
    ix1 = max(0, min(w, int(round(max(px1, px2)))))
    iy0 = max(0, min(h, int(round(min(py1, py2)))))
    iy1 = max(0, min(h, int(round(max(py1, py2)))))
    m = np.zeros((h, w), dtype=bool)
    if ix1 > ix0 and iy1 > iy0:
        m[iy0:iy1, ix0:ix1] = True
    return m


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
    roi_box: Optional[list[float]] = None
    roi_ellipse: Optional[list[float]] = None
    roi_polygon: Optional[list[list[float]]] = None
    roi_shape: Optional[str] = None
    point_prompt: Optional[list[list[float]]] = None
    negative_points: Optional[list[list[float]]] = None
    point_threshold: float = 0.28
    unknown_keys: list[str] = field(default_factory=list)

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
        for roi_alias in ("roi_box", "bbox", "roi", "box"):
            if data.get(roi_alias) is not None:
                kwargs["roi_box"] = _parse_roi_box(data[roi_alias])
                break
        for ell_alias, is_circ in (("roi_ellipse", False), ("ellipse", False), ("roi_circle", True), ("circle", True)):
            if data.get(ell_alias) is not None:
                kwargs["roi_ellipse"] = _parse_roi_ellipse(data[ell_alias], is_circle=is_circ)
                break
        if data.get("roi_shape") is not None:
            kwargs["roi_shape"] = str(data["roi_shape"]).strip().lower()
        for poly_alias in ("roi_polygon", "polygon", "roi_poly", "contour"):
            if data.get(poly_alias) is not None:
                kwargs["roi_polygon"] = _parse_polygon(data[poly_alias])
                break
        for pt_alias in ("point_prompt", "points", "point", "positive_points", "click"):
            if data.get(pt_alias) is not None:
                kwargs["point_prompt"] = _parse_points(data[pt_alias])
                break
        for neg_alias in ("negative_points", "neg_points", "exclude_points"):
            if data.get(neg_alias) is not None:
                kwargs["negative_points"] = _parse_points(data[neg_alias])
                break
        if data.get("point_threshold") is not None:
            pt_thr = float(data["point_threshold"])
            if not math.isfinite(pt_thr):
                raise ValueError(f"Non-finite float for point_threshold: {pt_thr}")
            kwargs["point_threshold"] = max(0.05, min(1.0, pt_thr))
        unknown = sorted(str(k) for k in data.keys() if k not in _KNOWN_EDIT_KEYS)
        if unknown:
            kwargs["unknown_keys"] = unknown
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

    def _resolve_mask(self, op: EditOp, cur_rgba: Optional[np.ndarray] = None) -> np.ndarray:
        roi_m = _effective_roi_mask(
            op.roi_box, op.roi_ellipse, op.roi_shape, self.seg.width, self.seg.height, roi_polygon=op.roi_polygon
        )
        if op.point_prompt:
            pm = segment_by_points(
                cur_rgba if cur_rgba is not None else self.original,
                op.point_prompt,
                negative_points=op.negative_points,
                roi_box=op.roi_box,
                threshold=op.point_threshold,
            )
            m_pt = pm.mask
            if roi_m is not None:
                m_pt = m_pt & roi_m
            return m_pt
        if op.regions is None and op.position is None:
            if roi_m is not None:
                return roi_m
            return np.zeros((self.seg.height, self.seg.width), dtype=bool)
        rids = select_regions_by_query(
            self.seg,
            region_ids=op.regions,
            position=op.position,
        )
        m = self.seg.mask_for(rids)
        if roi_m is not None:
            m = m & roi_m
        return m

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
                updates: dict[str, Any] = {}
                has_explicit_roi = raw_op.roi_ellipse is not None or raw_op.roi_box is not None
                if not has_explicit_roi and sel.roi_ellipse is not None:
                    updates["roi_ellipse"] = sel.roi_ellipse
                elif not has_explicit_roi and sel.roi_box is not None:
                    updates["roi_box"] = sel.roi_box
                # When semantic selection gives a foreground ellipse + source_color, let source_color filter
                # inside the whole ellipse instead of fragmented k-means regions that can miss dark panels.
                if (sel.roi_ellipse is not None or sel.roi_box is not None) and sel.source_color and raw_op.op.lower() == "recolor":
                    updates["regions"] = None
                else:
                    updates["regions"] = sel.region_ids
                if raw_op.source_color is None and sel.source_color and raw_op.op.lower() in ("recolor", "replace_bg"):
                    updates["source_color"] = sel.source_color
                    if float(raw_op.tolerance) <= 0.0:
                        updates["tolerance"] = sel.tolerance
                resolved_ops.append(_dc_replace(raw_op, **updates))
                if not sel.region_ids and not (sel.roi_ellipse or sel.roi_box):
                    warnings.append(f"semantic query '{raw_op.query}' matched 0 regions ({sel.method}).")
            else:
                resolved_ops.append(raw_op)

        for op in resolved_ops:
            kind = op.op.lower()
            if op.unknown_keys:
                warnings.append(
                    f"EditOp '{kind}' ignored unknown key(s): {', '.join(op.unknown_keys)}."
                )
            if kind == "recolor":
                if not op.color:
                    warnings.append("recolor: missing 'color' parameter; defaulted to #38bdf8.")
                roi_m = _effective_roi_mask(op.roi_box, op.roi_ellipse, op.roi_shape, w, h, roi_polygon=op.roi_polygon)
                if op.source_color:
                    if op.regions is not None or op.position is not None or roi_m is not None or op.point_prompt:
                        mask_b = self._resolve_mask(op, cur_rgba=cur)
                    else:
                        mask_b = np.ones((h, w), dtype=bool)
                else:
                    mask_b = self._resolve_mask(op, cur_rgba=cur)
                if not np.any(mask_b):
                    warnings.append(
                        f"recolor skipped: empty region mask (regions={op.regions}, pos={op.position}, roi_box={op.roi_box}, roi_ellipse={op.roi_ellipse}, point_prompt={bool(op.point_prompt)})."
                    )
                    continue
                target_rgba = parse_color_rgba(op.color or "#38bdf8", [], (0.22, 0.74, 0.97, 1.0))
                target_ok = rgb_to_oklch_array(target_rgba[:3][None, None, :])[0, 0]
                ok = rgb_to_oklch_array(cur[..., :3])
                alpha_m = _feather_mask(mask_b, op.feather_px) * float(np.clip(op.strength, 0.0, 1.0))
                if op.point_prompt:
                    alpha_m = np.where(mask_b, alpha_m, 0.0)
                if roi_m is not None:
                    # Strictly confine feathered edge inside ROI so outside pixels stay 100% bit-identical
                    alpha_m = np.where(roi_m, alpha_m, 0.0)
                glossy_absorbed = np.zeros((h, w), dtype=bool)
                if op.source_color:
                    src_rgba = parse_color_rgba(op.source_color, [], (0.3, 0.6, 0.3, 1.0))
                    src_rgb = src_rgba[:3][None, None, :]
                    src_ok = rgb_to_oklch_array(src_rgb)[0, 0]
                    src_l_ref, src_c_ref, src_h_ref = float(src_ok[0]), float(src_ok[1]), float(src_ok[2])
                    pix_rgb = cur[..., :3].astype(np.float32) / 255.0
                    dist_rgb = np.linalg.norm(pix_rgb - src_rgb, axis=-1) / math.sqrt(3.0)
                    tol = float(op.tolerance) if float(op.tolerance) > 0.0 else 0.30
                    tol = max(0.02, min(1.0, tol))

                    is_dark_src = False
                    if src_c_ref < 0.065 and src_l_ref < 0.45:
                        is_dark_src = True
                        # Use crisper feathering on dark panels so white stitching seams stay razor clean
                        alpha_m = _feather_mask(mask_b, min(op.feather_px, 1.4)) * float(np.clip(op.strength, 0.0, 1.0))
                        if op.point_prompt:
                            alpha_m = np.where(mask_b, alpha_m, 0.0)
                        if roi_m is not None:
                            alpha_m = np.where(roi_m, alpha_m, 0.0)
                        # Illumination-invariant dark/black matching: when a bright neutral envelope exists
                        # inside the ROI (e.g. white panels on a shaded sphere), normalize L by local white
                        # envelope so sunlit black panels (L~0.60, albedo_rel~0.60) separate cleanly from
                        # shaded white panels (L~0.66, albedo_rel~0.75–0.90), while rejecting grass shadows.
                        ok_l = ok[..., 0]
                        ok_c = ok[..., 1]
                        ok_h = ok[..., 2]
                        use_albedo_rel = False
                        albedo_rel = ok_l
                        if roi_m is not None and np.any(roi_m) and float(np.percentile(ok_l[roi_m], 90)) >= 0.72:
                            use_albedo_rel = True
                            ds = 128
                            l_pil = Image.fromarray((np.clip(ok_l, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L")
                            ls_arr = np.asarray(l_pil.resize((ds, ds), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                            roi_small = np.asarray(
                                Image.fromarray(roi_m.astype(np.uint8) * 255, mode="L").resize((ds, ds), Image.Resampling.NEAREST)
                            ) > 127
                            ls_roi = np.where(roi_small, ls_arr, 0.0)
                            l_env_pil = (
                                Image.fromarray((ls_roi * 255.0).astype(np.uint8), mode="L")
                                .filter(ImageFilter.MaxFilter(size=25))
                                .filter(ImageFilter.GaussianBlur(radius=8))
                            )
                            l_env = np.asarray(l_env_pil.resize((w, h), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
                            albedo_rel = ok_l / np.maximum(l_env, 0.35)
                            rel_cap = min(0.71, max(0.50, 0.43 + tol * 0.56))
                            l_gate = np.clip((rel_cap - albedo_rel) / 0.06, 0.0, 1.0)
                            # Never touch bright absolute whites regardless of local envelope
                            l_gate = np.where(ok_l > 0.72, 0.0, l_gate)
                        else:
                            l_cap = min(0.58, max(0.42, src_l_ref + tol * 0.90))
                            l_soft_hi = l_cap - 0.08
                            l_gate = np.clip((l_cap - ok_l) / max(l_cap - l_soft_hi, 0.05), 0.0, 1.0)
                        c_gate = np.clip((0.12 - ok_c) / 0.04, 0.0, 1.0)
                        color_gate = l_gate * c_gate
                        cur_r = cur[..., 0].astype(np.int16)
                        cur_g = cur[..., 1].astype(np.int16)
                        cur_b = cur[..., 2].astype(np.int16)
                        g_excess = cur_g - np.maximum(cur_r, cur_b)
                        is_green_shadow = (ok_h >= 85.0) & (ok_h <= 172.0) & (ok_c > 0.017) & (g_excess >= 2)
                        # Allow glossy dark grass reflections trapped deep inside the foreground ellipse
                        # (r_ell^2 < 0.94 and low albedo/L), while strictly rejecting real grass shadows near rim/outside.
                        if op.roi_ellipse is not None:
                            ecx, ecy, erx, ery = op.roi_ellipse
                            if max(abs(v) for v in op.roi_ellipse) <= 1.5:
                                pcx, pcy = ecx * max(w - 1, 1), ecy * max(h - 1, 1)
                                prx, pry = erx * max(w - 1, 1), ery * max(h - 1, 1)
                            else:
                                pcx, pcy, prx, pry = ecx, ecy, erx, ery
                            yy_e, xx_e = np.ogrid[:h, :w]
                            r_ell_sq = ((xx_e - pcx) / max(prx, 1e-3)) ** 2 + ((yy_e - pcy) / max(pry, 1e-3)) ** 2
                            is_deep_refl = (r_ell_sq < 0.94) & (albedo_rel < 0.55 if use_albedo_rel else ok_l < 0.35)
                            is_green_shadow = is_green_shadow & (~is_deep_refl)
                        dh_src = np.abs(((ok_h - src_h_ref + 180.0) % 360.0) - 180.0)
                        is_warm_bg = (ok_c > 0.095) & (dh_src > 55.0)
                        color_gate = np.where(is_green_shadow | is_warm_bg, 0.0, color_gate)
                        if use_albedo_rel:
                            color_gate = np.where(albedo_rel > 0.70, 0.0, color_gate)
                            # Strictly guard shaded white lower-rim pixels (never bleed pink onto dim white hexagons)
                            if op.roi_ellipse is not None:
                                rim_shade_white = (r_ell_sq > 0.72) & (yy_e > pcy) & (ok_l >= 0.44) & (albedo_rel >= 0.58)
                                color_gate = np.where(rim_shade_white, 0.0, color_gate)
                            # Glossy specular highlight completion: bounded edge-gated BFS on 192x192 grid
                            # strictly inside bright sunlit hemisphere (l_env >= 0.88) so bright sun/sky glare
                            # inside glossy black leather panels completes cleanly with 0% leak into dim white hexagons.
                            if roi_m is not None:
                                core_dark = roi_m & (color_gate > 0.35)
                                glossy_cand = (
                                    roi_m
                                    & (~is_green_shadow)
                                    & (~is_warm_bg)
                                    & (l_env >= 0.90)
                                    & (albedo_rel <= 0.86)
                                    & (ok_l <= 0.85)
                                )
                                if np.any(core_dark) and np.any(glossy_cand):
                                    gdim = 192
                                    gs = min(1.0, float(gdim) / float(max(h, w)))
                                    gh = max(16, int(round(h * gs)))
                                    gw = max(16, int(round(w * gs)))
                                    core_s = np.asarray(
                                        Image.fromarray(core_dark.astype(np.uint8) * 255, mode="L")
                                        .resize((gw, gh), Image.Resampling.NEAREST)
                                        .filter(ImageFilter.MinFilter(size=3))
                                    ) > 127
                                    cand_s = np.asarray(
                                        Image.fromarray(glossy_cand.astype(np.uint8) * 255, mode="L").resize((gw, gh), Image.Resampling.NEAREST)
                                    ) > 127
                                    l_s = np.asarray(
                                        Image.fromarray((np.clip(ok_l, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize((gw, gh), Image.Resampling.BILINEAR),
                                        dtype=np.float32,
                                    ) / 255.0
                                    grad_s = _edge_magnitude(l_s)
                                    passable = cand_s & (grad_s < 0.19) & (l_s <= 0.85)
                                    grown = core_s.copy()
                                    frontier = core_s.copy()
                                    for _ in range(18):
                                        dil = np.zeros_like(frontier)
                                        dil[1:, :] |= frontier[:-1, :]
                                        dil[:-1, :] |= frontier[1:, :]
                                        dil[:, 1:] |= frontier[:, :-1]
                                        dil[:, :-1] |= frontier[:, 1:]
                                        nxt = dil & passable & (~grown)
                                        if not np.any(nxt):
                                            break
                                        grown |= nxt
                                        frontier = nxt
                                    grown_full = np.asarray(
                                        Image.fromarray(grown.astype(np.uint8) * 255, mode="L").resize((w, h), Image.Resampling.BILINEAR),
                                        dtype=np.uint8,
                                    ) > 127
                                    glossy_absorbed = (
                                        grown_full
                                        & roi_m
                                        & (~is_green_shadow)
                                        & (~is_warm_bg)
                                        & (l_env >= 0.90)
                                        & (ok_l <= 0.86)
                                        & (albedo_rel <= 0.86)
                                    )
                                    glossy_w = np.where(glossy_absorbed, np.clip((0.88 - ok_l) / 0.14, 0.65, 1.0), 0.0)
                                    color_gate = np.maximum(color_gate, glossy_w)
                    else:
                        # Smooth falloff inside tolerance; strictly 0 outside so unrelated colors stay untouched
                        color_gate = np.clip((tol - dist_rgb) / max(tol * 0.45, 0.02), 0.0, 1.0)
                    alpha_m = alpha_m * color_gate
                    if is_dark_src:
                        # Protect crisp white stitching seams from pink halo
                        alpha_m = np.where((ok_l > 0.82) & (~glossy_absorbed), 0.0, alpha_m)
                    if not np.any(alpha_m > 1e-3):
                        warnings.append(
                            f"recolor skipped: no pixels matched source_color={op.source_color} within tolerance={tol:.2f}."
                        )
                        continue
                else:
                    is_dark_src = False
                # Preserve pixel shading/texture while re-mapping L on achromatic/dark/light pixels (e.g. black -> red)
                src_l = ok[..., 0]
                src_c = ok[..., 1]
                tgt_l = float(target_ok[0])
                tgt_c = float(target_ok[1])
                tgt_h = float(target_ok[2])
                dark_factor = np.clip((0.58 - src_l) / 0.24, 0.0, 1.0)
                dark_neutral = np.clip((0.68 - src_l) / 0.16, 0.0, 1.0) * np.clip((0.105 - src_c) / 0.055, 0.0, 1.0)
                light_factor = np.clip((src_l - 0.82) / 0.14, 0.0, 1.0) * np.clip((0.06 - src_c) / 0.05, 0.0, 1.0)
                gray_factor = np.clip((0.035 - src_c) / 0.03, 0.0, 1.0) * np.clip(np.abs(tgt_l - src_l) / 0.25, 0.0, 1.0)
                l_shift_w = np.maximum(
                    np.maximum(np.maximum(dark_factor, dark_neutral), light_factor),
                    gray_factor * 0.75,
                )
                if is_dark_src:
                    # Keep glossy glare smoothly shifted with natural specular sheen
                    l_shift_w = np.where(glossy_absorbed, np.maximum(l_shift_w, 0.85), l_shift_w)

                new_ok = ok.copy()
                active_m = alpha_m > 1e-3
                if np.any(active_m):
                    med_l = float(np.median(src_l[active_m]))
                    rel_shade = np.clip((src_l - med_l) * 0.72, -0.20, 0.24)
                    mapped_l = np.clip(tgt_l * 0.90 + rel_shade, 0.16, 0.96)
                    if is_dark_src:
                        glare_l = np.clip(tgt_l * 0.92 + (src_l - med_l) * 0.72, 0.16, 0.78)
                        mapped_l = np.where(src_l > 0.54, glare_l, mapped_l)
                    eff_l_w = alpha_m * l_shift_w
                    new_ok[..., 0] = src_l * (1.0 - eff_l_w) + mapped_l * eff_l_w

                c_gain = 0.88 + 0.10 * l_shift_w
                if is_dark_src:
                    # Soften chroma slightly on hottest specular glare so sunlight sheen reads photorealistically
                    glare_desat = np.clip((0.88 - src_l) / 0.20, 0.55, 1.0)
                    c_gain = np.where(src_l > 0.70, c_gain * glare_desat, c_gain)
                new_ok[..., 1] = src_c * (1.0 - alpha_m) + (tgt_c * c_gain + src_c * (1.0 - c_gain)) * alpha_m
                # Shortest angular interpolation for chromatic pixels; snap hue directly on dark/neutral sources
                # so blending slate-blue (275 deg) -> red (25 deg) never passes through cyan/teal!
                dh = ((tgt_h - ok[..., 2] + 540.0) % 360.0) - 180.0
                interp_h = (ok[..., 2] + dh * alpha_m) % 360.0
                if is_dark_src:
                    new_ok[..., 2] = np.where(active_m, tgt_h, ok[..., 2])
                else:
                    snap_m = (src_c < 0.04) | (dark_neutral > 0.50)
                    new_ok[..., 2] = np.where(snap_m, tgt_h, interp_h)
                rgb_new = (np.clip(oklch_to_rgb_array(new_ok), 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                cur[..., :3] = np.where(active_m[..., None], rgb_new, cur[..., :3])
                total_edited |= active_m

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
                roi_m = _effective_roi_mask(op.roi_box, op.roi_ellipse, op.roi_shape, w, h, roi_polygon=op.roi_polygon)
                mask_b = self._resolve_mask(op, cur_rgba=cur) if (op.regions is not None or op.position is not None or roi_m is not None or op.point_prompt) else np.ones((h, w), dtype=bool)
                alpha_m = _feather_mask(mask_b, op.feather_px) * float(np.clip(op.strength, 0.0, 1.0))
                if op.point_prompt:
                    alpha_m = np.where(mask_b, alpha_m, 0.0)
                if roi_m is not None:
                    alpha_m = np.where(roi_m, alpha_m, 0.0)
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
                fg_mask = self._resolve_mask(op, cur_rgba=cur)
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
                if op.regions is not None or op.position is not None or op.point_prompt or op.roi_polygon is not None:
                    fg_mask = self._resolve_mask(op, cur_rgba=cur)
                elif op.source_color:
                    src_rgba = parse_color_rgba(op.source_color, [], (0.3, 0.6, 0.3, 1.0))
                    src_rgb = src_rgba[:3][None, None, :]
                    pix_rgb = cur[..., :3].astype(np.float32) / 255.0
                    dist_rgb = np.linalg.norm(pix_rgb - src_rgb, axis=-1) / math.sqrt(3.0)
                    tol = float(op.tolerance) if float(op.tolerance) > 0.0 else 0.30
                    tol = max(0.02, min(1.0, tol))
                    fg_mask = dist_rgb > tol
                    roi_m = _effective_roi_mask(op.roi_box, op.roi_ellipse, op.roi_shape, w, h, roi_polygon=op.roi_polygon)
                    if roi_m is not None:
                        fg_mask = fg_mask | (~roi_m)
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
                mask_b = self._resolve_mask(op, cur_rgba=cur)
                if not np.any(mask_b):
                    warnings.append("inpaint skipped: empty region mask.")
                    continue
                cur = inpaint_harmonic_patch(cur, mask_b)
                total_edited |= mask_b

            elif kind == "warp":
                mask_b = self._resolve_mask(op, cur_rgba=cur)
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
