"""Deterministic Cartesian spatial topology & composition analyzer (zero hallucination)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, Optional

import numpy as np
from PIL import Image, ImageFilter

from ..img2graph.metrics import rgb_to_oklch_array
from ..img2graph.point_mask import extract_contour_polygon
from ..img2graph.segmenter import SegmentationResult, classify_oklch_color, segment_image
from .contracts import AuditReport, SpatialRelation

if TYPE_CHECKING:
    from ..engine.router import RenderResult


def _bbox_cartesian(mask_bool: np.ndarray, width: int, height: int) -> tuple[list[float], list[float], bool]:
    aspect = width / max(height, 1)
    ys, xs = np.where(mask_bool)
    min_px, max_px = int(xs.min()), int(xs.max())
    min_py, max_py = int(ys.min()), int(ys.max())
    touches_edge = min_px == 0 or min_py == 0 or max_px == width - 1 or max_py == height - 1

    def to_cx(px: float) -> float:
        return ((px + 0.5) / width * 2.0 - 1.0) * aspect

    def to_cy(py: float) -> float:
        return 1.0 - (py + 0.5) / height * 2.0

    bbox = [round(to_cx(min_px), 3), round(to_cy(max_py), 3), round(to_cx(max_px), 3), round(to_cy(min_py), 3)]
    centroid = [round(to_cx(float(xs.mean())), 3), round(to_cy(float(ys.mean())), 3)]
    return bbox, centroid, touches_edge


def _compute_relations(items: list[tuple[str, list[float], list[float], float]]) -> list[SpatialRelation]:
    """Compute pairwise Cartesian spatial relations from (id, bbox, centroid, z)."""
    rels: list[SpatialRelation] = []
    for i in range(len(items)):
        id_a, bb_a, c_a, z_a = items[i]
        area_a = max((bb_a[2] - bb_a[0]) * (bb_a[3] - bb_a[1]), 1e-6)
        for j in range(len(items)):
            if i == j:
                continue
            id_b, bb_b, c_b, z_b = items[j]
            dist = round(math.hypot(c_a[0] - c_b[0], c_a[1] - c_b[1]), 3)
            ix0, iy0 = max(bb_a[0], bb_b[0]), max(bb_a[1], bb_b[1])
            ix1, iy1 = min(bb_a[2], bb_b[2]), min(bb_a[3], bb_b[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            overlap_a = inter / area_a

            if bb_a[0] >= bb_b[0] - 0.02 and bb_a[2] <= bb_b[2] + 0.02 and bb_a[1] >= bb_b[1] - 0.02 and bb_a[3] <= bb_b[3] + 0.02:
                rels.append(SpatialRelation(subject_id=id_a, relation="inside", object_id=id_b, overlap_ratio=round(overlap_a, 3), distance=dist))
            elif inter > 0.0 and z_a > z_b:
                rels.append(SpatialRelation(subject_id=id_a, relation="occludes", object_id=id_b, overlap_ratio=round(overlap_a, 3), distance=dist))

            dx = c_a[0] - c_b[0]
            dy = c_a[1] - c_b[1]
            if i < j:
                if abs(dy) > abs(dx) and abs(dy) > 0.12:
                    rels.append(
                        SpatialRelation(
                            subject_id=id_a,
                            relation="above" if dy > 0 else "below",
                            object_id=id_b,
                            overlap_ratio=round(overlap_a, 3),
                            distance=dist,
                        )
                    )
                elif abs(dx) >= abs(dy) and abs(dx) > 0.12:
                    rels.append(
                        SpatialRelation(
                            subject_id=id_a,
                            relation="right_of" if dx > 0 else "left_of",
                            object_id=id_b,
                            overlap_ratio=round(overlap_a, 3),
                            distance=dist,
                        )
                    )
                elif dist < 0.35:
                    rels.append(SpatialRelation(subject_id=id_a, relation="near", object_id=id_b, overlap_ratio=round(overlap_a, 3), distance=dist))
    return rels[:120]


def _symmetry_x_score(rgba: np.ndarray) -> float:
    arr = np.asarray(rgba)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    rgb = arr[..., :3].astype(np.float32) / 255.0
    if rgb.size == 0:
        return 1.0
    flipped = np.flip(rgb, axis=1)
    mad = float(np.mean(np.abs(rgb - flipped)))
    return round(max(0.0, 1.0 - mad * 2.5), 4)


def _dominant_colors(rgba: np.ndarray, k: int = 5) -> list[str]:
    arr = np.asarray(rgba)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    small = arr[:: max(1, arr.shape[0] // 64), :: max(1, arr.shape[1] // 64), :3].reshape(-1, 3)
    if small.size == 0:
        return []
    quant = (small // 24) * 24 + 12
    vals, counts = np.unique(quant, axis=0, return_counts=True)
    top_idx = np.argsort(counts)[::-1][:k]
    return [f"#{int(vals[i, 0]):02x}{int(vals[i, 1]):02x}{int(vals[i, 2]):02x}" for i in top_idx]


def _find_occluders(node: Any, result: RenderResult) -> list[str]:
    """Identify higher-or-equal z foreground nodes covering an occluded node's sample points."""
    w, h = result.width, result.height
    aspect = w / max(h, 1)
    p = node.params if isinstance(node.params, dict) else {}
    tx = float(node.transform.tx)
    ty = float(node.transform.ty)

    cx, cy = tx, ty
    samples: list[tuple[float, float]] = []
    if node.type == "sdf_capsule":
        try:
            ax, ay = float(p.get("ax", tx)), float(p.get("ay", ty))
            bx, by = float(p.get("bx", tx)), float(p.get("by", ty))
            cx, cy = (ax + bx) * 0.5, (ay + by) * 0.5
            samples.extend([(cx, cy), (ax, ay), (bx, by)])
        except (TypeError, ValueError):
            samples.append((cx, cy))
    elif node.type in ("bezier", "diffusion_curve"):
        try:
            ax, ay = float(p.get("ax", -0.3)) + tx, float(p.get("ay", -0.1)) + ty
            bx, by = float(p.get("bx", 0.0)) + tx, float(p.get("by", 0.25)) + ty
            cx_b, cy_b = float(p.get("cx", 0.3)) + tx, float(p.get("cy", -0.1)) + ty
            mid_x = 0.25 * ax + 0.5 * bx + 0.25 * cx_b
            mid_y = 0.25 * ay + 0.5 * by + 0.25 * cy_b
            samples.extend([(mid_x, mid_y), (ax, ay), (cx_b, cy_b)])
        except (TypeError, ValueError):
            samples.append((cx, cy))
    elif node.type == "sdf_ring":
        try:
            r = abs(float(p.get("r", 0.35)))
            samples = [(cx + r, cy), (cx - r, cy), (cx, cy + r), (cx, cy - r)]
        except (TypeError, ValueError):
            samples.append((cx, cy))
    elif node.type == "sdf_arc":
        try:
            r = abs(float(p.get("r", 0.35)))
            start_deg = float(p.get("start_deg", 0.0))
            end_deg = float(p.get("end_deg", 180.0))
            rot_deg = float(node.transform.rot_deg)
            diff = end_deg - start_deg
            raw_span = diff % 360.0
            span = 360.0 if (raw_span == 0.0 and abs(diff) > 1e-6) else raw_span
            for ang_deg in (start_deg + rot_deg, start_deg + span * 0.5 + rot_deg, start_deg + span + rot_deg):
                rad = math.radians(ang_deg)
                samples.append((cx + r * math.cos(rad), cy + r * math.sin(rad)))
        except (TypeError, ValueError):
            samples.append((cx, cy))
    elif node.type == "sdf_polygon" and isinstance(p.get("points"), list) and p["points"]:
        pts: list[tuple[float, float]] = []
        for item in p["points"]:
            if isinstance(item, (list, tuple)) and len(item) >= 2:
                try:
                    pts.append((float(item[0]) + tx, float(item[1]) + ty))
                except (TypeError, ValueError):
                    pass
        if pts:
            cx = sum(pt[0] for pt in pts) / len(pts)
            cy = sum(pt[1] for pt in pts) / len(pts)
            samples.append((cx, cy))
            for pt in pts[:4]:
                samples.append(pt)
        else:
            samples.append((cx, cy))
    else:
        samples.append((cx, cy))
        if node.type in ("sdf_circle", "sdf_star"):
            try:
                r = abs(float(p.get("r", 0.0)))
                if r > 0.0:
                    off = 0.5 * r
                    samples.extend([(cx + off, cy), (cx - off, cy), (cx, cy + off), (cx, cy - off)])
            except (TypeError, ValueError):
                pass
        elif node.type in ("sdf_box", "sdf_rbox"):
            try:
                bw = abs(float(p.get("w", 0.0)))
                bh = abs(float(p.get("h", 0.0)))
                if bw > 0.0 and bh > 0.0:
                    ox, oy = 0.25 * bw, 0.25 * bh
                    samples.extend([(cx + ox, cy), (cx - ox, cy), (cx, cy + oy), (cx, cy - oy)])
            except (TypeError, ValueError):
                pass
        elif node.type == "sdf_ellipse":
            try:
                rx = abs(float(p.get("rx", 0.0)))
                ry = abs(float(p.get("ry", 0.0)))
                if rx > 0.0 and ry > 0.0:
                    samples.extend([(cx + 0.5 * rx, cy), (cx - 0.5 * rx, cy), (cx, cy + 0.5 * ry), (cx, cy - 0.5 * ry)])
            except (TypeError, ValueError):
                pass

    occluders: list[str] = []
    seen: set[str] = set()
    n_nodes = len(result.scene.nodes)
    for sx, sy in samples:
        px = int((sx / aspect + 1.0) * 0.5 * w)
        py = int((1.0 - sy) * 0.5 * h)
        if not (0 <= px < w and 0 <= py < h):
            continue
        winner_idx = int(result.masks[py, px])
        if 1 <= winner_idx <= n_nodes:
            winner = result.scene.nodes[winner_idx - 1]
            if winner.id != node.id and winner.type != "bg_grad" and winner.z >= node.z:
                label = f"{winner.id} (z={winner.z:g})"
                if label not in seen:
                    seen.add(label)
                    occluders.append(label)
                    if len(occluders) >= 4:
                        break
    return occluders


def analyze_render(result: RenderResult) -> AuditReport:
    """Enrich a RenderResult's AuditReport with exact bboxes, spatial relations, and symmetry."""
    audit = result.audit.model_copy(deep=True)
    h, w = result.height, result.width
    items: list[tuple[str, list[float], list[float], float]] = []

    for na in audit.node_audits:
        node = result.scene.nodes[na.node_index - 1]
        if na.occluded:
            na.occluded_by = _find_occluders(node, result)
        if na.visible_pixels == 0 or node.type == "bg_grad":
            continue
        mb = result.masks == na.node_index
        if not np.any(mb):
            continue
        bb, cent, edge = _bbox_cartesian(mb, w, h)
        na.bbox_cartesian = bb
        # Mark out_of_bounds only for discrete non-horizon foreground shapes
        if node.type in ("sdf_circle", "sdf_rbox", "sdf_star", "sdf_ring", "sdf_arc", "text") and edge:
            na.out_of_bounds = True
        if node.type not in ("noise_field", "fbm_ridge"):
            items.append((na.node_id, bb, cent, node.z))

    audit.relations = _compute_relations(items)
    audit.extra = {
        **audit.extra,
        "symmetry_x_score": _symmetry_x_score(result.rgba),
        "dominant_colors_hex": _dominant_colors(result.rgba, k=5),
        "edge_clipped_nodes": [na.node_id for na in audit.node_audits if na.out_of_bounds],
        "mean_brightness": round(float(np.mean(result.rgba[..., :3]) / 255.0), 3),
    }
    return audit


def _green_foliage_mask(arr_rgb: np.ndarray, oklch: np.ndarray) -> np.ndarray:
    """Identify green foliage/grass pixels (including deep green shadows) via OKLCH hue + G excess."""
    r = arr_rgb[..., 0].astype(np.int16)
    g = arr_rgb[..., 1].astype(np.int16)
    b = arr_rgb[..., 2].astype(np.int16)
    ok_c = oklch[..., 1]
    ok_h = oklch[..., 2]
    g_excess = g - np.maximum(r, b)
    return (ok_h >= 85.0) & (ok_h <= 172.0) & (ok_c > 0.017) & (g_excess >= 2)


def _count_components(mask_bool: np.ndarray, *, work_dim: int = 96, min_px: int = 4) -> int:
    """Count 4-connected components on a downscaled boolean mask (pure NumPy/Python, zero cv2/scipy)."""
    h, w = mask_bool.shape
    if h == 0 or w == 0 or not np.any(mask_bool):
        return 0
    scale = min(1.0, work_dim / float(max(h, w)))
    wh = max(8, int(round(h * scale)))
    ww = max(8, int(round(w * scale)))
    small = np.asarray(
        Image.fromarray(mask_bool.astype(np.uint8) * 255, mode="L").resize((ww, wh), Image.Resampling.NEAREST),
        dtype=np.uint8,
    ) > 127
    grid = small.tolist()
    visited = [[False] * ww for _ in range(wh)]
    count = 0
    for y0 in range(wh):
        row = grid[y0]
        vrow = visited[y0]
        for x0 in range(ww):
            if not row[x0] or vrow[x0]:
                continue
            vrow[x0] = True
            stack = [(y0, x0)]
            size = 0
            while stack:
                cy, cx = stack.pop()
                size += 1
                if cy > 0 and grid[cy - 1][cx] and not visited[cy - 1][cx]:
                    visited[cy - 1][cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < wh and grid[cy + 1][cx] and not visited[cy + 1][cx]:
                    visited[cy + 1][cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and grid[cy][cx - 1] and not visited[cy][cx - 1]:
                    visited[cy][cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < ww and grid[cy][cx + 1] and not visited[cy][cx + 1]:
                    visited[cy][cx + 1] = True
                    stack.append((cy, cx + 1))
            if size >= min_px:
                count += 1
    return count


def _extract_color_sublayers(
    arr_rgb: np.ndarray,
    oklch: np.ndarray,
    layer_mask: np.ndarray,
    layer_name: str,
    seg: SegmentationResult,
    roi_ellipse: Optional[list[float]],
    roi_box: list[float],
    *,
    min_area_ratio: float = 0.005,
    max_sublayers: int = 6,
) -> list[dict[str, Any]]:
    """Quantize a layer mask into perceptual OKLCH color sublayers with exact bounds and EditOp templates."""
    if not np.any(layer_mask):
        return []
    h, w = seg.height, seg.width
    total_px = float(w * h)
    w_denom = max(float(w - 1), 1.0)
    h_denom = max(float(h - 1), 1.0)

    ok_l = oklch[..., 0]
    ok_c = oklch[..., 1]
    ok_h = oklch[..., 2]
    green_px = _green_foliage_mask(arr_rgb, oklch)

    # Disjoint perceptual buckets (order matters: black & white separated cleanly before chromatic hues)
    is_black = layer_mask & (ok_l <= 0.48) & (ok_c <= 0.088) & (~green_px)
    rem = layer_mask & (~is_black)
    is_white = rem & (((ok_l >= 0.72) & (ok_c <= 0.065)) | ((ok_l >= 0.56) & (ok_c <= 0.055)))
    rem = rem & (~is_white)
    is_green = rem & ((green_px) | ((ok_h >= 85.0) & (ok_h < 172.0) & (ok_c >= 0.03)))
    rem = rem & (~is_green)
    is_gray = rem & (ok_c < 0.05)
    rem = rem & (~is_gray)
    is_cyan = rem & (ok_h >= 172.0) & (ok_h < 215.0)
    is_blue = rem & (ok_h >= 215.0) & (ok_h < 275.0)
    is_purple = rem & (ok_h >= 275.0) & (ok_h < 325.0)
    is_pink = rem & (ok_h >= 325.0) & (ok_h < 352.0)
    is_red = rem & ((ok_h >= 352.0) | (ok_h < 30.0)) & (ok_l >= 0.30)
    is_brown = rem & (((ok_h >= 352.0) | (ok_h < 65.0)) & (ok_l < 0.42) & (ok_c < 0.14))
    is_orange = rem & (ok_h >= 30.0) & (ok_h < 65.0) & (~is_brown)
    is_yellow = rem & (ok_h >= 65.0) & (ok_h < 85.0)

    buckets: list[tuple[str, np.ndarray]] = [
        ("black", is_black),
        ("white", is_white),
        ("gray", is_gray),
        ("green", is_green),
        ("blue", is_blue),
        ("cyan", is_cyan),
        ("red", is_red),
        ("orange", is_orange),
        ("yellow", is_yellow),
        ("purple", is_purple),
        ("pink", is_pink),
        ("brown", is_brown),
    ]

    reg_totals: dict[int, int] = {r.region_id: max(r.pixel_count, 1) for r in seg.regions}
    raw_items: list[tuple[int, dict[str, Any]]] = []
    for cname, bmask in buckets:
        cnt = int(np.sum(bmask))
        area_r = cnt / total_px
        if cnt == 0 or area_r < min_area_ratio:
            continue
        ys_b, xs_b = np.where(bmask)
        x1_px, x2_px = int(xs_b.min()), int(xs_b.max())
        y1_px, y2_px = int(ys_b.min()), int(ys_b.max())
        rgb_vals = arr_rgb[bmask]
        med_rgb = np.median(rgb_vals, axis=0)
        mr, mg, mb = int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2]))
        med_hex = f"#{mr:02x}{mg:02x}{mb:02x}"
        ok_vals = oklch[bmask]
        med_l = float(np.median(ok_vals[:, 0]))
        med_c = float(np.median(ok_vals[:, 1]))
        med_h = float(np.median(ok_vals[:, 2]))
        p10_l, p90_l = np.percentile(ok_vals[:, 0], [10, 90])

        overlap_ids: list[int] = []
        unique_r, counts_r = np.unique(seg.labels[bmask], return_counts=True)
        for rid_v, ov_cnt in zip(unique_r.tolist(), counts_r.tolist()):
            if ov_cnt / float(reg_totals.get(int(rid_v), 1)) >= 0.10 or ov_cnt / float(cnt) >= 0.10:
                overlap_ids.append(int(rid_v))

        edit_op: dict[str, Any] = {"op": "recolor"}
        if layer_name == "foreground":
            if roi_ellipse is not None:
                edit_op["roi_ellipse"] = [round(v, 4) for v in roi_ellipse]
            else:
                edit_op["roi_box"] = [round(v, 4) for v in roi_box]
        else:
            # For background edits, prefer exact matching region_ids when clean; else source_color
            bg_only = [rid for rid in overlap_ids if rid in {r.region_id for r in seg.regions if r.touches_border}]
            if bg_only:
                edit_op["regions"] = sorted(bg_only)

        if cname == "black":
            edit_op["source_color"] = "#141820"
            edit_op["tolerance"] = 0.50
        elif cname == "white":
            edit_op["source_color"] = med_hex
            edit_op["tolerance"] = 0.24
        else:
            edit_op["source_color"] = med_hex
            edit_op["tolerance"] = 0.28
        edit_op["color"] = "<TARGET_HEX>"

        raw_items.append(
            (
                cnt,
                {
                    "id": f"{layer_name}_{cname}",
                    "layer": layer_name,
                    "color_name": cname,
                    "pixel_count": cnt,
                    "area_ratio": round(area_r, 4),
                    "component_count": _count_components(bmask),
                    "hex": med_hex,
                    "oklch_median": [round(med_l, 4), round(med_c, 4), round(med_h, 1)],
                    "l_range": [round(float(p10_l), 3), round(float(p90_l), 3)],
                    "bbox_px": [x1_px, y1_px, x2_px, y2_px],
                    "bbox_norm": [
                        round(x1_px / w_denom, 4),
                        round(y1_px / h_denom, 4),
                        round(x2_px / w_denom, 4),
                        round(y2_px / h_denom, 4),
                    ],
                    "dimensions_px": [x2_px - x1_px + 1, y2_px - y1_px + 1],
                    "centroid_norm": [
                        round(float(xs_b.mean()) / w_denom, 4),
                        round(float(ys_b.mean()) / h_denom, 4),
                    ],
                    "region_ids": sorted(overlap_ids),
                    "recommended_edit_op": edit_op,
                },
            )
        )

    raw_items.sort(key=lambda item: -item[0])
    return [item[1] for item in raw_items[:max_sublayers]]


def _label_components(
    mask_bool: np.ndarray,
    *,
    work_dim: int = 128,
    min_area_ratio: float = 0.006,
    max_objects: int = 8,
) -> list[np.ndarray]:
    """Split a binary foreground mask into distinct connected object instances (pure NumPy + PIL)."""
    h, w = mask_bool.shape
    if h == 0 or w == 0 or not np.any(mask_bool):
        return []
    scale = min(1.0, work_dim / float(max(h, w)))
    wh = max(16, int(round(h * scale)))
    ww = max(16, int(round(w * scale)))
    small_pil = Image.fromarray(mask_bool.astype(np.uint8) * 255, mode="L").resize((ww, wh), Image.Resampling.NEAREST)
    # 1-step morphological closing bridges thin internal panel seams without merging separated objects
    closed_pil = small_pil.filter(ImageFilter.MaxFilter(size=3)).filter(ImageFilter.MinFilter(size=3))
    grid = (np.asarray(closed_pil, dtype=np.uint8) > 127).tolist()
    visited = [[False] * ww for _ in range(wh)]
    min_cells = max(4, int(round(min_area_ratio * wh * ww)))
    comps: list[tuple[int, float, list[tuple[int, int]]]] = []
    for y0 in range(wh):
        row = grid[y0]
        vrow = visited[y0]
        for x0 in range(ww):
            if not row[x0] or vrow[x0]:
                continue
            vrow[x0] = True
            stack = [(y0, x0)]
            cells: list[tuple[int, int]] = []
            sum_x = 0.0
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                sum_x += cx
                if cy > 0 and grid[cy - 1][cx] and not visited[cy - 1][cx]:
                    visited[cy - 1][cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < wh and grid[cy + 1][cx] and not visited[cy + 1][cx]:
                    visited[cy + 1][cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and grid[cy][cx - 1] and not visited[cy][cx - 1]:
                    visited[cy][cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < ww and grid[cy][cx + 1] and not visited[cy][cx + 1]:
                    visited[cy][cx + 1] = True
                    stack.append((cy, cx + 1))
            if len(cells) >= min_cells:
                comps.append((len(cells), sum_x / max(len(cells), 1), cells))
    # Sort largest first, break ties left-to-right
    comps.sort(key=lambda item: (-item[0], item[1]))
    out: list[np.ndarray] = []
    for _, _, cells in comps[:max_objects]:
        cm_small = np.zeros((wh, ww), dtype=np.uint8)
        for cy, cx in cells:
            cm_small[cy, cx] = 255
        cm_full = np.asarray(
            Image.fromarray(cm_small, mode="L").resize((w, h), Image.Resampling.NEAREST),
            dtype=np.uint8,
        ) > 127
        obj_m = cm_full & mask_bool
        if not np.any(obj_m):
            obj_m = cm_full
        out.append(obj_m)
    return out


def _spatial_zone(cx_n: float, cy_n: float) -> str:
    v = "top" if cy_n < 0.36 else ("bottom" if cy_n > 0.64 else "mid")
    hz = "left" if cx_n < 0.36 else ("right" if cx_n > 0.64 else "center")
    if v == "mid" and hz == "center":
        return "center"
    return f"{v}-{hz}"


def _build_scene_brief(
    w: int,
    h: int,
    fg_layer: dict[str, Any],
    bg_layer: dict[str, Any],
    edit_targets: dict[str, dict[str, Any]],
    objects: Optional[list[dict[str, Any]]] = None,
) -> str:
    """Compact structured text brief giving any LLM exact geometry, objects, layers, colors & edit handles."""
    lines = [f"Image {w}x{h} px (coordinates normalized 0..1 top-down; px exact):"]
    if fg_layer.get("bbox_px"):
        ell = fg_layer.get("ellipse_norm")
        ell_txt = f" | ellipse={ell}" if ell else ""
        lines.append(
            f"- FOREGROUND ({fg_layer['shape_hint']}, {fg_layer['area_ratio']:.1%}): "
            f"bbox_px={fg_layer['bbox_px']} dims={fg_layer['dimensions_px'][0]}x{fg_layer['dimensions_px'][1]}px{ell_txt}"
        )
        fg_area_r = max(float(fg_layer.get("area_ratio", 0.0)), 1e-4)
        for sl in fg_layer.get("color_sublayers", [])[:5]:
            fg_pct = sl.get("layer_area_ratio")
            if fg_pct is None:
                fg_pct = sl["area_ratio"] / fg_area_r
            lines.append(
                f"  * {sl['id']}: {sl['area_ratio']:.1%} of image (~{fg_pct:.1%} of foreground), "
                f"~{sl['component_count']} parts, hex={sl['hex']}, "
                f"L={sl['l_range'][0]:.2f}..{sl['l_range'][1]:.2f}, bbox_norm={sl['bbox_norm']}"
            )
    if objects:
        obj_summaries = [
            f"{o['id']}({o['spatial_zone']}, {o['shape_hint']}, {o['dimensions_px'][0]}x{o['dimensions_px'][1]}px, {o['color_name']})"
            for o in objects[:6]
        ]
        lines.append(f"- OBJECTS ({len(objects)}): " + ", ".join(obj_summaries))
    if bg_layer.get("color_sublayers"):
        bg_parts = ", ".join(
            f"{sl['id']}({sl['area_ratio']:.1%}, {sl['hex']})" for sl in bg_layer["color_sublayers"][:4]
        )
        lines.append(f"- BACKGROUND ({bg_layer['area_ratio']:.1%}): {bg_parts}")
    if edit_targets:
        handles = ", ".join(sorted(edit_targets.keys()))
        lines.append(f"- READY edit_targets (replace '<TARGET_HEX>' and pass to edit_non_destructive ops): {handles}")
    return "\n".join(lines)


def analyze_image(rgba: np.ndarray, *, n_regions: int = 12) -> dict[str, Any]:
    """Deterministically understand an external image with full layer/coordinate blueprint (zero VLM/SAM)."""
    seg = segment_image(rgba, n_regions=n_regions)
    h, w = seg.height, seg.width
    total_px = float(w * h)
    w_denom = max(float(w - 1), 1.0)
    h_denom = max(float(h - 1), 1.0)
    aspect = w / max(h, 1)

    arr = np.asarray(rgba)
    if arr.ndim == 2:
        arr_rgb = np.stack([arr, arr, arr], axis=-1)
    elif arr.shape[2] >= 3:
        arr_rgb = arr[..., :3]
    else:
        arr_rgb = np.repeat(arr[..., :1], 3, axis=2)
    if arr_rgb.dtype != np.uint8:
        arr_rgb = (np.nan_to_num(np.clip(arr_rgb.astype(np.float32), 0.0, 1.0), nan=0.0) * 255.0 + 0.5).astype(np.uint8)
    oklch = rgb_to_oklch_array(arr_rgb)
    green_px = _green_foliage_mask(arr_rgb, oklch)

    # Identify foreground vs background layer from border-touching topology
    fg_regions = [r for r in seg.regions if not r.touches_border]
    fg_region_ids = [r.region_id for r in fg_regions]
    if not fg_regions and seg.regions:
        # Fallback: pick central-most regions when all touch border
        ordered = sorted(seg.regions, key=lambda r: math.hypot(r.centroid_cartesian[0], r.centroid_cartesian[1]))
        fg_regions = ordered[: max(1, len(ordered) // 3)]
        fg_region_ids = [r.region_id for r in fg_regions]
    fg_id_set = set(fg_region_ids)

    fg_raw_mask = seg.mask_for(fg_region_ids)
    bg_raw_mask = ~fg_raw_mask

    # Check if background is predominantly green foliage so circular/elliptical foreground recovery stays crisp
    bg_is_green = bool(np.any(bg_raw_mask) and float(np.mean(green_px[bg_raw_mask])) >= 0.35)

    fg_layer: dict[str, Any] = {
        "region_ids": sorted(fg_region_ids),
        "area_ratio": 0.0,
        "shape_hint": "none",
        "bbox_px": [],
        "bbox_norm": [],
        "bbox_cartesian": [],
        "dimensions_px": [],
        "centroid_px": [],
        "centroid_norm": [],
        "ellipse_norm": None,
        "color_sublayers": [],
    }
    fg_effective_mask = fg_raw_mask.copy()
    fg_roi_ellipse: Optional[list[float]] = None
    fg_roi_box: list[float] = [0.0, 0.0, 1.0, 1.0]

    if np.any(fg_raw_mask):
        ys_f, xs_f = np.where(fg_raw_mask)
        x1_px, x2_px = int(xs_f.min()), int(xs_f.max())
        y1_px, y2_px = int(ys_f.min()), int(ys_f.max())
        fg_w_px = x2_px - x1_px + 1
        fg_h_px = y2_px - y1_px + 1
        cx_px = (x1_px + x2_px) * 0.5
        cy_px = (y1_px + y2_px) * 0.5
        rx_px = max((x2_px - x1_px) * 0.5, 1.0)
        ry_px = max((y2_px - y1_px) * 0.5, 1.0)
        raw_area = float(np.sum(fg_raw_mask))
        ell_area = math.pi * rx_px * ry_px
        fill_ratio = raw_area / max(ell_area, 1.0)
        rect_fill = raw_area / max(float(fg_w_px * fg_h_px), 1.0)
        wh_ratio = fg_w_px / max(float(fg_h_px), 1.0)

        if 0.78 <= wh_ratio <= 1.28 and fill_ratio >= 0.52:
            shape_hint = "circular"
        elif fill_ratio >= 0.52:
            shape_hint = "elliptical"
        elif rect_fill >= 0.78:
            shape_hint = "rectangular"
        else:
            shape_hint = "irregular"

        fg_bbox_norm = [
            round(x1_px / w_denom, 4),
            round(y1_px / h_denom, 4),
            round(x2_px / w_denom, 4),
            round(y2_px / h_denom, 4),
        ]
        fg_roi_box = fg_bbox_norm

        if shape_hint in ("circular", "elliptical"):
            if shape_hint == "circular" and ry_px < rx_px * 0.99:
                # Sphere bottom slightly occluded by grass/ground: fit true circular radius anchored at top edge
                r_true = max(rx_px, ry_px) * 1.035
                cy_fit = min(float(h - 1), y1_px + max(rx_px, ry_px) * 1.01)
                ell_cx_n = round(cx_px / w_denom, 4)
                ell_cy_n = round(cy_fit / h_denom, 4)
                ell_rx_n = round(r_true / w_denom, 4)
                ell_ry_n = round(r_true / h_denom, 4)
                e_cx, e_cy, e_rx, e_ry = cx_px, cy_fit, r_true, r_true
            else:
                # Slight margin (1.035x) so lower edge dark panels are never clipped while staying well inside grass shadow
                e_cx, e_cy = cx_px, cy_px
                e_rx, e_ry = rx_px * 1.035, ry_px * 1.035
                ell_cx_n = round(cx_px / w_denom, 4)
                ell_cy_n = round(cy_px / h_denom, 4)
                ell_rx_n = round(e_rx / w_denom, 4)
                ell_ry_n = round(e_ry / h_denom, 4)
            fg_roi_ellipse = [ell_cx_n, ell_cy_n, ell_rx_n, ell_ry_n]
            yy, xx = np.ogrid[:h, :w]
            inside_ell = ((xx - e_cx) / max(e_rx, 1.0)) ** 2 + ((yy - e_cy) / max(e_ry, 1.0)) ** 2 <= 1.0
            if bg_is_green:
                fg_effective_mask = fg_raw_mask | (inside_ell & (~green_px))
            else:
                # Recover dark neutral interior holes merged into border shadows without absorbing saturated bg
                dark_interior = (oklch[..., 0] <= 0.45) & (oklch[..., 1] <= 0.085)
                fg_effective_mask = fg_raw_mask | (inside_ell & dark_interior)

        ys_e, xs_e = np.where(fg_effective_mask)
        ex1, ex2 = int(xs_e.min()), int(xs_e.max())
        ey1, ey2 = int(ys_e.min()), int(ys_e.max())
        fg_bb_cart, _, _ = _bbox_cartesian(fg_effective_mask, w, h)
        fg_sublayers = _extract_color_sublayers(
            arr_rgb, oklch, fg_effective_mask, "foreground", seg, fg_roi_ellipse, fg_roi_box
        )
        fg_area_ratio = round(float(np.sum(fg_effective_mask)) / total_px, 4)
        fg_denom = max(fg_area_ratio, 1e-4)
        for sl in fg_sublayers:
            sl["layer_area_ratio"] = round(sl["area_ratio"] / fg_denom, 4)
        fg_layer = {
            "region_ids": sorted(fg_region_ids),
            "area_ratio": fg_area_ratio,
            "shape_hint": shape_hint,
            "bbox_px": [ex1, ey1, ex2, ey2],
            "bbox_norm": [
                round(ex1 / w_denom, 4),
                round(ey1 / h_denom, 4),
                round(ex2 / w_denom, 4),
                round(ey2 / h_denom, 4),
            ],
            "bbox_cartesian": fg_bb_cart,
            "dimensions_px": [ex2 - ex1 + 1, ey2 - ey1 + 1],
            "centroid_px": [int(round(float(xs_e.mean()))), int(round(float(ys_e.mean())))],
            "centroid_norm": [round(float(xs_e.mean()) / w_denom, 4), round(float(ys_e.mean()) / h_denom, 4)],
            "ellipse_norm": fg_roi_ellipse,
            "color_sublayers": fg_sublayers,
        }

    bg_effective_mask = ~fg_effective_mask
    bg_region_ids = sorted(r.region_id for r in seg.regions if r.region_id not in fg_id_set)
    bg_sublayers = _extract_color_sublayers(
        arr_rgb, oklch, bg_effective_mask, "background", seg, None, [0.0, 0.0, 1.0, 1.0]
    )
    bg_layer: dict[str, Any] = {
        "region_ids": bg_region_ids,
        "area_ratio": round(float(np.sum(bg_effective_mask)) / total_px, 4),
        "dominant_is_green": bg_is_green,
        "color_sublayers": bg_sublayers,
    }

    edit_targets: dict[str, dict[str, Any]] = {}
    for sl in fg_layer["color_sublayers"]:
        edit_targets[sl["id"]] = dict(sl["recommended_edit_op"])
    for sl in bg_layer["color_sublayers"]:
        edit_targets[sl["id"]] = dict(sl["recommended_edit_op"])

    # Multi-instance foreground object detection (zero SAM / zero GroundingDINO)
    objects_list: list[dict[str, Any]] = []
    if np.any(fg_raw_mask):
        raw_comps = _label_components(fg_raw_mask, work_dim=128, min_area_ratio=0.006, max_objects=8)
        for oi, raw_om in enumerate(raw_comps):
            ys_o, xs_o = np.where(raw_om)
            ox1, ox2 = int(xs_o.min()), int(xs_o.max())
            oy1, oy2 = int(ys_o.min()), int(ys_o.max())
            ow_px = ox2 - ox1 + 1
            oh_px = oy2 - oy1 + 1
            ocx_px = (ox1 + ox2) * 0.5
            ocy_px = (oy1 + oy2) * 0.5
            orx_px = max((ox2 - ox1) * 0.5, 1.0)
            ory_px = max((oy2 - oy1) * 0.5, 1.0)
            o_raw_area = float(np.sum(raw_om))
            o_fill = o_raw_area / max(math.pi * orx_px * ory_px, 1.0)
            o_rect_fill = o_raw_area / max(float(ow_px * oh_px), 1.0)
            o_wh = ow_px / max(float(oh_px), 1.0)
            if 0.78 <= o_wh <= 1.28 and o_fill >= 0.52:
                o_shape = "circular"
            elif o_fill >= 0.52:
                o_shape = "elliptical"
            elif o_rect_fill >= 0.78:
                o_shape = "rectangular"
            else:
                o_shape = "irregular"

            o_box_norm = [
                round(ox1 / w_denom, 4),
                round(oy1 / h_denom, 4),
                round(ox2 / w_denom, 4),
                round(oy2 / h_denom, 4),
            ]
            o_eff = raw_om
            o_ell_norm: Optional[list[float]] = None
            if o_shape in ("circular", "elliptical"):
                o_ell_norm = [
                    round(ocx_px / w_denom, 4),
                    round(ocy_px / h_denom, 4),
                    round((orx_px * 1.035) / w_denom, 4),
                    round((ory_px * 1.035) / h_denom, 4),
                ]
                yy_o, xx_o = np.ogrid[:h, :w]
                in_o = ((xx_o - ocx_px) / max(orx_px * 1.035, 1.0)) ** 2 + ((yy_o - ocy_px) / max(ory_px * 1.035, 1.0)) ** 2 <= 1.0
                if bg_is_green:
                    o_eff = raw_om | (in_o & (~green_px))
                else:
                    dark_int = (oklch[..., 0] <= 0.45) & (oklch[..., 1] <= 0.085)
                    o_eff = raw_om | (in_o & dark_int)

            ys_oe, xs_oe = np.where(o_eff)
            ex1_o, ex2_o = int(xs_oe.min()), int(xs_oe.max())
            ey1_o, ey2_o = int(ys_oe.min()), int(ys_oe.max())
            o_bb_cart, _, _ = _bbox_cartesian(o_eff, w, h)
            o_cx_n = round(float(xs_oe.mean()) / w_denom, 4)
            o_cy_n = round(float(ys_oe.mean()) / h_denom, 4)
            o_poly = extract_contour_polygon(o_eff)
            med_rgb_o = np.median(arr_rgb[o_eff], axis=0)
            mr_o, mg_o, mb_o = int(round(med_rgb_o[0])), int(round(med_rgb_o[1])), int(round(med_rgb_o[2]))
            ok_o = oklch[o_eff]
            o_cname = classify_oklch_color(
                float(np.median(ok_o[:, 0])),
                float(np.median(ok_o[:, 1])),
                float(np.median(ok_o[:, 2])),
            )
            o_id = f"obj_{oi}"
            o_sublayers = _extract_color_sublayers(
                arr_rgb, oklch, o_eff, o_id, seg, o_ell_norm, o_box_norm
            )
            if o_shape in ("circular", "elliptical") and o_ell_norm is not None:
                o_rec_op: dict[str, Any] = {"op": "recolor", "roi_ellipse": o_ell_norm, "color": "<TARGET_HEX>"}
            elif o_poly:
                o_rec_op = {"op": "recolor", "roi_polygon": o_poly, "color": "<TARGET_HEX>"}
            else:
                o_rec_op = {"op": "recolor", "roi_box": o_box_norm, "color": "<TARGET_HEX>"}

            objects_list.append(
                {
                    "id": o_id,
                    "shape_hint": o_shape,
                    "spatial_zone": _spatial_zone(o_cx_n, o_cy_n),
                    "color_name": o_cname,
                    "mean_hex": f"#{mr_o:02x}{mg_o:02x}{mb_o:02x}",
                    "area_ratio": round(float(np.sum(o_eff)) / total_px, 4),
                    "bbox_px": [ex1_o, ey1_o, ex2_o, ey2_o],
                    "bbox_norm": [
                        round(ex1_o / w_denom, 4),
                        round(ey1_o / h_denom, 4),
                        round(ex2_o / w_denom, 4),
                        round(ey2_o / h_denom, 4),
                    ],
                    "bbox_cartesian": o_bb_cart,
                    "dimensions_px": [ex2_o - ex1_o + 1, ey2_o - ey1_o + 1],
                    "centroid_px": [int(round(float(xs_oe.mean()))), int(round(float(ys_oe.mean())))],
                    "centroid_norm": [o_cx_n, o_cy_n],
                    "ellipse_norm": o_ell_norm,
                    "polygon_norm": o_poly,
                    "color_sublayers": o_sublayers,
                    "recommended_edit_op": o_rec_op,
                }
            )
        if len(objects_list) > 1:
            for obj in objects_list:
                edit_targets[obj["id"]] = dict(obj["recommended_edit_op"])
                for osl in obj["color_sublayers"]:
                    sub_op = dict(osl["recommended_edit_op"])
                    # Ensure per-object sublayers always clip strictly to THAT object's ROI
                    if obj["shape_hint"] in ("circular", "elliptical") and obj["ellipse_norm"] is not None:
                        sub_op["roi_ellipse"] = obj["ellipse_norm"]
                    elif obj["polygon_norm"]:
                        sub_op["roi_polygon"] = obj["polygon_norm"]
                    else:
                        sub_op["roi_box"] = obj["bbox_norm"]
                    edit_targets[osl["id"]] = sub_op
    if objects_list:
        fg_layer["polygon_norm"] = objects_list[0]["polygon_norm"] if len(objects_list) == 1 else extract_contour_polygon(fg_effective_mask)

    items = [
        (f"R{r.region_id}", r.bbox_cartesian, r.centroid_cartesian, 0.5 if r.region_id in fg_id_set else 0.1)
        for r in seg.regions
    ]
    rels = _compute_relations(items)
    llm_scene_brief = _build_scene_brief(w, h, fg_layer, bg_layer, edit_targets, objects=objects_list)

    return {
        "width": w,
        "height": h,
        "aspect_ratio": round(aspect, 4),
        "segment_ms": seg.segment_ms,
        "region_count": len(seg.regions),
        "object_count": len(objects_list),
        "symmetry_x_score": _symmetry_x_score(arr),
        "dominant_colors_hex": _dominant_colors(arr, k=5),
        "mean_brightness": round(float(np.mean(arr_rgb) / 255.0), 3),
        "llm_scene_brief": llm_scene_brief,
        "layers": {
            "foreground": fg_layer,
            "background": bg_layer,
        },
        "objects": objects_list,
        "edit_targets": edit_targets,
        "regions": [
            {
                "id": f"R{r.region_id}",
                "region_id": r.region_id,
                "layer": "foreground" if r.region_id in fg_id_set else "background",
                "color_name": r.color_name,
                "pixel_count": r.pixel_count,
                "area_ratio": r.area_ratio,
                "hex": r.mean_hex,
                "oklch": list(r.mean_oklch),
                "bbox": r.bbox_cartesian,
                "bbox_px": r.bbox_px,
                "bbox_norm": r.bbox_norm,
                "dimensions_px": r.dimensions_px,
                "centroid": r.centroid_cartesian,
                "centroid_px": r.centroid_px,
                "centroid_norm": r.centroid_norm,
                "ellipse_norm": r.ellipse_norm,
                "touches_border": r.touches_border,
                "neighbors": [f"R{nb}" for nb in r.neighbors],
            }
            for r in seg.regions
        ],
        "relations": [rl.model_dump() for rl in rels[:40]],
    }


def summarize_for_llm(audit: AuditReport) -> str:
    """Compact, zero-hallucination diagnostic summary readable by any text-only LLM."""
    lines = [
        f"GraphAxis Audit ({audit.width}x{audit.height}, {audit.render_ms:.1f} ms via {audit.render_device}):",
        f"- Nodes: {audit.nodes_visible}/{audit.nodes_total} visible, {audit.nodes_occluded} occluded | entropy={audit.image_entropy:.2f} | coverage={audit.coverage_ratio:.2f}",
    ]
    if audit.contrast_min is not None:
        lines.append(f"- Min text WCAG contrast: {audit.contrast_min:.2f}")
    if "symmetry_x_score" in audit.extra:
        lines.append(
            f"- Bilateral symmetry X: {audit.extra['symmetry_x_score']:.2f} | colors: {', '.join(audit.extra.get('dominant_colors_hex', []))}"
        )
    clipped = audit.extra.get("edge_clipped_nodes", [])
    if clipped:
        lines.append(f"- Edge-clipped nodes: {', '.join(clipped)}")
    for na in audit.node_audits:
        if na.occluded:
            if na.occluded_by:
                lines.append(
                    f"- ISSUE: node '{na.node_id}' ({na.primitive}) is fully occluded by: {', '.join(na.occluded_by)}."
                )
            else:
                lines.append(
                    f"- ISSUE: node '{na.node_id}' ({na.primitive}) is fully occluded/out-of-frame."
                )
        if na.contrast_ratio is not None and na.contrast_ratio < 4.5:
            lines.append(f"- ISSUE: text '{na.node_id}' has low WCAG contrast ({na.contrast_ratio:.2f} < 4.5).")
    key_rels = [r for r in audit.relations if r.relation in ("inside", "above", "below", "left_of", "right_of")][:8]
    if key_rels:
        rel_s = "; ".join(f"{r.subject_id} {r.relation} {r.object_id}" for r in key_rels)
        lines.append(f"- Spatial topology: {rel_s}")
    return "\n".join(lines)
