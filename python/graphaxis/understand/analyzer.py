"""Deterministic Cartesian spatial topology & composition analyzer (zero hallucination)."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import numpy as np

from ..img2graph.segmenter import segment_image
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


def analyze_image(rgba: np.ndarray, *, n_regions: int = 12) -> dict[str, Any]:
    """Deterministically understand an external image without calling a VLM."""
    seg = segment_image(rgba, n_regions=n_regions)
    items = [
        (f"R{r.region_id}", r.bbox_cartesian, r.centroid_cartesian, 0.5 if not r.touches_border else 0.1)
        for r in seg.regions
    ]
    rels = _compute_relations(items)
    arr = np.asarray(rgba)
    return {
        "width": seg.width,
        "height": seg.height,
        "segment_ms": seg.segment_ms,
        "region_count": len(seg.regions),
        "symmetry_x_score": _symmetry_x_score(arr),
        "dominant_colors_hex": _dominant_colors(arr, k=5),
        "mean_brightness": round(float(np.mean(arr[..., :3]) / 255.0), 3),
        "regions": [
            {
                "id": f"R{r.region_id}",
                "area_ratio": r.area_ratio,
                "hex": r.mean_hex,
                "oklch": list(r.mean_oklch),
                "bbox": r.bbox_cartesian,
                "centroid": r.centroid_cartesian,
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
