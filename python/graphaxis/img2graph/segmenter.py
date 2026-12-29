"""Zero-SAM / Zero-DINO fast mathematical image region segmentation (SLIC-like Lab+XY)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image

from .metrics import rgb_to_lab_array, rgb_to_oklch_array


def classify_oklch_color(l: float, c: float, h: float) -> str:
    """Classify an OKLCH color into a canonical perceptual name."""
    hue = float(h) % 360.0
    if l <= 0.24 and c <= 0.085:
        if 85.0 <= hue <= 172.0 and c >= 0.022:
            return "dark_green"
        return "black"
    if l <= 0.45 and c <= 0.088 and not (85.0 <= hue <= 172.0 and c >= 0.022):
        return "black" if l <= 0.34 else "dark_gray"
    if l >= 0.78 and c <= 0.065:
        return "white"
    if c < 0.05:
        return "dark_gray" if l < 0.42 else ("white" if l >= 0.85 else "gray")
    if 85.0 <= hue < 172.0:
        return "dark_green" if l < 0.36 else "green"
    if 172.0 <= hue < 215.0:
        return "cyan"
    if 215.0 <= hue < 275.0:
        return "blue"
    if 275.0 <= hue < 325.0:
        return "purple"
    if 325.0 <= hue < 352.0:
        return "pink"
    if hue >= 352.0 or hue < 30.0:
        return "brown" if (l < 0.42 and c < 0.14) else "red"
    if 30.0 <= hue < 65.0:
        return "brown" if (l < 0.46 and c < 0.14) else "orange"
    return "yellow"


@dataclass
class RegionInfo:
    region_id: int
    pixel_count: int
    area_ratio: float
    mean_rgb: tuple[int, int, int]
    mean_hex: str
    mean_oklch: tuple[float, float, float]
    bbox_cartesian: list[float]      # [min_x, min_y, max_x, max_y]
    centroid_cartesian: list[float]  # [cx, cy]
    touches_border: bool
    neighbors: list[int] = field(default_factory=list)
    bbox_px: list[int] = field(default_factory=list)          # [x1, y1, x2, y2]
    bbox_norm: list[float] = field(default_factory=list)      # [x1, y1, x2, y2] in 0..1 top-down
    centroid_px: list[int] = field(default_factory=list)      # [cx, cy]
    centroid_norm: list[float] = field(default_factory=list)  # [cx, cy] in 0..1 top-down
    dimensions_px: list[int] = field(default_factory=list)    # [w_px, h_px]
    ellipse_norm: list[float] = field(default_factory=list)   # [cx, cy, rx, ry] in 0..1 top-down
    color_name: str = ""


@dataclass
class SegmentationResult:
    width: int
    height: int
    labels: np.ndarray  # int32 [H, W] region_id in 0..N-1
    regions: list[RegionInfo]
    segment_ms: float

    def mask_for(self, region_ids: list[int]) -> np.ndarray:
        if not region_ids:
            return np.zeros((self.height, self.width), dtype=bool)
        return np.isin(self.labels, np.asarray(region_ids, dtype=np.int32))


def segment_image(
    rgba: np.ndarray,
    *,
    n_regions: int = 16,
    compactness: float = 14.0,
    iterations: int = 8,
    work_max_dim: int = 192,
) -> SegmentationResult:
    """Segment an image into compact perceptual regions using vectorized Lab+Cartesian k-means."""
    start = time.perf_counter()
    arr = np.asarray(rgba)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr], axis=-1)
    if arr.dtype != np.uint8:
        arr = (np.nan_to_num(np.clip(arr.astype(np.float32), 0.0, 1.0), nan=0.0) * 255.0 + 0.5).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    if arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        arr = np.concatenate([arr, alpha], axis=2)
    h, w = arr.shape[:2]
    aspect = w / max(h, 1)

    # Downscale working image for fast CPU segmentation
    scale = min(1.0, work_max_dim / float(max(h, w)))
    wh = max(16, int(round(h * scale)))
    ww = max(16, int(round(w * scale)))
    small = np.asarray(
        Image.fromarray(arr[..., :3], mode="RGB").resize((ww, wh), Image.Resampling.BILINEAR),
        dtype=np.uint8,
    )

    lab = rgb_to_lab_array(small)
    xs = ((np.arange(ww, dtype=np.float32) + 0.5) / ww * 2.0 - 1.0) * aspect
    ys = 1.0 - (np.arange(wh, dtype=np.float32) + 0.5) / wh * 2.0
    gx, gy = np.meshgrid(xs, ys)

    # 5D feature space: [L, a, b, w_xy * x, w_xy * y]
    n_k = max(2, min(n_regions, ww * wh // 16))
    grid_step = math.sqrt((2.0 * aspect * 2.0) / n_k)
    xy_weight = float(compactness) / max(grid_step, 0.1)
    feats = np.stack([lab[..., 0], lab[..., 1], lab[..., 2], gx * xy_weight, gy * xy_weight], axis=-1)
    flat = feats.reshape(-1, 5)

    # Deterministic grid-seeded initial centers
    nx = max(1, int(round(math.sqrt(n_k * aspect))))
    ny = max(1, int(math.ceil(n_k / nx)))
    cx_idx = np.linspace(ww * 0.1, ww * 0.9, nx).astype(int)
    cy_idx = np.linspace(wh * 0.1, wh * 0.9, ny).astype(int)
    seeds: list[np.ndarray] = []
    for cy in cy_idx:
        for cx in cx_idx:
            if len(seeds) < n_k:
                seeds.append(feats[min(cy, wh - 1), min(cx, ww - 1)].copy())
    centers = np.stack(seeds, axis=0).astype(np.float32)

    labels_flat = np.zeros(flat.shape[0], dtype=np.int32)
    for _ in range(max(2, iterations)):
        # Vectorized squared Euclidean distance to K centers (memory bounded via chunking)
        best_dist = np.full(flat.shape[0], np.inf, dtype=np.float32)
        best_idx = np.zeros(flat.shape[0], dtype=np.int32)
        for ci in range(len(centers)):
            diff = flat - centers[ci]
            d2 = np.sum(diff * diff, axis=1)
            upd = d2 < best_dist
            best_dist[upd] = d2[upd]
            best_idx[upd] = ci
        if np.array_equal(best_idx, labels_flat):
            break
        labels_flat = best_idx
        for ci in range(len(centers)):
            m = labels_flat == ci
            if np.any(m):
                centers[ci] = flat[m].mean(axis=0)

    labels_small = labels_flat.reshape((wh, ww))
    # Upsample crisp labels to full resolution
    labels = np.asarray(
        Image.fromarray(labels_small.astype(np.int32), mode="I").resize((w, h), Image.Resampling.NEAREST),
        dtype=np.int32,
    )

    # Compact surviving region IDs sequentially
    unique_ids = np.unique(labels)
    remap = np.zeros(int(unique_ids.max()) + 1, dtype=np.int32)
    for new_id, old_id in enumerate(unique_ids):
        remap[old_id] = new_id
    labels = remap[labels]
    num_regions = len(unique_ids)

    # Compute adjacency matrix fast from horizontal/vertical label transitions
    adj: list[set[int]] = [set() for _ in range(num_regions)]
    dh = labels[:, :-1] != labels[:, 1:]
    if np.any(dh):
        pairs = np.unique(np.stack([labels[:, :-1][dh], labels[:, 1:][dh]], axis=1), axis=0)
        for a, b in pairs:
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))
    dv = labels[:-1, :] != labels[1:, :]
    if np.any(dv):
        pairs = np.unique(np.stack([labels[:-1, :][dv], labels[1:, :][dv]], axis=1), axis=0)
        for a, b in pairs:
            adj[int(a)].add(int(b))
            adj[int(b)].add(int(a))

    # Full-res Cartesian grid for accurate bboxes/centroids
    fxs = ((np.arange(w, dtype=np.float32) + 0.5) / w * 2.0 - 1.0) * aspect
    fys = 1.0 - (np.arange(h, dtype=np.float32) + 0.5) / h * 2.0
    fgx, fgy = np.meshgrid(fxs, fys)
    total_px = float(w * h)
    oklch_full = rgb_to_oklch_array(arr[..., :3])

    border_ids = set(
        int(v)
        for v in np.concatenate([labels[0, :], labels[-1, :], labels[:, 0], labels[:, -1]])
    )

    regions: list[RegionInfo] = []
    for rid in range(num_regions):
        m = labels == rid
        cnt = int(np.sum(m))
        if cnt == 0:
            continue
        rgb_m = arr[..., :3][m].mean(axis=0)
        mr, mg, mb = int(round(rgb_m[0])), int(round(rgb_m[1])), int(round(rgb_m[2]))
        ok_m = oklch_full[m].mean(axis=0)
        rx_vals = fgx[m]
        ry_vals = fgy[m]
        ys_r, xs_r = np.where(m)
        x1_px, x2_px = int(xs_r.min()), int(xs_r.max())
        y1_px, y2_px = int(ys_r.min()), int(ys_r.max())
        cx_px = int(round(float(xs_r.mean())))
        cy_px = int(round(float(ys_r.mean())))
        w_denom = max(float(w - 1), 1.0)
        h_denom = max(float(h - 1), 1.0)
        bx1_n = round(x1_px / w_denom, 4)
        by1_n = round(y1_px / h_denom, 4)
        bx2_n = round(x2_px / w_denom, 4)
        by2_n = round(y2_px / h_denom, 4)
        ok_l_m = float(ok_m[0])
        ok_c_m = float(ok_m[1])
        ok_h_m = float(ok_m[2])
        regions.append(
            RegionInfo(
                region_id=rid,
                pixel_count=cnt,
                area_ratio=round(cnt / total_px, 4),
                mean_rgb=(mr, mg, mb),
                mean_hex=f"#{mr:02x}{mg:02x}{mb:02x}",
                mean_oklch=(round(ok_l_m, 4), round(ok_c_m, 4), round(ok_h_m, 1)),
                bbox_cartesian=[
                    round(float(rx_vals.min()), 3),
                    round(float(ry_vals.min()), 3),
                    round(float(rx_vals.max()), 3),
                    round(float(ry_vals.max()), 3),
                ],
                centroid_cartesian=[round(float(rx_vals.mean()), 3), round(float(ry_vals.mean()), 3)],
                touches_border=(rid in border_ids),
                neighbors=sorted(adj[rid]),
                bbox_px=[x1_px, y1_px, x2_px, y2_px],
                bbox_norm=[bx1_n, by1_n, bx2_n, by2_n],
                centroid_px=[cx_px, cy_px],
                centroid_norm=[round(float(xs_r.mean()) / w_denom, 4), round(float(ys_r.mean()) / h_denom, 4)],
                dimensions_px=[x2_px - x1_px + 1, y2_px - y1_px + 1],
                ellipse_norm=[
                    round((bx1_n + bx2_n) * 0.5, 4),
                    round((by1_n + by2_n) * 0.5, 4),
                    round(max((bx2_n - bx1_n) * 0.5, 0.001), 4),
                    round(max((by2_n - by1_n) * 0.5, 0.001), 4),
                ],
                color_name=classify_oklch_color(ok_l_m, ok_c_m, ok_h_m),
            )
        )

    seg_ms = round((time.perf_counter() - start) * 1000.0, 2)
    return SegmentationResult(width=w, height=h, labels=labels, regions=regions, segment_ms=seg_ms)


def select_regions_by_query(
    seg: SegmentationResult,
    *,
    region_ids: Optional[list[int]] = None,
    position: Optional[str] = None,
    border_only: bool = False,
    non_border_only: bool = False,
    color_hex: Optional[str] = None,
) -> list[int]:
    """Deterministically select regions by ID, spatial zone, border touch, or color."""
    if region_ids is not None:
        valid = {r.region_id for r in seg.regions}
        return [rid for rid in region_ids if rid in valid]

    cands = list(seg.regions)
    if border_only:
        cands = [r for r in cands if r.touches_border]
    if non_border_only:
        cands = [r for r in cands if not r.touches_border]

    if position:
        pos = position.lower()
        if pos == "center":
            cands.sort(key=lambda r: math.hypot(r.centroid_cartesian[0], r.centroid_cartesian[1]))
            cands = [r for r in cands if math.hypot(r.centroid_cartesian[0], r.centroid_cartesian[1]) < 0.65] or cands[:1]
        elif pos == "top":
            cands = [r for r in cands if r.centroid_cartesian[1] > 0.25]
        elif pos == "bottom":
            cands = [r for r in cands if r.centroid_cartesian[1] < -0.25]
        elif pos == "left":
            cands = [r for r in cands if r.centroid_cartesian[0] < -0.25]
        elif pos == "right":
            cands = [r for r in cands if r.centroid_cartesian[0] > 0.25]
        elif pos == "background":
            cands = [r for r in cands if r.touches_border]
        elif pos == "foreground":
            cands = [r for r in cands if not r.touches_border]
            if not cands:
                # Fallback: pick regions closest to center
                cands = sorted(seg.regions, key=lambda r: math.hypot(r.centroid_cartesian[0], r.centroid_cartesian[1]))[: max(1, len(seg.regions) // 3)]

    if color_hex and cands:
        h = color_hex.strip().lstrip("#")
        if len(h) == 3:
            h = "".join(ch * 2 for ch in h)
        if len(h) >= 6:
            try:
                tr, tg, tb = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
                cands.sort(key=lambda r: (r.mean_rgb[0] - tr) ** 2 + (r.mean_rgb[1] - tg) ** 2 + (r.mean_rgb[2] - tb) ** 2)
                cands = cands[: max(1, len(cands) // 2)]
            except ValueError:
                pass

    return [r.region_id for r in cands]
