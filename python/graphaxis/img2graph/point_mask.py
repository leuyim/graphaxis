"""Zero-VRAM SAM-style interactive point/polygon masking & contour extraction.

Uses pure NumPy + Pillow + heapq (zero cv2/scipy/PyTorch, 0 MB VRAM):
- `segment_by_points`: multi-source edge-aware OKLab Dijkstra flood-fill with optional negative points.
- `extract_contour_polygon`: Moore-neighbor contour trace + Ramer-Douglas-Peucker simplification.
- `rasterize_polygon_mask`: fast polygon rasterization (normalized 0..1 or pixel coordinates).
"""

from __future__ import annotations

import heapq
import math
import time
from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from PIL import Image, ImageDraw

from .metrics import rgb_to_oklch_array
from .segmenter import classify_oklch_color


def _ensure_rgba_u8(rgba: np.ndarray) -> np.ndarray:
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
    return arr


def _rdp_simplify(pts: list[tuple[float, float]], eps: float) -> list[tuple[float, float]]:
    if len(pts) <= 2:
        return pts
    ax, ay = pts[0]
    bx, by = pts[-1]
    dx, dy = bx - ax, by - ay
    denom = math.hypot(dx, dy)
    max_d = -1.0
    max_i = 0
    for i in range(1, len(pts) - 1):
        px, py = pts[i]
        if denom < 1e-9:
            d = math.hypot(px - ax, py - ay)
        else:
            d = abs(dy * px - dx * py + bx * ay - by * ax) / denom
        if d > max_d:
            max_d = d
            max_i = i
    if max_d > eps:
        left = _rdp_simplify(pts[: max_i + 1], eps)
        right = _rdp_simplify(pts[max_i:], eps)
        return left[:-1] + right
    return [pts[0], pts[-1]]


def _largest_component_bool(grid: np.ndarray) -> np.ndarray:
    h, w = grid.shape
    data = grid.tolist()
    visited = [[False] * w for _ in range(h)]
    best_cells: list[tuple[int, int]] = []
    for y0 in range(h):
        row = data[y0]
        vrow = visited[y0]
        for x0 in range(w):
            if not row[x0] or vrow[x0]:
                continue
            vrow[x0] = True
            stack = [(y0, x0)]
            cells: list[tuple[int, int]] = []
            while stack:
                cy, cx = stack.pop()
                cells.append((cy, cx))
                if cy > 0 and data[cy - 1][cx] and not visited[cy - 1][cx]:
                    visited[cy - 1][cx] = True
                    stack.append((cy - 1, cx))
                if cy + 1 < h and data[cy + 1][cx] and not visited[cy + 1][cx]:
                    visited[cy + 1][cx] = True
                    stack.append((cy + 1, cx))
                if cx > 0 and data[cy][cx - 1] and not visited[cy][cx - 1]:
                    visited[cy][cx - 1] = True
                    stack.append((cy, cx - 1))
                if cx + 1 < w and data[cy][cx + 1] and not visited[cy][cx + 1]:
                    visited[cy][cx + 1] = True
                    stack.append((cy, cx + 1))
            if len(cells) > len(best_cells):
                best_cells = cells
    out = np.zeros((h, w), dtype=bool)
    for cy, cx in best_cells:
        out[cy, cx] = True
    return out


def _bbox_poly_norm(mask_bool: np.ndarray) -> list[list[float]]:
    h, w = mask_bool.shape
    ys, xs = np.where(mask_bool)
    if ys.size == 0:
        return []
    wd = max(float(w - 1), 1.0)
    hd = max(float(h - 1), 1.0)
    x1 = round(int(xs.min()) / wd, 4)
    y1 = round(int(ys.min()) / hd, 4)
    x2 = round(int(xs.max()) / wd, 4)
    y2 = round(int(ys.max()) / hd, 4)
    return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]


def extract_contour_polygon(
    mask_bool: np.ndarray,
    *,
    max_vertices: int = 24,
    work_dim: int = 128,
) -> list[list[float]]:
    """Extract a simplified normalized [0..1] contour polygon via Moore-neighbor tracing + RDP."""
    m = np.asarray(mask_bool, dtype=bool)
    if m.ndim != 2 or not np.any(m):
        return []
    h, w = m.shape
    scale = min(1.0, float(work_dim) / float(max(h, w)))
    wh = max(8, int(round(h * scale)))
    ww = max(8, int(round(w * scale)))
    small = np.asarray(
        Image.fromarray(m.astype(np.uint8) * 255, mode="L").resize((ww, wh), Image.Resampling.NEAREST),
        dtype=np.uint8,
    ) > 127
    if int(np.sum(small)) < 4:
        return _bbox_poly_norm(m)

    comp = _largest_component_bool(small)
    grid = comp.tolist()
    # Find top-most, left-most foreground pixel
    start: Optional[tuple[int, int]] = None
    for y in range(wh):
        for x in range(ww):
            if grid[y][x]:
                start = (y, x)
                break
        if start is not None:
            break
    if start is None:
        return _bbox_poly_norm(m)

    # Clockwise 8-neighbor offsets (dy, dx)
    dirs = [(-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1)]
    cur = start
    back_dir = 6  # came from west
    contour: list[tuple[float, float]] = []
    max_steps = wh * ww * 2 + 16
    for step in range(max_steps):
        contour.append((cur[1] / max(float(ww - 1), 1.0), cur[0] / max(float(wh - 1), 1.0)))
        found = False
        for k in range(8):
            di = (back_dir + 1 + k) % 8
            ny = cur[0] + dirs[di][0]
            nx = cur[1] + dirs[di][1]
            if 0 <= ny < wh and 0 <= nx < ww and grid[ny][nx]:
                cur = (ny, nx)
                back_dir = (di + 4) % 8
                found = True
                break
        if not found:
            break
        if cur == start and step > 2:
            break

    if len(contour) < 4:
        return _bbox_poly_norm(m)

    # Split closed loop into two halves at farthest point for clean closed RDP simplification
    sx, sy = contour[0]
    far_i = max(range(1, len(contour)), key=lambda i: (contour[i][0] - sx) ** 2 + (contour[i][1] - sy) ** 2)
    eps = 0.008
    target_v = max(4, min(64, int(max_vertices)))
    simp: list[tuple[float, float]] = contour
    for _ in range(10):
        h1 = _rdp_simplify(contour[: far_i + 1], eps)
        h2 = _rdp_simplify(contour[far_i:] + [contour[0]], eps)
        simp = h1[:-1] + h2[:-1]
        if len(simp) <= target_v:
            break
        eps *= 1.45

    if len(simp) < 3:
        return _bbox_poly_norm(m)
    if len(simp) > target_v:
        stride = max(1, len(simp) // target_v)
        simp = simp[::stride][:target_v]
    return [[round(max(0.0, min(1.0, px)), 4), round(max(0.0, min(1.0, py)), 4)] for px, py in simp]


def rasterize_polygon_mask(polygon: list[list[float]], w: int, h: int) -> np.ndarray:
    """Rasterize a validated polygon (normalized 0..1 or pixel coords) into a boolean [H, W] mask."""
    if not isinstance(polygon, (list, tuple)) or len(polygon) < 3 or len(polygon) > 256:
        raise ValueError("polygon must contain between 3 and 256 [x, y] vertices.")
    coords: list[tuple[float, float]] = []
    max_abs = 0.0
    for item in polygon:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"Invalid polygon vertex: {item!r}")
        fx = float(item[0])
        fy = float(item[1])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError(f"Non-finite polygon vertex: {item!r}")
        max_abs = max(max_abs, abs(fx), abs(fy))
        coords.append((fx, fy))

    if max_abs <= 1.5:
        pts_px = [(fx * max(w - 1, 1), fy * max(h - 1, 1)) for fx, fy in coords]
    else:
        pts_px = coords

    img = Image.new("L", (max(1, int(w)), max(1, int(h))), 0)
    draw = ImageDraw.Draw(img)
    draw.polygon(pts_px, fill=255)
    return np.asarray(img, dtype=np.uint8) > 127


def _fill_interior_holes(mask_small: np.ndarray) -> np.ndarray:
    """Fill enclosed holes inside a binary mask via border flood-fill (zero scipy/cv2)."""
    h, w = mask_small.shape
    bg = (~mask_small).tolist()
    ext = [[False] * w for _ in range(h)]
    stack: list[tuple[int, int]] = []
    for x in range(w):
        if bg[0][x] and not ext[0][x]:
            ext[0][x] = True
            stack.append((0, x))
        if bg[h - 1][x] and not ext[h - 1][x]:
            ext[h - 1][x] = True
            stack.append((h - 1, x))
    for y in range(h):
        if bg[y][0] and not ext[y][0]:
            ext[y][0] = True
            stack.append((y, 0))
        if bg[y][w - 1] and not ext[y][w - 1]:
            ext[y][w - 1] = True
            stack.append((y, w - 1))
    while stack:
        cy, cx = stack.pop()
        if cy > 0 and bg[cy - 1][cx] and not ext[cy - 1][cx]:
            ext[cy - 1][cx] = True
            stack.append((cy - 1, cx))
        if cy + 1 < h and bg[cy + 1][cx] and not ext[cy + 1][cx]:
            ext[cy + 1][cx] = True
            stack.append((cy + 1, cx))
        if cx > 0 and bg[cy][cx - 1] and not ext[cy][cx - 1]:
            ext[cy][cx - 1] = True
            stack.append((cy, cx - 1))
        if cx + 1 < w and bg[cy][cx + 1] and not ext[cy][cx + 1]:
            ext[cy][cx + 1] = True
            stack.append((cy, cx + 1))
    out = np.asarray(ext, dtype=bool)
    return ~out


def _oklab_from_rgb_u8(rgb_u8: np.ndarray) -> np.ndarray:
    lch = rgb_to_oklch_array(rgb_u8)
    hr = np.radians(lch[..., 2])
    out = np.empty_like(lch, dtype=np.float32)
    out[..., 0] = lch[..., 0]
    out[..., 1] = lch[..., 1] * np.cos(hr) * 2.2
    out[..., 2] = lch[..., 1] * np.sin(hr) * 2.2
    return out


def _edge_magnitude(ok_l: np.ndarray) -> np.ndarray:
    """Fast vectorized Sobel gradient magnitude normalized to [0..1]."""
    p = np.pad(ok_l, 1, mode="edge")
    gx = (
        (p[:-2, 2:] + 2.0 * p[1:-1, 2:] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[1:-1, :-2] + p[2:, :-2])
    )
    gy = (
        (p[2:, :-2] + 2.0 * p[2:, 1:-1] + p[2:, 2:])
        - (p[:-2, :-2] + 2.0 * p[:-2, 1:-1] + p[:-2, 2:])
    )
    mag = np.sqrt(gx * gx + gy * gy)
    mmax = float(np.percentile(mag, 99.0)) if mag.size else 1.0
    if mmax < 1e-6:
        return np.zeros_like(ok_l, dtype=np.float32)
    return np.clip(mag / mmax, 0.0, 1.0).astype(np.float32)


def _normalize_seed_points(
    points: list[list[float]],
    orig_w: int,
    orig_h: int,
    work_w: int,
    work_h: int,
) -> list[tuple[int, int]]:
    if not isinstance(points, (list, tuple)) or not points:
        raise ValueError("points must be a non-empty list of [x, y] coordinates.")
    if len(points) > 32:
        raise ValueError("At most 32 seed points are allowed.")
    parsed: list[tuple[float, float]] = []
    max_abs = 0.0
    for item in points:
        if not isinstance(item, (list, tuple)) or len(item) < 2:
            raise ValueError(f"Invalid point coordinate: {item!r}")
        fx = float(item[0])
        fy = float(item[1])
        if not (math.isfinite(fx) and math.isfinite(fy)):
            raise ValueError(f"Non-finite point coordinate: {item!r}")
        max_abs = max(max_abs, abs(fx), abs(fy))
        parsed.append((fx, fy))
    is_norm = max_abs <= 1.5
    seeds: list[tuple[int, int]] = []
    for fx, fy in parsed:
        nx = fx if is_norm else (fx / max(float(orig_w - 1), 1.0))
        ny = fy if is_norm else (fy / max(float(orig_h - 1), 1.0))
        nx = max(0.0, min(1.0, nx))
        ny = max(0.0, min(1.0, ny))
        sx = int(round(nx * (work_w - 1)))
        sy = int(round(ny * (work_h - 1)))
        seeds.append((sy, sx))
    return seeds


def _run_edge_dijkstra(
    lab: np.ndarray,
    grad: np.ndarray,
    seeds: list[tuple[int, int]],
    *,
    max_cost: float,
    edge_weight: float,
) -> np.ndarray:
    """Minimax geodesic-barrier Dijkstra: flat cost inside textured regions, hard wall at real edges.

    Unlike additive path sums (which stall on leather/fabric grain across large objects), minimax
    tracks the strongest color/edge barrier crossed since the seed so a single click fills the
    entire clicked region right up to its true stitching/object boundary.
    """
    h, w, _ = lab.shape
    inf = 1e9
    dist = np.full((h, w), inf, dtype=np.float32)
    lab_l = lab[..., 0]
    lab_a = lab[..., 1]
    lab_b = lab[..., 2]

    refs: list[tuple[float, float, float]] = []
    pq: list[tuple[float, int, int, int]] = []
    for idx, (sy, sx) in enumerate(seeds):
        y0, y1 = max(0, sy - 1), min(h, sy + 2)
        x0, x1 = max(0, sx - 1), min(w, sx + 2)
        patch = lab[y0:y1, x0:x1].reshape(-1, 3)
        med = np.median(patch, axis=0)
        refs.append((float(med[0]), float(med[1]), float(med[2])))
        dist[sy, sx] = 0.0
        heapq.heappush(pq, (0.0, sy, sx, idx))

    eff_edge = min(edge_weight, 1.5)
    while pq:
        d, y, x, ridx = heapq.heappop(pq)
        if d > float(dist[y, x]) + 1e-6 or d > max_cost:
            continue
        ul = float(lab_l[y, x])
        ua = float(lab_a[y, x])
        ub = float(lab_b[y, x])
        rl, ra, rb = refs[ridx]
        for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
            if ny < 0 or ny >= h or nx < 0 or nx >= w:
                continue
            vl = float(lab_l[ny, nx])
            va = float(lab_a[ny, nx])
            vb = float(lab_b[ny, nx])
            dl = vl - ul
            da = va - ua
            db = vb - ub
            d_adj = math.sqrt(dl * dl + da * da + db * db)
            r_dl = vl - rl
            r_da = va - ra
            r_db = vb - rb
            d_ref = math.sqrt(r_dl * r_dl + r_da * r_da + r_db * r_db)
            g_wall = max(0.0, float(grad[ny, nx]) - 0.22) * eff_edge
            barrier = d_ref * 1.0 + d_adj * 0.65 + g_wall
            # Minimax barrier + tiny geodesic hop tie-breaker so negative points split evenly by distance
            nd = (barrier if barrier > d else d) + 0.001
            if nd <= max_cost and nd < float(dist[ny, nx]):
                dist[ny, nx] = nd
                heapq.heappush(pq, (nd, ny, nx, ridx))
    return dist


@dataclass
class PointMaskResult:
    """Result of zero-VRAM interactive point-prompt segmentation."""

    mask: np.ndarray
    width: int
    height: int
    pixel_count: int
    area_ratio: float
    bbox_px: list[int]
    bbox_norm: list[float]
    dimensions_px: list[int]
    centroid_px: list[int]
    centroid_norm: list[float]
    ellipse_norm: list[float]
    polygon_norm: list[list[float]]
    mean_hex: str
    color_name: str
    mask_ms: float
    alpha_matte: Optional[np.ndarray] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "width": self.width,
            "height": self.height,
            "pixel_count": self.pixel_count,
            "area_ratio": self.area_ratio,
            "bbox_px": self.bbox_px,
            "bbox_norm": self.bbox_norm,
            "dimensions_px": self.dimensions_px,
            "centroid_px": self.centroid_px,
            "centroid_norm": self.centroid_norm,
            "ellipse_norm": self.ellipse_norm,
            "polygon_norm": self.polygon_norm,
            "mean_hex": self.mean_hex,
            "color_name": self.color_name,
            "mask_ms": self.mask_ms,
            "recommended_edit_op": {
                "op": "recolor",
                "roi_polygon": self.polygon_norm,
                "color": "<TARGET_HEX>",
            },
        }


def segment_by_points(
    rgba: np.ndarray,
    points: list[list[float]],
    *,
    negative_points: Optional[list[list[float]]] = None,
    roi_box: Optional[list[float]] = None,
    threshold: float = 0.28,
    edge_weight: float = 2.6,
    work_dim: int = 192,
) -> PointMaskResult:
    """Zero-VRAM SAM-style point prompt segmentation using native Rust full-res minimax Dijkstra + RGB guided filter."""
    t0 = time.perf_counter()
    arr = _ensure_rgba_u8(rgba)
    h, w = arr.shape[:2]
    thr = float(threshold) if math.isfinite(float(threshold)) else 0.28
    thr = max(0.05, min(1.0, thr))
    ew = max(0.0, min(10.0, float(edge_weight)))
    alpha_matte: Optional[np.ndarray] = None
    mask_full: Optional[np.ndarray] = None

    # Validate & extract float pairs
    def _clean_pts(raw_pts: Optional[list[list[float]]]) -> list[tuple[float, float]]:
        if not raw_pts:
            return []
        if len(raw_pts) > 32:
            raise ValueError("At most 32 seed points are allowed.")
        out: list[tuple[float, float]] = []
        for item in raw_pts:
            if not isinstance(item, (list, tuple)) or len(item) < 2:
                raise ValueError(f"Invalid point coordinate: {item!r}")
            fx, fy = float(item[0]), float(item[1])
            if not (math.isfinite(fx) and math.isfinite(fy)):
                raise ValueError(f"Non-finite point coordinate: {item!r}")
            out.append((fx, fy))
        return out

    pos_clean = _clean_pts(points)
    if not pos_clean:
        raise ValueError("points must be a non-empty list of [x, y] coordinates.")
    neg_clean = _clean_pts(negative_points)

    # Fast native Rust path (full native resolution up to 1024px + sub-pixel RGB Color Guided Filter!)
    if max(w, h) <= 1024:
        try:
            from .. import _native
            rgb_bytes = np.ascontiguousarray(arr[..., :3], dtype=np.uint8).tobytes()
            raw_res = _native.point_segment_native(
                rgb_bytes, w, h, pos_clean, neg_clean, threshold=thr, edge_weight=min(ew, 1.5)
            )
            mask_full = (np.frombuffer(raw_res["mask"], dtype=np.uint8).reshape((h, w)) != 0).copy()
            alpha_matte = np.frombuffer(raw_res["alpha"], dtype=np.float32).reshape((h, w)).copy()
        except Exception:
            mask_full = None
            alpha_matte = None

    if mask_full is None:
        scale = min(1.0, float(max(32, min(256, int(work_dim)))) / float(max(h, w)))
        wh = max(16, int(round(h * scale)))
        ww = max(16, int(round(w * scale)))
        small_rgb = np.asarray(
            Image.fromarray(arr[..., :3], mode="RGB").resize((ww, wh), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        )
        lab = _oklab_from_rgb_u8(small_rgb)
        grad = _edge_magnitude(lab[..., 0])

        pos_seeds = _normalize_seed_points(points, w, h, ww, wh)
        max_cost = max(0.08, thr) * 2.2

        dist_pos = _run_edge_dijkstra(lab, grad, pos_seeds, max_cost=max_cost, edge_weight=ew)
        mask_small = dist_pos <= max_cost

        if negative_points:
            neg_seeds = _normalize_seed_points(negative_points, w, h, ww, wh)
            dist_neg = _run_edge_dijkstra(lab, grad, neg_seeds, max_cost=max_cost * 1.5, edge_weight=ew)
            mask_small = mask_small & (dist_pos < dist_neg)

        # Fill tiny enclosed specular holes without expanding past detected borders
        if np.any(mask_small):
            mask_small = _fill_interior_holes(mask_small)

        # Upsample smooth anti-aliased binary mask back to original resolution (eliminates diagonal stair-stepping)
        mask_full = np.asarray(
            Image.fromarray(mask_small.astype(np.uint8) * 255, mode="L").resize((w, h), Image.Resampling.BILINEAR),
            dtype=np.uint8,
        ) > 110

    if roi_box is not None and len(roi_box) == 4:
        x1, y1, x2, y2 = [float(v) for v in roi_box]
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.05:
            px1, px2 = x1 * w, x2 * w
            py1, py2 = y1 * h, y2 * h
        else:
            px1, px2, py1, py2 = x1, x2, y1, y2
        ix0 = max(0, min(w, int(round(min(px1, px2)))))
        ix1 = max(0, min(w, int(round(max(px1, px2)))))
        iy0 = max(0, min(h, int(round(min(py1, py2)))))
        iy1 = max(0, min(h, int(round(max(py1, py2)))))
        clip_m = np.zeros((h, w), dtype=bool)
        if ix1 > ix0 and iy1 > iy0:
            clip_m[iy0:iy1, ix0:ix1] = True
        mask_full = mask_full & clip_m
        if alpha_matte is not None:
            alpha_matte = np.where(clip_m, alpha_matte, 0.0)

    cnt = int(np.sum(mask_full))
    total_px = float(max(w * h, 1))
    w_denom = max(float(w - 1), 1.0)
    h_denom = max(float(h - 1), 1.0)

    if cnt > 0:
        ys, xs = np.where(mask_full)
        x1_px, x2_px = int(xs.min()), int(xs.max())
        y1_px, y2_px = int(ys.min()), int(ys.max())
        cx_px = int(round(float(xs.mean())))
        cy_px = int(round(float(ys.mean())))
        bx1_n = round(x1_px / w_denom, 4)
        by1_n = round(y1_px / h_denom, 4)
        bx2_n = round(x2_px / w_denom, 4)
        by2_n = round(y2_px / h_denom, 4)
        ellipse_n = [
            round((bx1_n + bx2_n) * 0.5, 4),
            round((by1_n + by2_n) * 0.5, 4),
            round(max((bx2_n - bx1_n) * 0.5, 0.001), 4),
            round(max((by2_n - by1_n) * 0.5, 0.001), 4),
        ]
        rgb_vals = arr[..., :3][mask_full]
        med_rgb = np.median(rgb_vals, axis=0)
        mr, mg, mb = int(round(med_rgb[0])), int(round(med_rgb[1])), int(round(med_rgb[2]))
        mean_hex = f"#{mr:02x}{mg:02x}{mb:02x}"
        ok_med = rgb_to_oklch_array(np.asarray([[[mr, mg, mb]]], dtype=np.uint8))[0, 0]
        cname = classify_oklch_color(float(ok_med[0]), float(ok_med[1]), float(ok_med[2]))
        poly_n = extract_contour_polygon(mask_full)
        bbox_px = [x1_px, y1_px, x2_px, y2_px]
        bbox_n = [bx1_n, by1_n, bx2_n, by2_n]
        dims = [x2_px - x1_px + 1, y2_px - y1_px + 1]
        c_px = [cx_px, cy_px]
        c_n = [round(float(xs.mean()) / w_denom, 4), round(float(ys.mean()) / h_denom, 4)]
    else:
        bbox_px, bbox_n, dims, c_px, c_n = [], [], [0, 0], [], []
        ellipse_n, poly_n = [], []
        mean_hex, cname = "#000000", "black"

    ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return PointMaskResult(
        mask=mask_full,
        width=w,
        height=h,
        pixel_count=cnt,
        area_ratio=round(cnt / total_px, 4),
        bbox_px=bbox_px,
        bbox_norm=bbox_n,
        dimensions_px=dims,
        centroid_px=c_px,
        centroid_norm=c_n,
        ellipse_norm=ellipse_n,
        polygon_norm=poly_n,
        mean_hex=mean_hex,
        color_name=cname,
        mask_ms=ms,
        alpha_matte=alpha_matte,
    )
