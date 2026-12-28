"""img2graph: decompose any raster image into a Cartesian SceneGraph with SSIM/PSNR verification."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image

from ..ir.schema import MaterialDef, NodeDef, SceneGraph, SceneMeta, Transform2D
from .metrics import compute_mean_delta_e, compute_psnr, compute_ssim
from .segmenter import segment_image


@dataclass
class DecomposeResult:
    scene: SceneGraph
    mode: str
    decompose_ms: float
    ssim: Optional[float] = None
    psnr: Optional[float] = None
    delta_e: Optional[float] = None
    preview_rgba: Optional[np.ndarray] = None


def _rgb_hex(rgb: np.ndarray) -> str:
    r = int(np.clip(round(float(rgb[0])), 0, 255))
    g = int(np.clip(round(float(rgb[1])), 0, 255))
    b = int(np.clip(round(float(rgb[2])), 0, 255))
    return f"#{r:02x}{g:02x}{b:02x}"


def _blur_2d(arr: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return arr
    k = 2 * radius + 1
    p = np.pad(arr, ((radius, radius), (radius, radius)), mode="edge")
    cs = np.cumsum(np.pad(p, ((0, 0), (1, 0)), mode="constant"), axis=1)
    hz = (cs[:, k:] - cs[:, :-k]) / k
    cs2 = np.cumsum(np.pad(hz, ((1, 0), (0, 0)), mode="constant"), axis=0)
    return ((cs2[k:, :] - cs2[:-k, :]) / k).astype(np.float32)


def _fit_gaussians_greedy(
    target01: np.ndarray,
    bg_layer01: np.ndarray,
    n_splats: int,
    start_z: float,
    aspect: float,
) -> list[NodeDef]:
    """Coarse-to-fine error-guided anisotropic 2D Gaussian fitter in centered Cartesian coords."""
    h, w, _ = target01.shape
    xs = ((np.arange(w, dtype=np.float32) + 0.5) / w * 2.0 - 1.0) * aspect
    ys = 1.0 - (np.arange(h, dtype=np.float32) + 0.5) / h * 2.0
    gx, gy = np.meshgrid(xs, ys)

    current = bg_layer01.copy()
    nodes: list[NodeDef] = []
    min_s = 1.4 * (2.0 / max(h, 1))
    base_err_total = float(np.sum((target01 - current) ** 2))

    for i in range(n_splats):
        prog = i / max(n_splats, 1)
        if prog < 0.35:
            blur_r, win_r, amp = 7, 22, 0.90
            scale_cands = (1.1, 1.8)
        elif prog < 0.70:
            blur_r, win_r, amp = 3, 14, 0.92
            scale_cands = (0.75, 1.25)
        else:
            blur_r, win_r, amp = 1, 9, 0.95
            scale_cands = (0.55, 0.95)

        diff = target01 - current
        err = np.sum(diff * diff, axis=-1)
        err_search = _blur_2d(err, blur_r)
        py, px = divmod(int(np.argmax(err_search)), w)
        if float(err[py, px]) < 0.0012 and float(err_search[py, px]) < 0.0012:
            break

        cx = float(gx[py, px])
        cy = float(gy[py, px])

        y0, y1 = max(0, py - win_r), min(h, py + win_r + 1)
        x0, x1 = max(0, px - win_r), min(w, px + win_r + 1)
        diff_p = diff[y0:y1, x0:x1]
        # Reference residual direction from blurred mean around peak
        p_y0, p_y1 = max(0, py - 2), min(h, py + 3)
        p_x0, p_x1 = max(0, px - 2), min(w, px + 3)
        pk_diff = diff[p_y0:p_y1, p_x0:p_x1].mean(axis=(0, 1))
        sim = np.sum(diff_p * pk_diff[None, None, :], axis=-1)
        wts = np.maximum(sim, 0.0)
        w_sum = float(np.sum(wts))

        if w_sum > 1e-6:
            dx = gx[y0:y1, x0:x1] - cx
            dy = gy[y0:y1, x0:x1] - cy
            cxx = float(np.sum(wts * dx * dx) / w_sum)
            cyy = float(np.sum(wts * dy * dy) / w_sum)
            cxy = float(np.sum(wts * dx * dy) / w_sum)
            trace = cxx + cyy
            det = cxx * cyy - cxy * cxy
            disc = math.sqrt(max(trace * trace * 0.25 - det, 0.0))
            lam1 = max(trace * 0.5 + disc, min_s * min_s)
            lam2 = max(trace * 0.5 - disc, min_s * min_s)
            base_sx = math.sqrt(lam1)
            base_sy = math.sqrt(lam2)
            theta_deg = 0.5 * math.degrees(math.atan2(2.0 * cxy, cxx - cyy))
        else:
            base_sx = base_sy = max(min_s * 2.5, 0.08)
            theta_deg = 0.0

        rad = math.radians(theta_deg)
        c, s = math.cos(rad), math.sin(rad)
        rx_full = (gx - cx) * c + (gy - cy) * s
        ry_full = -(gx - cx) * s + (gy - cy) * c

        # Try scale candidates and keep the strictly best error reduction
        best_err = base_err_total
        best_choice: tuple[float, float, np.ndarray, np.ndarray] | None = None
        for sc in scale_cands:
            sx = float(np.clip(base_sx * sc, min_s, 0.95 * aspect))
            sy = float(np.clip(base_sy * sc, min_s, 0.95))
            e = -0.5 * ((rx_full / sx) ** 2 + (ry_full / sy) ** 2)
            g = np.where(e > -10.0, np.exp(e), 0.0).astype(np.float32)
            a = np.clip(amp * g, 0.0, 1.0)
            a2_sum = float(np.sum(a * a))
            if a2_sum <= 1e-6:
                continue
            resid = target01 - current * (1.0 - a[..., None])
            col = np.clip(np.sum(resid * a[..., None], axis=(0, 1)) / a2_sum, 0.0, 1.0)
            cand_cur = current * (1.0 - a[..., None]) + col[None, None, :] * a[..., None]
            cand_err = float(np.sum((target01 - cand_cur) ** 2))
            if cand_err < best_err:
                best_err = cand_err
                best_choice = (sx, sy, col, cand_cur)

        if best_choice is None:
            continue
        sx, sy, col, current = best_choice
        base_err_total = best_err

        z_val = round(start_z + (len(nodes) / max(n_splats, 1)) * (0.95 - start_z), 4)
        nodes.append(
            NodeDef(
                id=f"g{len(nodes):03d}",
                z=z_val,
                type="gaussian2d",
                transform=Transform2D(tx=round(cx, 4), ty=round(cy, 4)),
                fill=_rgb_hex(col * 255.0),
                material=0,
                params={
                    "sx": round(sx, 4),
                    "sy": round(sy, 4),
                    "rot_deg": round(theta_deg, 2),
                    "amplitude": amp,
                },
            )
        )
    return nodes


def image_to_graph(
    rgba: np.ndarray,
    *,
    mode: str = "gaussians",
    n_primitives: int = 64,
    width: Optional[int] = None,
    height: Optional[int] = None,
    verify: bool = True,
    device: str = "auto",
) -> DecomposeResult:
    """Decompose an RGBA/RGB image into an editable Cartesian SceneGraph."""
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
    out_w = int(width or w)
    out_h = int(height or h)
    aspect = out_w / max(out_h, 1)

    # Fit on compact working grid for fast CPU decomposition
    work_max = 128
    scale = min(1.0, work_max / float(max(h, w)))
    wh = max(24, int(round(h * scale)))
    ww = max(24, int(round(w * scale)))
    small = np.asarray(
        Image.fromarray(arr[..., :3], mode="RGB").resize((ww, wh), Image.Resampling.BILINEAR),
        dtype=np.float32,
    ) / 255.0

    # Background vertical gradient from top & bottom borders
    top_col = np.median(small[: max(2, wh // 12), :, :].reshape(-1, 3), axis=0)
    bot_col = np.median(small[-max(2, wh // 12) :, :, :].reshape(-1, 3), axis=0)
    top_hex = _rgb_hex(top_col * 255.0)
    bot_hex = _rgb_hex(bot_col * 255.0)

    ys = np.linspace(1.0, 0.0, wh, dtype=np.float32)[:, None, None]
    bg_layer = bot_col[None, None, :] * (1.0 - ys) + top_col[None, None, :] * ys

    nodes: list[NodeDef] = [
        NodeDef(
            id="bg",
            z=0.0,
            type="bg_grad",
            fill=bot_hex,
            fill2=top_hex,
            grad_angle_deg=90.0,
            material=0,
            params={"angle": 90.0},
        )
    ]

    palette: list[str] = [bot_hex, top_hex]
    materials = [MaterialDef(roughness=0.8, metallic=0.0, elevation=0.0, emissive=0.0, opacity=1.0)]

    mode_low = mode.lower()
    if mode_low == "regions":
        seg = segment_image(arr, n_regions=max(4, min(64, n_primitives)))
        sorted_regs = sorted(seg.regions, key=lambda r: r.area_ratio, reverse=True)
        for i, r in enumerate(sorted_regs):
            bx0, by0, bx1, by1 = r.bbox_cartesian
            rw = max(0.04, bx1 - bx0)
            rh = max(0.04, by1 - by0)
            nodes.append(
                NodeDef(
                    id=f"r{r.region_id:02d}",
                    z=round(0.08 + (i / max(len(sorted_regs), 1)) * 0.8, 4),
                    type="sdf_rbox",
                    transform=Transform2D(tx=r.centroid_cartesian[0], ty=r.centroid_cartesian[1]),
                    fill=r.mean_hex,
                    material=0,
                    softness=0.025,
                    params={"w": round(rw, 4), "h": round(rh, 4), "corner": round(min(rw, rh) * 0.25, 4)},
                    label=f"region_{r.region_id}",
                )
            )
            if len(palette) < 256 and r.mean_hex not in palette:
                palette.append(r.mean_hex)
    elif mode_low == "hybrid":
        n_reg = max(4, min(20, n_primitives // 4))
        seg = segment_image(arr, n_regions=n_reg)
        sorted_regs = sorted(seg.regions, key=lambda r: r.area_ratio, reverse=True)
        for i, r in enumerate(sorted_regs):
            bx0, by0, bx1, by1 = r.bbox_cartesian
            rw = max(0.05, (bx1 - bx0) * 0.85)
            rh = max(0.05, (by1 - by0) * 0.85)
            nodes.append(
                NodeDef(
                    id=f"r{r.region_id:02d}",
                    z=round(0.05 + (i / max(len(sorted_regs), 1)) * 0.25, 4),
                    type="gaussian2d",
                    transform=Transform2D(tx=r.centroid_cartesian[0], ty=r.centroid_cartesian[1]),
                    fill=r.mean_hex,
                    material=0,
                    params={"sx": round(rw * 0.45, 4), "sy": round(rh * 0.45, 4), "rot_deg": 0.0, "amplitude": 0.85},
                    label=f"region_{r.region_id}",
                )
            )
        # Render rough base to get true residual before greedy detail splats
        tmp_scene = SceneGraph(
            meta=SceneMeta(width=ww, height=wh, background=bot_hex, ambient=0.5),
            palette=palette,
            materials=materials,
            nodes=nodes,
        )
        from ..engine.router import GraphAxisEngine

        eng_base = GraphAxisEngine(device="cpu")
        base_res = eng_base.render(tmp_scene, width=ww, height=wh)
        base_arr = base_res.rgba[..., :3].astype(np.float32) / 255.0
        n_detail = max(4, n_primitives - len(sorted_regs))
        nodes.extend(_fit_gaussians_greedy(small, base_arr, n_detail, start_z=0.35, aspect=aspect))
    else:
        # Pure anisotropic 2D Gaussian splatting decomposition
        nodes.extend(_fit_gaussians_greedy(small, bg_layer, max(4, n_primitives), start_z=0.08, aspect=aspect))

    scene = SceneGraph(
        meta=SceneMeta(
            title=f"img2graph ({mode_low})",
            width=out_w,
            height=out_h,
            style="img2graph",
            seed=42,
            ambient=0.5,
            background=bot_hex,
        ),
        palette=palette,
        materials=materials,
        nodes=nodes,
    )
    decompose_ms = round((time.perf_counter() - start) * 1000.0, 2)

    ssim = psnr = delta_e = None
    preview = None
    if verify:
        from ..engine.router import GraphAxisEngine

        engine = GraphAxisEngine(device=device)
        res = engine.render(scene, width=out_w, height=out_h)
        ref = arr[..., :3]
        if (ref.shape[0], ref.shape[1]) != (out_h, out_w):
            ref = np.asarray(
                Image.fromarray(ref, mode="RGB").resize((out_w, out_h), Image.Resampling.BILINEAR),
                dtype=np.uint8,
            )
        ssim = compute_ssim(ref, res.rgba)
        psnr = compute_psnr(ref, res.rgba)
        delta_e = compute_mean_delta_e(ref, res.rgba)
        preview = res.rgba

    return DecomposeResult(
        scene=scene,
        mode=mode_low,
        decompose_ms=decompose_ms,
        ssim=ssim,
        psnr=psnr,
        delta_e=delta_e,
        preview_rgba=preview,
    )
