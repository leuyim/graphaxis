"""Fast deterministic mathematical inpainting (multi-scale harmonic diffusion + boundary texture fill)."""

from __future__ import annotations

import numpy as np
from PIL import Image


def _smooth_step(arr: np.ndarray) -> np.ndarray:
    """One 4-neighbor + diagonal weighted Jacobi relaxation step."""
    p = np.pad(arr, ((1, 1), (1, 1), (0, 0)), mode="edge")
    ortho = p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:]
    diag = p[:-2, :-2] + p[:-2, 2:] + p[2:, :-2] + p[2:, 2:]
    return (ortho * 0.2 + diag * 0.05).astype(np.float32)


def _diffuse_level(img01: np.ndarray, hole: np.ndarray, iterations: int) -> np.ndarray:
    out = img01.copy()
    if not np.any(hole):
        return out
    known = ~hole
    if not np.any(known):
        return out
    # Initialize hole with mean of immediate known boundary ring around the hole
    p_h = np.pad(hole.astype(np.uint8), ((2, 2), (2, 2)), mode="constant", constant_values=0)
    dilated = np.zeros_like(hole, dtype=bool)
    for dy in range(5):
        for dx in range(5):
            dilated |= p_h[dy : dy + hole.shape[0], dx : dx + hole.shape[1]] > 0
    ring = dilated & known
    ring_mean = out[ring].mean(axis=0) if np.any(ring) else out[known].mean(axis=0)
    out[hole] = ring_mean
    for _ in range(max(1, iterations)):
        blurred = _smooth_step(out)
        out[hole] = blurred[hole]
    return out


def inpaint_harmonic_patch(
    rgba: np.ndarray,
    mask: np.ndarray,
    *,
    iterations: int = 48,
    texture_blend: float = 0.22,
    seed: int = 42,
) -> np.ndarray:
    """Fill masked hole deterministically while leaving unmasked pixels bit-identical."""
    src = np.asarray(rgba).copy()
    if src.ndim == 2:
        src = np.stack([src, src, src], axis=-1)
    hole = np.asarray(mask, dtype=bool)
    if not np.any(hole):
        return src

    has_alpha = src.ndim == 3 and src.shape[2] == 4
    rgb01 = src[..., :3].astype(np.float32) / 255.0
    h, w, _ = rgb01.shape

    # Build 3-level coarse-to-fine pyramid so even medium holes converge quickly
    levels_img: list[np.ndarray] = [rgb01]
    levels_hole: list[np.ndarray] = [hole]
    for _ in range(2):
        ph, pw = levels_hole[-1].shape
        if min(ph, pw) < 24:
            break
        nh, nw = max(12, ph // 2), max(12, pw // 2)
        # Mask-aware downsampling prevents defect pixels inside the hole from bleeding into the coarse pyramid
        known_f = (~levels_hole[-1]).astype(np.float32)
        ds_known_w = np.asarray(
            Image.fromarray((known_f * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        masked_rgb = (np.clip(levels_img[-1] * known_f[..., None], 0, 1) * 255).astype(np.uint8)
        ds_num = np.asarray(
            Image.fromarray(masked_rgb).resize((nw, nh), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        ds_img = np.where(ds_known_w[..., None] > 1e-3, ds_num / np.maximum(ds_known_w[..., None], 1e-3), 0.0).astype(np.float32)
        ds_hole = ds_known_w < 0.5
        levels_img.append(np.clip(ds_img, 0.0, 1.0))
        levels_hole.append(ds_hole)

    # Solve from coarsest to finest
    filled = _diffuse_level(levels_img[-1], levels_hole[-1], iterations)
    for lvl in range(len(levels_img) - 2, -1, -1):
        cur_img = levels_img[lvl].copy()
        cur_hole = levels_hole[lvl]
        ch, cw = cur_hole.shape
        up = np.asarray(
            Image.fromarray((np.clip(filled, 0, 1) * 255).astype(np.uint8)).resize((cw, ch), Image.Resampling.BILINEAR),
            dtype=np.float32,
        ) / 255.0
        cur_img[cur_hole] = up[cur_hole]
        # Refine with Jacobi iterations using propagated coarse guess
        for _ in range(max(12, iterations // (lvl + 2))):
            blurred = _smooth_step(cur_img)
            cur_img[cur_hole] = blurred[cur_hole]
        filled = cur_img

    # Add matched subtle grain/texture sampled from known boundary ring so fill isn't overly waxy
    if texture_blend > 0.0:
        known = ~hole
        if np.any(known):
            local_mean = _smooth_step(rgb01)
            resid_std = float(np.std((rgb01 - local_mean)[known]))
            if resid_std > 0.002:
                rng = np.random.default_rng(seed)
                noise = rng.normal(0.0, resid_std * texture_blend, size=(h, w, 3)).astype(np.float32)
                filled[hole] = np.clip(filled[hole] + noise[hole], 0.0, 1.0)

    out = src.copy()
    out_rgb = (np.clip(filled, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
    # Guarantee strict bit-identity for every untouched pixel
    out[..., :3] = np.where(hole[..., None], out_rgb, src[..., :3])
    if has_alpha:
        out[..., 3] = src[..., 3]
    return out
