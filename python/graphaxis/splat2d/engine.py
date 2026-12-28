"""High-level Python bindings for GraphAxis pure-Rust 2D Gaussian Splatting."""

from __future__ import annotations

import json
import math
from typing import Any, Optional

import numpy as np
from PIL import Image
from pydantic import BaseModel, Field

from ..engine.numpy_backend import parse_color_rgba
from ..img2graph.metrics import (
    compute_psnr,
    compute_ssim,
    oklch_to_rgb_array,
    rgb_to_oklch_array,
)


def _get_native() -> Any:
    try:
        from .. import _native
    except ImportError as exc:
        raise RuntimeError(
            "GraphAxis native Rust extension (`graphaxis._native`) is required for 2DGS."
        ) from exc
    return _native


def _ensure_rgba_u8(arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"Expected HxWx3 or HxWx4 image array, got shape {a.shape}.")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.shape[2] == 3:
        alpha = np.full((a.shape[0], a.shape[1], 1), 255, dtype=np.uint8)
        a = np.concatenate([a, alpha], axis=2)
    return np.ascontiguousarray(a)


_REQUIRED_GAUSS_KEYS = ("x", "y", "sx", "sy", "theta", "r", "g", "b", "alpha")


class GaussianAtom(BaseModel):
    """Resolution-independent 2D Gaussian Splatting representation of an image or sprite."""

    id: str = "gs2d_atom"
    width: int
    height: int
    background: list[float] = Field(default_factory=lambda: [0.0, 0.0, 0.0])
    gaussians: list[dict[str, float]] = Field(default_factory=list)
    psnr: float = 0.0
    ssim: float = 0.0
    fit_ms: float = 0.0
    tags: list[str] = Field(default_factory=list)

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.model_dump(), indent=indent)

    @classmethod
    def from_json(cls, raw: str) -> "GaussianAtom":
        if not isinstance(raw, str) or len(raw.encode("utf-8", errors="ignore")) > 8 * 1024 * 1024:
            raise ValueError("GaussianAtom JSON payload exceeds 8 MiB limit or is not a string.")
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise ValueError("GaussianAtom JSON must decode to an object.")
        for fkey in ("psnr", "ssim", "fit_ms"):
            if fkey in data and (not isinstance(data[fkey], (int, float)) or not math.isfinite(float(data[fkey]))):
                raise ValueError(f"Non-finite or invalid field '{fkey}' in GaussianAtom.")
        bg = data.get("background", [])
        if isinstance(bg, list):
            for c in bg:
                if not isinstance(c, (int, float)) or not math.isfinite(float(c)):
                    raise ValueError("Non-finite value in GaussianAtom.background.")
        gs = data.get("gaussians", [])
        if not isinstance(gs, list) or len(gs) > 16_384:
            raise ValueError("GaussianAtom.gaussians must be a list of at most 16384 items.")
        for idx, g in enumerate(gs):
            if not isinstance(g, dict):
                raise ValueError(f"Gaussian[{idx}] must be an object.")
            for k in _REQUIRED_GAUSS_KEYS:
                if k not in g or not isinstance(g[k], (int, float)) or not math.isfinite(float(g[k])):
                    raise ValueError(f"Gaussian[{idx}].{k} missing or non-finite.")
        return cls.model_validate(data)

    def recolor_oklch(
        self,
        target_hex: str,
        *,
        strength: float = 1.0,
        source_hex: Optional[str] = None,
        tolerance: float = 0.35,
    ) -> "GaussianAtom":
        """Shift Gaussian colors in perceptual OKLCH space without losing shading or sharpness."""
        if not self.gaussians:
            return self.model_copy(deep=True)

        str_c = float(np.clip(strength, 0.0, 1.0))
        tgt_rgba = parse_color_rgba(target_hex, {}, (0.0, 0.0, 0.0, 1.0))
        tgt_rgb = np.array([[[tgt_rgba[0], tgt_rgba[1], tgt_rgba[2]]]], dtype=np.float32)
        tgt_lch = rgb_to_oklch_array(tgt_rgb)[0, 0]
        tgt_c = float(tgt_lch[1])
        tgt_h = float(tgt_lch[2])

        rgb_mat = np.array(
            [[[g["r"], g["g"], g["b"]] for g in self.gaussians]],
            dtype=np.float32,
        )
        lch_mat = rgb_to_oklch_array(rgb_mat)  # (1, N, 3)

        if source_hex is not None:
            src_rgba = parse_color_rgba(source_hex, {}, (0.0, 0.0, 0.0, 1.0))
            src_rgb = np.array([[[src_rgba[0], src_rgba[1], src_rgba[2]]]], dtype=np.float32)
            src_lch = rgb_to_oklch_array(src_rgb)[0, 0]
            # Convert both to OKLab (L, a, b) for Euclidean perceptual distance (H is in degrees!)
            src_hr = math.radians(float(src_lch[2]))
            sa = float(src_lch[1]) * math.cos(src_hr)
            sb = float(src_lch[1]) * math.sin(src_hr)
            g_hr = np.radians(lch_mat[0, :, 2])
            ga = lch_mat[0, :, 1] * np.cos(g_hr)
            gb = lch_mat[0, :, 1] * np.sin(g_hr)
            dist = np.sqrt(
                (lch_mat[0, :, 0] - float(src_lch[0])) ** 2
                + (ga - sa) ** 2
                + (gb - sb) ** 2
            )
            tol = max(0.01, float(tolerance))
            weights = np.clip((tol - dist) / (0.35 * tol), 0.0, 1.0) * str_c
        else:
            weights = np.full((len(self.gaussians),), str_c, dtype=np.float32)

        # Shortest-arc hue blend in degrees [0, 360) + chroma blend while keeping relative lightness
        dh = ((tgt_h - lch_mat[0, :, 2] + 180.0) % 360.0) - 180.0
        lch_mat[0, :, 2] = (lch_mat[0, :, 2] + weights * dh) % 360.0
        lch_mat[0, :, 1] = lch_mat[0, :, 1] * (1.0 - weights) + tgt_c * weights

        # Also update background color with the same rule so outer rims stay seamless
        new_bg = list(self.background[:3])
        if len(new_bg) == 3:
            bg_rgb = np.array([[[new_bg[0], new_bg[1], new_bg[2]]]], dtype=np.float32)
            bg_lch = rgb_to_oklch_array(bg_rgb)
            if source_hex is not None:
                b_hr = math.radians(float(bg_lch[0, 0, 2]))
                ba = float(bg_lch[0, 0, 1]) * math.cos(b_hr)
                bb = float(bg_lch[0, 0, 1]) * math.sin(b_hr)
                b_dist = math.sqrt((float(bg_lch[0, 0, 0]) - float(src_lch[0])) ** 2 + (ba - sa) ** 2 + (bb - sb) ** 2)
                bw = float(np.clip((tol - b_dist) / (0.35 * tol), 0.0, 1.0)) * str_c
            else:
                bw = str_c
            if bw > 0.0:
                bdh = ((tgt_h - float(bg_lch[0, 0, 2]) + 180.0) % 360.0) - 180.0
                bg_lch[0, 0, 2] = (float(bg_lch[0, 0, 2]) + bw * bdh) % 360.0
                bg_lch[0, 0, 1] = float(bg_lch[0, 0, 1]) * (1.0 - bw) + tgt_c * bw
                nb = np.clip(oklch_to_rgb_array(bg_lch)[0, 0], 0.0, 1.0)
                new_bg = [round(float(nb[0]), 5), round(float(nb[1]), 5), round(float(nb[2]), 5)]

        new_rgb = np.clip(oklch_to_rgb_array(lch_mat)[0], 0.0, 1.0)
        new_gaussians: list[dict[str, float]] = []
        for idx, g in enumerate(self.gaussians):
            ng = dict(g)
            ng["r"] = round(float(new_rgb[idx, 0]), 5)
            ng["g"] = round(float(new_rgb[idx, 1]), 5)
            ng["b"] = round(float(new_rgb[idx, 2]), 5)
            new_gaussians.append(ng)

        return self.model_copy(update={"gaussians": new_gaussians, "background": new_bg})

    def transform(
        self,
        *,
        dx: float = 0.0,
        dy: float = 0.0,
        scale: float = 1.0,
        rot_deg: float = 0.0,
    ) -> "GaussianAtom":
        """Apply affine translation, uniform scale, and rotation around canvas center (0.5, 0.5)."""
        sc = max(0.05, float(scale))
        rad = math.radians(float(rot_deg))
        c = math.cos(rad)
        s = math.sin(rad)
        new_gaussians: list[dict[str, float]] = []
        for g in self.gaussians:
            px = float(g["x"]) - 0.5
            py = float(g["y"]) - 0.5
            rx = (c * px - s * py) * sc + 0.5 + float(dx)
            ry = (s * px + c * py) * sc + 0.5 + float(dy)
            ng = dict(g)
            ng["x"] = round(rx, 5)
            ng["y"] = round(ry, 5)
            ng["sx"] = round(float(g["sx"]) * sc, 5)
            ng["sy"] = round(float(g["sy"]) * sc, 5)
            ng["theta"] = round(float(g["theta"]) + rad, 5)
            new_gaussians.append(ng)
        return self.model_copy(update={"gaussians": new_gaussians})


def fit_image_to_2dgs(
    rgba: np.ndarray,
    *,
    n_gaussians: int = 1024,
    steps: int = 80,
    max_dim: int = 256,
    seed: int = 42,
    atom_id: str = "gs2d_atom",
    tags: Optional[list[str]] = None,
) -> tuple[GaussianAtom, np.ndarray]:
    """Fit an image into a resolution-independent 2D Gaussian Splatting atom on CPU."""
    src = _ensure_rgba_u8(rgba)
    orig_h, orig_w = src.shape[:2]
    n_g = int(n_gaussians)
    n_st = int(steps)
    md = int(max_dim)
    if not (16 <= n_g <= 8192):
        raise ValueError(f"n_gaussians must be within [16, 8192], got {n_g}.")
    if not (1 <= n_st <= 300):
        raise ValueError(f"steps must be within [1, 300], got {n_st}.")
    if not (32 <= md <= 512):
        raise ValueError(f"max_dim must be within [32, 512], got {md}.")

    if max(orig_w, orig_h) > md:
        ratio = md / float(max(orig_w, orig_h))
        fit_w = max(16, int(round(orig_w * ratio)))
        fit_h = max(16, int(round(orig_h * ratio)))
        fit_arr = np.asarray(
            Image.fromarray(src, mode="RGBA").resize((fit_w, fit_h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        )
    else:
        fit_w, fit_h = orig_w, orig_h
        fit_arr = src

    fit_arr = np.ascontiguousarray(fit_arr)
    native = _get_native()
    out = native.fit_2dgs_native(
        fit_arr.tobytes(),
        int(fit_w),
        int(fit_h),
        int(n_gaussians),
        int(steps),
        int(seed),
    )

    gaussians_raw = json.loads(out["gaussians_json"])
    preview = np.frombuffer(out["rgba"], dtype=np.uint8).reshape((fit_h, fit_w, 4)).copy()
    bg = [round(float(c), 5) for c in out["background"]]
    ssim = round(float(compute_ssim(fit_arr, preview)), 4)
    psnr = round(float(compute_psnr(fit_arr, preview)), 2)
    fit_ms = round(float(out["fit_ms"]), 2)

    atom = GaussianAtom(
        id=atom_id,
        width=int(orig_w),
        height=int(orig_h),
        background=bg,
        gaussians=gaussians_raw,
        psnr=psnr,
        ssim=ssim,
        fit_ms=fit_ms,
        tags=list(tags or []),
    )
    return atom, preview


def render_2dgs(
    atom: GaussianAtom,
    *,
    width: Optional[int] = None,
    height: Optional[int] = None,
    background: Optional[tuple[float, float, float]] = None,
    transparent_bg: bool = False,
) -> np.ndarray:
    """Render a `GaussianAtom` at any target resolution via the Rust tile rasterizer."""
    w = int(width if width is not None else atom.width)
    h = int(height if height is not None else atom.height)
    if not (1 <= w <= 2048 and 1 <= h <= 2048):
        raise ValueError(f"2DGS render dimensions {w}x{h} must be within [1, 2048].")
    raw_bg = list(background) if background is not None else list(atom.background[:3])
    while len(raw_bg) < 3:
        raw_bg.append(0.0)
    bg = tuple(float(c) if math.isfinite(float(c)) else 0.0 for c in raw_bg[:3])
    native = _get_native()
    out = native.render_2dgs_native(
        json.dumps(atom.gaussians),
        w,
        h,
        bg,
        bool(transparent_bg),
    )
    return np.frombuffer(out["rgba"], dtype=np.uint8).reshape((h, w, 4)).copy()


def composite_2dgs_atom(
    base_rgba: np.ndarray,
    atom: GaussianAtom,
    *,
    dx: float = 0.0,
    dy: float = 0.0,
    scale: float = 1.0,
    rot_deg: float = 0.0,
) -> np.ndarray:
    """Transform and alpha-composite a `GaussianAtom` onto any RGBA canvas."""
    base = _ensure_rgba_u8(base_rgba)
    if not atom.gaussians:
        return base.copy()
    h, w = base.shape[:2]
    moved = atom.transform(dx=dx, dy=dy, scale=scale, rot_deg=rot_deg)
    fg = render_2dgs(moved, width=w, height=h, transparent_bg=True)

    b_f = base.astype(np.float32) / 255.0
    f_f = fg.astype(np.float32) / 255.0
    fa = f_f[:, :, 3:4]
    ba = b_f[:, :, 3:4]
    out_a = fa + ba * (1.0 - fa)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (f_f[:, :, :3] * fa + b_f[:, :, :3] * ba * (1.0 - fa)) / safe_a
    out = np.concatenate([out_rgb, out_a], axis=2)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)
