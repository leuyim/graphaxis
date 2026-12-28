"""Qdrant 2DGS Scene Composer: instant zero-VRAM photographic composition from reusable `.gs2d` atoms."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Optional

import numpy as np
from PIL import Image, ImageFilter
from pydantic import BaseModel, Field

from ..engine.numpy_backend import parse_color_rgba
from ..engine.router import GraphAxisEngine
from .engine import GaussianAtom, render_2dgs

if TYPE_CHECKING:
    from ..memory.atom_store import VisualAtomStore


class AtomPlacement(BaseModel):
    """Placement, OKLCH recolor, drop shadow, and lighting harmony for one 2DGS atom."""

    atom_id: Optional[str] = None
    atom: Optional[GaussianAtom] = None
    dx: float = 0.0
    dy: float = 0.0
    scale: float = Field(default=1.0, gt=0.05, le=4.0)
    rot_deg: float = 0.0
    recolor_hex: Optional[str] = None
    source_hex: Optional[str] = None
    recolor_strength: float = Field(default=0.85, ge=0.0, le=1.0)
    tolerance: float = Field(default=0.28, ge=0.02, le=1.0)
    drop_shadow: bool = True
    shadow_opacity: float = Field(default=0.38, ge=0.0, le=1.0)
    shadow_offset_px: tuple[int, int] = (8, 12)
    shadow_blur_px: float = Field(default=10.0, ge=0.0, le=64.0)
    light_tint: Optional[str] = None
    light_strength: float = Field(default=0.0, ge=0.0, le=0.85)


@dataclass
class Compose2DGSResult:
    rgba: np.ndarray
    width: int
    height: int
    atoms_composed: int
    compose_ms: float
    warnings: list[str] = field(default_factory=list)


def _alpha_over(base_u8: np.ndarray, fg_u8: np.ndarray) -> np.ndarray:
    b = base_u8.astype(np.float32) / 255.0
    f = fg_u8.astype(np.float32) / 255.0
    fa = f[:, :, 3:4]
    ba = b[:, :, 3:4]
    out_a = fa + ba * (1.0 - fa)
    safe_a = np.where(out_a > 1e-6, out_a, 1.0)
    out_rgb = (f[:, :, :3] * fa + b[:, :, :3] * ba * (1.0 - fa)) / safe_a
    out = np.concatenate([out_rgb, out_a], axis=2)
    return np.clip(np.round(out * 255.0), 0, 255).astype(np.uint8)


def compose_2dgs_scene(
    placements: list[AtomPlacement],
    *,
    backdrop_gax: Optional[str] = None,
    backdrop_rgba: Optional[np.ndarray] = None,
    store: Optional["VisualAtomStore"] = None,
    width: int = 512,
    height: int = 512,
    vignette: float = 0.14,
    device: str = "cpu",
) -> Compose2DGSResult:
    """Compose verified 2DGS atoms from `VisualAtomStore` with shadows, OKLCH recolor, and lighting."""
    t0 = time.perf_counter()
    w = max(16, min(2048, int(width)))
    h = max(16, min(2048, int(height)))
    warnings: list[str] = []

    if backdrop_rgba is not None:
        arr = np.asarray(backdrop_rgba)
        if arr.ndim == 3 and arr.shape[2] == 3:
            alpha = np.full((arr.shape[0], arr.shape[1], 1), 255, dtype=np.uint8)
            arr = np.concatenate([arr, alpha], axis=2)
        canvas = np.asarray(
            Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGBA").resize((w, h), Image.Resampling.LANCZOS),
            dtype=np.uint8,
        ).copy()
    elif backdrop_gax:
        eng = GraphAxisEngine(device=device)
        canvas = eng.render(backdrop_gax, width=w, height=h).rgba.copy()
    else:
        yy = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
        bg = np.zeros((h, w, 4), dtype=np.uint8)
        bg[..., 0] = np.clip(np.round((15.0 + 18.0 * yy) ), 0, 255).astype(np.uint8)
        bg[..., 1] = np.clip(np.round((23.0 + 24.0 * yy)), 0, 255).astype(np.uint8)
        bg[..., 2] = np.clip(np.round((42.0 + 36.0 * yy)), 0, 255).astype(np.uint8)
        bg[..., 3] = 255
        canvas = bg

    composed = 0
    for pl in placements[:32]:
        ga: Optional[GaussianAtom] = pl.atom
        if ga is None and pl.atom_id and store is not None:
            va = store.get(pl.atom_id)
            if va is None or not va.gs2d:
                warnings.append(f"2DGS atom '{pl.atom_id}' not found in VisualAtomStore.")
                continue
            ga = GaussianAtom.model_validate(va.gs2d)
        if ga is None or not ga.gaussians:
            warnings.append(f"Skipped empty placement (atom_id={pl.atom_id}).")
            continue

        cur_atom = ga
        if pl.recolor_hex:
            cur_atom = cur_atom.recolor_oklch(
                pl.recolor_hex,
                strength=pl.recolor_strength,
                source_hex=pl.source_hex,
                tolerance=pl.tolerance,
            )
        cur_atom = cur_atom.transform(dx=pl.dx, dy=pl.dy, scale=pl.scale, rot_deg=pl.rot_deg)
        sprite = render_2dgs(cur_atom, width=w, height=h, transparent_bg=True)

        if pl.light_tint and pl.light_strength > 0.001:
            t_col = parse_color_rgba(pl.light_tint, [], (1.0, 1.0, 1.0, 1.0))[:3]
            ls = float(pl.light_strength)
            sp_f = sprite[..., :3].astype(np.float32) / 255.0
            sp_f = np.clip(sp_f * (1.0 - ls) + (sp_f * t_col[None, None, :] * 1.15) * ls, 0.0, 1.0)
            sprite[..., :3] = np.round(sp_f * 255.0).astype(np.uint8)

        if pl.drop_shadow and pl.shadow_opacity > 0.005:
            ox, oy = int(pl.shadow_offset_px[0]), int(pl.shadow_offset_px[1])
            sh_pil = Image.fromarray(sprite[..., 3], mode="L")
            if pl.shadow_blur_px > 0.2:
                sh_pil = sh_pil.filter(ImageFilter.GaussianBlur(radius=float(pl.shadow_blur_px)))
            sh_alpha = np.asarray(sh_pil, dtype=np.float32) * float(pl.shadow_opacity)
            shifted = np.zeros((h, w), dtype=np.uint8)
            sy0, sy1 = max(0, oy), min(h, h + oy)
            sx0, sx1 = max(0, ox), min(w, w + ox)
            if sy1 > sy0 and sx1 > sx0:
                shifted[sy0:sy1, sx0:sx1] = np.clip(
                    np.round(sh_alpha[sy0 - oy : sy1 - oy, sx0 - ox : sx1 - ox]), 0, 255
                ).astype(np.uint8)
            sh_layer = np.zeros((h, w, 4), dtype=np.uint8)
            sh_layer[..., 3] = shifted
            canvas = _alpha_over(canvas, sh_layer)

        canvas = _alpha_over(canvas, sprite)
        composed += 1

    vig_amt = max(0.0, min(1.0, float(vignette)))
    if vig_amt > 0.001:
        yy_n = (np.arange(h, dtype=np.float32) + 0.5) / h * 2.0 - 1.0
        xx_n = (np.arange(w, dtype=np.float32) + 0.5) / w * 2.0 - 1.0
        d = np.sqrt(xx_n[None, :] ** 2 + yy_n[:, None] ** 2)
        vig = 1.0 - np.clip(d * 0.62, 0.0, 1.0) ** 1.8 * vig_amt
        canvas[..., :3] = np.clip(np.round(canvas[..., :3].astype(np.float32) * vig[..., None]), 0, 255).astype(np.uint8)

    compose_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return Compose2DGSResult(
        rgba=canvas,
        width=w,
        height=h,
        atoms_composed=composed,
        compose_ms=compose_ms,
        warnings=warnings,
    )
