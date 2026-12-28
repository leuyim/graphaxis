"""Unified configurable speed/quality profiles for GraphAxis v1.3.0."""

from __future__ import annotations

import os
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

QualityPreset = Literal["ultra_fast", "balanced", "studio_max", "custom"]
RenderQuality = Literal["ultra_fast", "balanced", "studio_max"]

VALID_RENDER_QUALITIES: tuple[str, ...] = ("ultra_fast", "balanced", "studio_max")
VALID_QUALITY_PRESETS: tuple[str, ...] = ("ultra_fast", "balanced", "studio_max", "custom")

_PRESET_DEFAULTS: dict[str, dict[str, Any]] = {
    "ultra_fast": {
        "raymarch_steps": 72,
        "ao_samples": 3,
        "reflection_steps": 16,
        "gi_rays": 4,
        "radiance_max_grid": 96,
        "mesh_shadow_samples": 1,
        "mesh_reflections": True,
        "splat_gaussians": 512,
        "splat_steps": 55,
        "splat_max_dim": 192,
        "refiner_steps": 2,
        "refiner_strength": 0.36,
    },
    "balanced": {
        "raymarch_steps": 108,
        "ao_samples": 4,
        "reflection_steps": 24,
        "gi_rays": 6,
        "radiance_max_grid": 144,
        "mesh_shadow_samples": 2,
        "mesh_reflections": True,
        "splat_gaussians": 1024,
        "splat_steps": 80,
        "splat_max_dim": 256,
        "refiner_steps": 4,
        "refiner_strength": 0.42,
    },
    "studio_max": {
        "raymarch_steps": 160,
        "ao_samples": 5,
        "reflection_steps": 36,
        "gi_rays": 6,
        "radiance_max_grid": 192,
        "mesh_shadow_samples": 4,
        "mesh_reflections": True,
        "splat_gaussians": 2048,
        "splat_steps": 130,
        "splat_max_dim": 320,
        "refiner_steps": 6,
        "refiner_strength": 0.45,
    },
}


def normalize_quality(value: Optional[str], *, fallback: str = "balanced") -> str:
    """Normalize a requested render quality to one of ultra_fast|balanced|studio_max."""
    raw = (value or "").strip().lower()
    if raw in VALID_RENDER_QUALITIES:
        return raw
    if raw in ("fast", "draft", "preview", "turbo", "ultra"):
        return "ultra_fast"
    if raw in ("max", "ultra_quality", "cinema", "studio", "high"):
        return "studio_max"
    if raw in ("default", "normal", "auto", "medium"):
        return "balanced"
    return fallback if fallback in VALID_RENDER_QUALITIES else "balanced"


def _env_int(name: str, default: Optional[int], lo: int, hi: int) -> Optional[int]:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, int(raw)))
    except ValueError:
        return default


def _env_float(name: str, default: float, lo: float, hi: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return max(lo, min(hi, float(raw)))
    except ValueError:
        return default


class GraphAxisConfig(BaseModel):
    """Unified configurable speed, quality, caching, and optional refiner settings."""

    quality: QualityPreset = "balanced"
    device: Literal["auto", "gpu", "cpu", "npu", "numpy"] = "auto"
    threads: Optional[int] = Field(default=None, ge=1, le=128)
    cache_max_entries: int = Field(default=32, ge=0, le=256)

    # 3D SDF Raymarching
    raymarch_steps: int = Field(default=108, ge=24, le=256)
    ao_samples: int = Field(default=4, ge=1, le=8)
    reflection_steps: int = Field(default=24, ge=0, le=64)
    gi_rays: int = Field(default=6, ge=0, le=6)

    # 2D Radiance Cascades GI
    radiance_max_grid: int = Field(default=144, ge=48, le=256)

    # Pure-Rust Mesh3D BVH
    mesh_shadow_samples: int = Field(default=2, ge=0, le=4)
    mesh_reflections: bool = True

    # Pure-Rust 2D Gaussian Splatting fit defaults
    splat_gaussians: int = Field(default=1024, ge=16, le=8192)
    splat_steps: int = Field(default=80, ge=10, le=300)
    splat_max_dim: int = Field(default=256, ge=32, le=512)

    # Optional Hybrid Micro-Refiner
    refiner_provider: Literal["none", "comfyui", "a1111", "openai-compatible"] = "none"
    refiner_url: str = Field(default="", max_length=512)
    refiner_model: str = Field(default="", max_length=128)
    refiner_steps: int = Field(default=4, ge=1, le=20)
    refiner_strength: float = Field(default=0.42, ge=0.05, le=0.95)

    def effective_render_quality(self) -> str:
        """Map config to the native Rust kernel quality tier."""
        if self.quality in VALID_RENDER_QUALITIES:
            return self.quality
        if self.raymarch_steps <= 84 or self.radiance_max_grid <= 108:
            return "ultra_fast"
        if self.raymarch_steps >= 140 or self.radiance_max_grid >= 176:
            return "studio_max"
        return "balanced"

    @classmethod
    def from_preset(cls, preset: str = "balanced", **overrides: Any) -> "GraphAxisConfig":
        raw_p = (preset or "balanced").strip().lower()
        if raw_p == "custom":
            base = dict(_PRESET_DEFAULTS["balanced"])
            resolved_q: QualityPreset = "custom"
        else:
            norm = normalize_quality(raw_p, fallback="balanced")
            base = dict(_PRESET_DEFAULTS[norm])
            resolved_q = norm  # type: ignore[assignment]
        base["quality"] = resolved_q
        base.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**base)

    @classmethod
    def from_env(cls, **overrides: Any) -> "GraphAxisConfig":
        preset = os.environ.get("GRAPHAXIS_QUALITY", "balanced").strip().lower() or "balanced"
        cfg_data = cls.from_preset(preset).model_dump()

        dev_raw = os.environ.get("GRAPHAXIS_DEVICE", "").strip().lower()
        if dev_raw in ("auto", "gpu", "cpu", "npu", "numpy"):
            cfg_data["device"] = dev_raw

        cfg_data["threads"] = _env_int("GRAPHAXIS_THREADS", cfg_data["threads"], 1, 128)
        cache_env = _env_int("GRAPHAXIS_CACHE_ENTRIES", cfg_data["cache_max_entries"], 0, 256)
        cfg_data["cache_max_entries"] = 32 if cache_env is None else cache_env

        prov_raw = os.environ.get("GRAPHAXIS_REFINER_PROVIDER", "").strip().lower()
        if prov_raw in ("none", "comfyui", "a1111", "openai-compatible"):
            cfg_data["refiner_provider"] = prov_raw
        ref_url = os.environ.get("GRAPHAXIS_REFINER_URL", "").strip()
        if ref_url:
            cfg_data["refiner_url"] = ref_url[:512]
        ref_model = os.environ.get("GRAPHAXIS_REFINER_MODEL", "").strip()
        if ref_model:
            cfg_data["refiner_model"] = ref_model[:128]
        r_steps = _env_int("GRAPHAXIS_REFINER_STEPS", cfg_data["refiner_steps"], 1, 20)
        cfg_data["refiner_steps"] = 4 if r_steps is None else r_steps
        cfg_data["refiner_strength"] = _env_float("GRAPHAXIS_REFINER_STRENGTH", cfg_data["refiner_strength"], 0.05, 0.95)

        cfg_data.update({k: v for k, v in overrides.items() if v is not None})
        return cls(**cfg_data)

    def public_dict(self) -> dict[str, Any]:
        """Return safe config summary excluding any secrets."""
        return self.model_dump()


def list_presets() -> dict[str, dict[str, Any]]:
    """Return a copy of all built-in quality preset parameters."""
    return {k: dict(v) for k, v in _PRESET_DEFAULTS.items()}
