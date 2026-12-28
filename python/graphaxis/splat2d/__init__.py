"""Pure-Rust tile-based 2D Gaussian Splatting SDK & Qdrant Scene Composer for GraphAxis."""

from .composer import AtomPlacement, Compose2DGSResult, compose_2dgs_scene
from .engine import (
    GaussianAtom,
    composite_2dgs_atom,
    fit_image_to_2dgs,
    render_2dgs,
)

__all__ = [
    "GaussianAtom",
    "fit_image_to_2dgs",
    "render_2dgs",
    "composite_2dgs_atom",
    "AtomPlacement",
    "Compose2DGSResult",
    "compose_2dgs_scene",
]
