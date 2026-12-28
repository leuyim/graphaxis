"""GraphAxis: Cartesian, graph-indexed, zero-diffusion graphics engine for LLMs."""

from __future__ import annotations

__version__ = "0.1.0"

from .engine.router import GraphAxisEngine, RenderResult
from .ir.healer import heal_scene
from .ir.parser import load_scene, parse_gax
from .ir.patch import apply_patch
from .ir.schema import SceneGraph

__all__ = [
    "__version__",
    "GraphAxisEngine",
    "RenderResult",
    "SceneGraph",
    "parse_gax",
    "load_scene",
    "heal_scene",
    "apply_patch",
]
