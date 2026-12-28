"""Extension contracts for optional post-v1 plugins consuming GraphAxis Cartesian channels."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

import numpy as np


class Parametric3DPlugin(ABC):
    """Contract for optional parametric 3D / PBR / SSS render plugins."""

    @abstractmethod
    def render_3d(
        self,
        params: dict[str, Any],
        *,
        width: int,
        height: int,
    ) -> dict[str, np.ndarray]:
        """Return aligned `rgba`, `depth`, `normals`, and `masks` arrays."""


class PhotoRefinerPlugin(ABC):
    """Contract for optional lightweight neural micro-texture refiners (zero DINO/SAM)."""

    @abstractmethod
    def refine(
        self,
        prompt: str,
        *,
        rgba: np.ndarray,
        depth: np.ndarray,
        normals: np.ndarray,
        masks: np.ndarray,
        edit_mask: Optional[np.ndarray] = None,
        strength: float = 0.45,
    ) -> np.ndarray:
        """Refine micro-texture using GraphAxis mathematical guide channels."""
