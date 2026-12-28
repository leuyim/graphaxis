"""GraphAxis v1.4.0 modular Reality Modules & D -> C -> B -> A photo-realism cascade."""

from .arcos_queretaro import (
    ARCOS_QUERETARO_GAX,
    build_arcos_queretaro_module,
    generate_arcos_queretaro_glb,
)
from .cascade import (
    CascadePath,
    CascadeStepTrace,
    ParametricMesh3DPlugin,
    PhotoCascadeResult,
    PhotoRealismCascade,
)
from .eiffel_tower import (
    EIFFEL_TOWER_GAX,
    build_eiffel_tower_module,
    generate_eiffel_tower_glb,
)
from .module import RealityModule, RealityModuleRegistry

__all__ = [
    "CascadePath",
    "CascadeStepTrace",
    "ParametricMesh3DPlugin",
    "PhotoCascadeResult",
    "PhotoRealismCascade",
    "RealityModule",
    "RealityModuleRegistry",
    "ARCOS_QUERETARO_GAX",
    "generate_arcos_queretaro_glb",
    "build_arcos_queretaro_module",
    "EIFFEL_TOWER_GAX",
    "generate_eiffel_tower_glb",
    "build_eiffel_tower_module",
]
