"""GraphAxis: Cartesian, graph-indexed, zero-diffusion graphics engine for LLMs."""

from __future__ import annotations

__version__ = "1.3.0"

from .config import GraphAxisConfig, QualityPreset, list_presets, normalize_quality
from .ir.healer import heal_scene
from .ir.parser import load_scene, parse_gax
from .ir.patch import apply_patch
from .ir.schema import KNOWN_PRIMITIVES, SceneGraph, gax_syntax_reference
from .engine.router import GraphAxisEngine, RenderResult
from .engine.svg_import import SvgImportResult, import_svg_file, svg_to_graph, svg_to_macro_gax
from .img2graph import (
    DecomposeResult,
    RegionInfo,
    SegmentationResult,
    compute_mean_delta_e,
    compute_psnr,
    compute_ssim,
    image_to_graph,
    segment_image,
)
from .edit import EditOp, EditResult, HybridImageEditor, edit_ops_reference, inpaint_harmonic_patch
from .understand import (
    DualVerifier,
    RefinementSession,
    SemanticSelection,
    analyze_image,
    analyze_render,
    select_regions_semantic,
    summarize_for_llm,
)
from .plugins import (
    DirectorRefineResult,
    HybridDirectorPipeline,
    RefinerConfig,
    UniversalPhotoRefiner,
)
from .memory import (
    GraphMemoryStore,
    MemoryHit,
    VisualAtom,
    VisualAtomStore,
    compute_structural_vector,
    compute_text_vector,
)
from .splat2d import (
    AtomPlacement,
    Compose2DGSResult,
    GaussianAtom,
    compose_2dgs_scene,
    composite_2dgs_atom,
    fit_image_to_2dgs,
    render_2dgs,
)
from .mesh3d import (
    MeshCamera,
    MeshMaterial,
    MeshRenderResult,
    generate_torus_knot_glb,
    render_mesh_bytes,
    render_mesh_file,
)
from .experts import (
    ExpertRegistry,
    LoadedExpert,
    StackedExpertContext,
    apply_style_dna,
    create_expert_from_images,
    create_expert_from_svgs,
    expand_macro,
    stack_experts,
)
from .llm import AgenticGraphGenerator, GenerationOutcome, LLMClient, LLMConfig

__all__ = [
    "__version__",
    "GraphAxisConfig",
    "QualityPreset",
    "list_presets",
    "normalize_quality",
    "KNOWN_PRIMITIVES",
    "gax_syntax_reference",
    "GraphAxisEngine",
    "RenderResult",
    "SceneGraph",
    "parse_gax",
    "load_scene",
    "heal_scene",
    "apply_patch",
    "image_to_graph",
    "DecomposeResult",
    "segment_image",
    "SegmentationResult",
    "RegionInfo",
    "compute_ssim",
    "compute_psnr",
    "compute_mean_delta_e",
    "HybridImageEditor",
    "EditOp",
    "EditResult",
    "edit_ops_reference",
    "inpaint_harmonic_patch",
    "analyze_render",
    "analyze_image",
    "summarize_for_llm",
    "SemanticSelection",
    "select_regions_semantic",
    "RefinerConfig",
    "UniversalPhotoRefiner",
    "DirectorRefineResult",
    "HybridDirectorPipeline",
    "DualVerifier",
    "RefinementSession",
    "GraphMemoryStore",
    "MemoryHit",
    "VisualAtom",
    "VisualAtomStore",
    "GaussianAtom",
    "AtomPlacement",
    "Compose2DGSResult",
    "compose_2dgs_scene",
    "fit_image_to_2dgs",
    "render_2dgs",
    "composite_2dgs_atom",
    "MeshCamera",
    "MeshMaterial",
    "MeshRenderResult",
    "render_mesh_bytes",
    "render_mesh_file",
    "generate_torus_knot_glb",
    "compute_structural_vector",
    "compute_text_vector",
    "ExpertRegistry",
    "LoadedExpert",
    "StackedExpertContext",
    "stack_experts",
    "expand_macro",
    "apply_style_dna",
    "create_expert_from_images",
    "create_expert_from_svgs",
    "SvgImportResult",
    "svg_to_graph",
    "import_svg_file",
    "svg_to_macro_gax",
    "LLMConfig",
    "LLMClient",
    "AgenticGraphGenerator",
    "GenerationOutcome",
]
