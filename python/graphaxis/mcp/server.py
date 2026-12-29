"""Stdio JSON-RPC 2.0 MCP Server exposing GraphAxis tools to Claude/Cursor/Antigravity/n8n."""

from __future__ import annotations

import base64
import io
import json
import sys
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image, UnidentifiedImageError

from .. import __version__
from ..config import GraphAxisConfig, normalize_quality
from ..edit import EditOp, HybridImageEditor
from ..engine.router import GraphAxisEngine
from ..engine.svg_import import svg_to_graph
from ..experts import ExpertRegistry, stack_experts
from ..img2graph import image_to_graph
from ..ir import apply_patch, gax_syntax_reference, heal_scene, scene_to_gax
from ..llm.adapter import sanitize_error_message
from ..memory import GraphMemoryStore, VisualAtomStore
from ..mesh3d import MeshMaterial, generate_torus_knot_glb, render_mesh_bytes
from ..plugins import HybridDirectorPipeline, LoraAdapter, RefinerConfig, UniversalPhotoRefiner
from ..reality import PhotoRealismCascade, RealityModuleRegistry
from ..splat2d import AtomPlacement, compose_2dgs_scene, fit_image_to_2dgs
from ..understand import DualVerifier, analyze_image, analyze_render, summarize_for_llm

MCP_PROTOCOL_VERSION = "2024-11-05"
Image.MAX_IMAGE_PIXELS = 4096 * 4096 * 2
_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_B64_IMAGE_CHARS = (_MAX_IMAGE_BYTES * 4 // 3) + 128
_MAX_STDIO_LINE_BYTES = 32 * 1024 * 1024
_MAX_EDIT_OPS = 32


class UnknownToolError(Exception):
    """Raised strictly when the requested MCP tool name does not exist."""


class InvalidParamsError(Exception):
    """Raised when required JSON-RPC tool arguments are missing or invalid."""

TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "render_graph",
        "description": "Render a compact `.gax` Cartesian scene graph to PNG (plus optional SVG and audit summary).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gax": {"type": "string"},
                "atom_id": {"type": "string"},
                "width": {"type": "integer", "default": 512},
                "height": {"type": "integer", "default": 512},
                "device": {"type": "string", "enum": ["auto", "gpu", "cpu", "npu"], "default": "auto"},
                "quality": {"type": "string", "enum": ["ultra_fast", "balanced", "studio_max"], "default": "balanced"},
                "include_svg": {"type": "boolean", "default": False},
            },
            "required": [],
        },
    },
    {
        "name": "patch_graph",
        "description": "Apply differential PATCH commands to a `.gax` scene graph (or verified `atom_id`) and re-render immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gax": {"type": "string"},
                "atom_id": {"type": "string"},
                "patch": {"type": "string"},
                "width": {"type": "integer", "default": 512},
                "height": {"type": "integer", "default": 512},
            },
            "required": ["patch"],
        },
    },
    {
        "name": "understand_image",
        "description": "Deterministically analyze spatial topology, multi-instance objects[], layers, contour polygons, symmetry, contrast, and optional SAM-style point_prompt mask.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gax": {"type": "string"},
                "image_b64": {"type": "string"},
                "n_regions": {"type": "integer", "default": 12},
                "points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "negative_points": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
                "threshold": {"type": "number", "default": 0.28},
            },
        },
    },
    {
        "name": "img2graph",
        "description": "Decompose a base64 image into an editable Cartesian `.gax` graph with SSIM/PSNR/Delta-E verification.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_b64": {"type": "string"},
                "mode": {"type": "string", "enum": ["gaussians", "regions", "hybrid"], "default": "hybrid"},
                "n_primitives": {"type": "integer", "default": 48},
            },
            "required": ["image_b64"],
        },
    },
    {
        "name": "edit_image",
        "description": "Apply non-destructive OKLCH recolor, bokeh, harmonic inpaint, warp, or overlay edits to a base64 image.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_b64": {"type": "string"},
                "ops": {"type": "array", "items": {"type": "object"}},
                "n_regions": {"type": "integer", "default": 16},
            },
            "required": ["image_b64", "ops"],
        },
    },
    {
        "name": "list_and_stack_experts",
        "description": "List available Expert Packs (.gpack) or stack weighted experts with optional Qdrant RAG context.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "specs": {"type": "array", "items": {"type": "string"}},
                "prompt": {"type": "string", "default": ""},
            },
        },
    },
    {
        "name": "svg_to_gax",
        "description": "Import an external SVG vector file into a compact Cartesian `.gax` scene graph (XXE-safe).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "svg": {"type": "string"},
                "width": {"type": "integer", "default": 512},
                "height": {"type": "integer", "default": 512},
                "render_preview": {"type": "boolean", "default": True},
            },
            "required": ["svg"],
        },
    },
    {
        "name": "fit_2dgs",
        "description": "Fit a base64 image into a resolution-independent pure-Rust 2D Gaussian Splatting atom (0 VRAM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "image_b64": {"type": "string"},
                "n_gaussians": {"type": "integer", "default": 1024},
                "steps": {"type": "integer", "default": 80},
                "max_dim": {"type": "integer", "default": 256},
            },
            "required": ["image_b64"],
        },
    },
    {
        "name": "search_visual_atoms",
        "description": "Search, list, or fetch verified `gax_3d`, `gax_2d`, and `gs2d` visual atoms from Qdrant Visual Atom Store.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "default": ""},
                "kind": {"type": "string", "enum": ["gax_3d", "gax_2d", "gs2d"]},
                "atom_id": {"type": "string"},
                "limit": {"type": "integer", "default": 5},
            },
        },
    },
    {
        "name": "refine_scene",
        "description": "Run Director -> optional distilled Micro-Refiner -> crisp text re-stamp pipeline using RGB+Depth+Normals+Masks (falls back cleanly to pure math).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "gax": {"type": "string"},
                "prompt": {"type": "string", "default": ""},
                "width": {"type": "integer", "default": 512},
                "height": {"type": "integer", "default": 512},
                "refiner_provider": {"type": "string", "enum": ["none", "comfyui", "a1111", "openai-compatible"], "default": "none"},
                "refiner_url": {"type": "string", "default": ""},
                "refiner_model": {"type": "string", "default": ""},
                "strength": {"type": "number", "default": 0.42},
                "steps": {"type": "integer", "default": 4},
                "quality": {"type": "string", "enum": ["ultra_fast", "balanced", "studio_max"], "default": "balanced"},
                "preserve_text": {"type": "boolean", "default": True},
            },
            "required": ["gax"],
        },
    },
    {
        "name": "render_mesh3d",
        "description": "Render an `.obj`/`.glb` 3D mesh (base64 or `preset='torus_knot'`) using pure-Rust AABB BVH PBR raytracing (0 VRAM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "mesh_b64": {"type": "string"},
                "format": {"type": "string", "enum": ["obj", "glb"], "default": "glb"},
                "preset": {"type": "string", "enum": ["torus_knot"]},
                "width": {"type": "integer", "default": 512},
                "height": {"type": "integer", "default": 512},
                "metallic": {"type": "number", "default": 0.82},
                "roughness": {"type": "number", "default": 0.22},
                "sky": {"type": "string", "enum": ["studio", "white_studio", "sunset", "cyber", "night"], "default": "studio"},
                "quality": {"type": "string", "enum": ["ultra_fast", "balanced", "studio_max"], "default": "balanced"},
            },
        },
    },
    {
        "name": "compose_2dgs",
        "description": "Compose verified 2DGS atoms from Qdrant Visual Atom Store with OKLCH recolor, soft drop shadows, and backdrop (0 VRAM).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "placements": {"type": "array", "items": {"type": "object"}},
                "backdrop_gax": {"type": "string"},
                "width": {"type": "integer", "default": 512},
                "height": {"type": "integer", "default": 512},
            },
            "required": ["placements"],
        },
    },
    {
        "name": "render_reality_module",
        "description": "List or render modular Reality Modules (e.g. `arcos_queretaro`) using the automatic D -> C -> B -> A photo-realism fallback cascade.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "render"], "default": "render"},
                "module_id": {"type": "string", "default": "arcos_queretaro"},
                "preset": {"type": "string", "default": "golden_hour"},
                "prompt": {"type": "string", "default": ""},
                "preferred_path": {"type": "string", "enum": ["auto", "D", "C", "B", "A"], "default": "auto"},
                "quality": {"type": "string", "enum": ["ultra_fast", "balanced", "studio_max"], "default": "balanced"},
                "width": {"type": "integer", "default": 640},
                "height": {"type": "integer", "default": 480},
                "refiner_provider": {"type": "string", "enum": ["none", "comfyui", "a1111", "openai-compatible"], "default": "none"},
                "refiner_url": {"type": "string", "default": ""},
                "refiner_model": {"type": "string", "default": ""},
                "loras": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
]


def _png_b64(arr: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_img(b64: str) -> np.ndarray:
    if not isinstance(b64, str) or not b64.strip():
        raise InvalidParamsError("Missing or empty 'image_b64'.")
    if len(b64) > _MAX_B64_IMAGE_CHARS:
        raise InvalidParamsError("Image payload exceeds 20 MiB limit.")
    try:
        raw = base64.b64decode(b64, validate=True)
    except Exception as exc:
        raise InvalidParamsError("Invalid base64 image payload.") from exc
    if not raw or len(raw) > _MAX_IMAGE_BYTES:
        raise InvalidParamsError("Image payload empty or exceeds 20 MiB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width > 4096 or im.height > 4096:
                raise InvalidParamsError("Image dimensions exceed 4096x4096 limit.")
            return np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    except InvalidParamsError:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise ValueError("Invalid or unsupported image file.") from exc


def _safe_int_param(val: Any, name: str, default: int, lo: int, hi: int) -> int:
    if val is None:
        return default
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise InvalidParamsError(f"Parameter '{name}' must be an integer.")
    iv = int(val)
    if not (lo <= iv <= hi):
        raise InvalidParamsError(f"Parameter '{name}' must be within [{lo}, {hi}].")
    return iv


class GraphAxisMCPServer:
    def __init__(
        self,
        *,
        device: str = "auto",
        memory_path: Optional[str | Path] = ":memory:",
        qdrant_url: Optional[str] = None,
        experts_dir: Optional[str] = None,
    ) -> None:
        self.device = device
        self.engine = GraphAxisEngine(device=device)
        self.store = GraphMemoryStore(path=memory_path, url=qdrant_url)
        self.atom_store = VisualAtomStore(path=memory_path, url=qdrant_url)
        self.registry = ExpertRegistry(extra_dirs=[experts_dir] if experts_dir else None)
        self.reality_registry = RealityModuleRegistry()

    def close(self) -> None:
        for obj in (self.store, self.atom_store):
            try:
                obj.close()
            except Exception:
                pass

    def __enter__(self) -> "GraphAxisMCPServer":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()

    def _resolve_gax_or_atom(self, raw_gax: Any, raw_atom_id: Any) -> Optional[str]:
        if isinstance(raw_atom_id, str) and raw_atom_id.strip():
            aid = raw_atom_id.strip()
            if len(aid) > 256 or ".." in aid or "\\" in aid or "\x00" in aid or "\r" in aid or "\n" in aid:
                raise InvalidParamsError("Invalid 'atom_id'.")
            atom = self.atom_store.get(aid)
            if atom is None or not atom.gax:
                raise InvalidParamsError(f"Atom '{aid}' not found or has no .gax scene.")
            return atom.gax
        if isinstance(raw_gax, str) and raw_gax.strip():
            cand = raw_gax.strip()
            if "\n" not in cand and " " not in cand and len(cand) <= 256 and ".." not in cand and "\\" not in cand:
                atom = self.atom_store.get(cand)
                if atom is not None and atom.gax:
                    return atom.gax
            return raw_gax
        return None

    def _call_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name == "render_graph":
            gax_src = self._resolve_gax_or_atom(args.get("gax"), args.get("atom_id"))
            if not gax_src:
                raise InvalidParamsError("Tool 'render_graph' requires 'gax' or 'atom_id'.")
            res = self.engine.render(
                gax_src,
                width=_safe_int_param(args.get("width"), "width", 512, 16, 4096),
                height=_safe_int_param(args.get("height"), "height", 512, 16, 4096),
                device=args.get("device", self.device),
                quality=args.get("quality"),
                include_svg=bool(args.get("include_svg", False)),
            )
            audit = analyze_render(res)
            ver = DualVerifier().verify(res)
            payload = {
                "summary": summarize_for_llm(audit),
                "passed": ver.passed,
                "score": ver.score,
                "render_ms": audit.render_ms,
                "device": audit.render_device,
                "warnings": res.warnings[:8],
                "svg": res.svg,
            }
            if res.warnings or not ver.passed:
                payload["syntax_reference"] = gax_syntax_reference()
            return {
                "content": [
                    {"type": "text", "text": json.dumps(payload, indent=2)},
                    {"type": "image", "data": _png_b64(res.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "patch_graph":
            gax_src = self._resolve_gax_or_atom(args.get("gax"), args.get("atom_id"))
            if not gax_src or not isinstance(args.get("patch"), str):
                raise InvalidParamsError("Tool 'patch_graph' requires ('gax' or 'atom_id') and string parameter 'patch'.")
            sc, _ = heal_scene(gax_src)
            patched = apply_patch(sc, args["patch"])
            res = self.engine.render(
                patched,
                width=_safe_int_param(args.get("width"), "width", 512, 16, 4096),
                height=_safe_int_param(args.get("height"), "height", 512, 16, 4096),
            )
            audit = analyze_render(res)
            ver = DualVerifier().verify(res)
            patch_payload: dict[str, Any] = {
                "gax": scene_to_gax(patched),
                "summary": summarize_for_llm(audit),
                "passed": ver.passed,
                "score": ver.score,
                "warnings": res.warnings[:8],
            }
            if res.warnings or not ver.passed:
                patch_payload["syntax_reference"] = gax_syntax_reference()
            return {
                "content": [
                    {"type": "text", "text": json.dumps(patch_payload, indent=2)},
                    {"type": "image", "data": _png_b64(res.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "understand_image":
            if args.get("gax"):
                res = self.engine.render(args["gax"])
                audit = analyze_render(res)
                out = {"summary": summarize_for_llm(audit), "audit": audit.model_dump()}
            elif args.get("image_b64"):
                img_arr = _decode_img(args["image_b64"])
                out = analyze_image(
                    img_arr,
                    n_regions=_safe_int_param(args.get("n_regions"), "n_regions", 12, 2, 64),
                )
                if args.get("points"):
                    from ..img2graph import segment_by_points

                    thr = float(args.get("threshold", 0.28))
                    pm = segment_by_points(
                        img_arr,
                        args["points"],
                        negative_points=args.get("negative_points"),
                        threshold=thr,
                    )
                    out["point_mask"] = pm.to_dict()
            else:
                raise InvalidParamsError("Tool 'understand_image' requires 'gax' or 'image_b64'.")
            return {"content": [{"type": "text", "text": json.dumps(out, indent=2)}], "isError": False}

        if name == "img2graph":
            if "image_b64" not in args:
                raise InvalidParamsError("Tool 'img2graph' requires 'image_b64'.")
            arr = _decode_img(args["image_b64"])
            dec = image_to_graph(
                arr,
                mode=str(args.get("mode", "hybrid")),
                n_primitives=_safe_int_param(args.get("n_primitives"), "n_primitives", 48, 4, 160),
                verify=True,
                device=self.device,
            )
            payload = {
                "ssim": dec.ssim,
                "psnr": dec.psnr,
                "delta_e": dec.delta_e,
                "decompose_ms": dec.decompose_ms,
                "gax": scene_to_gax(dec.scene),
            }
            content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(payload, indent=2)}]
            if dec.preview_rgba is not None:
                content.append({"type": "image", "data": _png_b64(dec.preview_rgba), "mimeType": "image/png"})
            return {"content": content, "isError": False}

        if name == "edit_image":
            if "image_b64" not in args or not isinstance(args.get("ops"), list):
                raise InvalidParamsError("Tool 'edit_image' requires 'image_b64' and list parameter 'ops'.")
            if len(args["ops"]) > _MAX_EDIT_OPS:
                raise InvalidParamsError(f"At most {_MAX_EDIT_OPS} edit ops allowed per request.")
            arr = _decode_img(args["image_b64"])
            ops: list[EditOp] = []
            for item in args["ops"]:
                try:
                    ops.append(EditOp.from_dict(item))
                except ValueError as exc:
                    raise InvalidParamsError(str(exc)) from exc
            editor = HybridImageEditor(
                arr,
                n_regions=_safe_int_param(args.get("n_regions"), "n_regions", 16, 2, 64),
            )
            ed = editor.apply(ops, device=self.device)
            meta = {
                "edit_ms": ed.edit_ms,
                "untouched_preserved_ratio": ed.untouched_preserved_ratio,
                "warnings": ed.warnings,
            }
            return {
                "content": [
                    {"type": "text", "text": json.dumps(meta, indent=2)},
                    {"type": "image", "data": _png_b64(ed.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "list_and_stack_experts":
            specs = args.get("specs")
            if specs:
                try:
                    stacked = stack_experts(list(specs), self.registry)
                except KeyError as exc:
                    listing = [
                        {"id": e.manifest.id, "name": e.manifest.name, "macros": sorted(e.macros.keys()), "exemplars": sorted(e.exemplars.keys())}
                        for e in self.registry.list_experts()
                    ]
                    return {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "warning": str(exc),
                                        "available_experts": listing,
                                        "syntax_reference": gax_syntax_reference(),
                                    },
                                    indent=2,
                                ),
                            }
                        ],
                        "isError": True,
                    }
                ctx = stacked.build_llm_context(str(args.get("prompt", "")), memory_store=self.store)
                ctx = f"{ctx}\n\n{gax_syntax_reference()}"
                return {"content": [{"type": "text", "text": ctx}], "isError": False}
            listing = [
                {"id": e.manifest.id, "name": e.manifest.name, "macros": sorted(e.macros.keys()), "exemplars": sorted(e.exemplars.keys())}
                for e in self.registry.list_experts()
            ]
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps({"experts": listing, "syntax_reference": gax_syntax_reference()}, indent=2),
                    }
                ],
                "isError": False,
            }

        if name == "svg_to_gax":
            svg_raw = args.get("svg")
            if not isinstance(svg_raw, str) or not svg_raw.strip():
                raise InvalidParamsError("Tool 'svg_to_gax' requires non-empty string parameter 'svg'.")
            w = _safe_int_param(args.get("width"), "width", 512, 16, 4096)
            h = _safe_int_param(args.get("height"), "height", 512, 16, 4096)
            imp = svg_to_graph(svg_raw, width=w, height=h)
            payload: dict[str, Any] = {
                "gax": imp.gax,
                "imported_nodes": imp.imported_nodes,
                "source_elements": imp.source_elements,
                "import_ms": imp.import_ms,
                "warnings": imp.warnings,
            }
            content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps(payload, indent=2)}]
            if bool(args.get("render_preview", True)):
                res = self.engine.render(imp.scene, width=w, height=h)
                content.append({"type": "image", "data": _png_b64(res.rgba), "mimeType": "image/png"})
            return {"content": content, "isError": False}

        if name == "fit_2dgs":
            if "image_b64" not in args:
                raise InvalidParamsError("Tool 'fit_2dgs' requires 'image_b64'.")
            arr = _decode_img(args["image_b64"])
            n_g = _safe_int_param(args.get("n_gaussians"), "n_gaussians", 1024, 16, 8192)
            steps = _safe_int_param(args.get("steps"), "steps", 80, 10, 300)
            max_dim = _safe_int_param(args.get("max_dim"), "max_dim", 256, 32, 512)
            atom, preview = fit_image_to_2dgs(arr, n_gaussians=n_g, steps=steps, max_dim=max_dim)
            payload = {
                "psnr": atom.psnr,
                "ssim": atom.ssim,
                "fit_ms": atom.fit_ms,
                "n_gaussians": len(atom.gaussians),
                "atom_json": atom.to_json(indent=None),
            }
            return {
                "content": [
                    {"type": "text", "text": json.dumps(payload, indent=2)},
                    {"type": "image", "data": _png_b64(preview), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "search_visual_atoms":
            atom_id = str(args.get("atom_id") or "").strip()
            kind = args.get("kind")
            if kind is not None and kind not in ("gax_3d", "gax_2d", "gs2d"):
                raise InvalidParamsError("Parameter 'kind' must be one of: gax_3d, gax_2d, gs2d.")
            if atom_id:
                atom = self.atom_store.get(atom_id)
                if atom is None:
                    return {
                        "content": [
                            {
                                "type": "text",
                                "text": json.dumps(
                                    {
                                        "error": f"Atom '{atom_id}' not found.",
                                        "available": [a["atom_id"] for a in self.atom_store.list_atoms(kind=kind)],
                                    },
                                    indent=2,
                                ),
                            }
                        ],
                        "isError": True,
                    }
                content_out: list[dict[str, Any]] = [
                    {"type": "text", "text": json.dumps(atom.model_dump(), indent=2)}
                ]
                if atom.gax:
                    res = self.engine.render(atom.gax, width=384, height=384)
                    content_out.append({"type": "image", "data": _png_b64(res.rgba), "mimeType": "image/png"})
                return {"content": content_out, "isError": False}
            query = str(args.get("query") or "")
            limit = _safe_int_param(args.get("limit"), "limit", 5, 1, 50)
            hits = self.atom_store.search(query, kind=kind, limit=limit) if query.strip() else self.atom_store.list_atoms(kind=kind)[:limit]
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {"matches": hits, "total_atoms": len(self.atom_store.list_atoms())},
                            indent=2,
                        ),
                    }
                ],
                "isError": False,
            }

        if name == "refine_scene":
            if not isinstance(args.get("gax"), str) or not args["gax"].strip():
                raise InvalidParamsError("Tool 'refine_scene' requires non-empty string parameter 'gax'.")
            prov = str(args.get("refiner_provider", "none")).strip().lower()
            if prov not in ("none", "comfyui", "a1111", "openai-compatible"):
                raise InvalidParamsError("Invalid 'refiner_provider'.")
            strength_raw = args.get("strength", 0.42)
            strength_val = max(0.05, min(0.95, float(strength_raw)))
            steps_val = _safe_int_param(args.get("steps"), "steps", 4, 1, 20)
            cfg = RefinerConfig(
                provider=prov,  # type: ignore[arg-type]
                base_url=str(args.get("refiner_url") or ""),
                model=str(args.get("refiner_model") or ""),
                steps=steps_val,
                strength=strength_val,
            )
            refiner = UniversalPhotoRefiner(cfg) if prov != "none" else None
            eng = (
                GraphAxisEngine(config=GraphAxisConfig.from_preset(str(args["quality"]), device=self.device))
                if args.get("quality")
                else self.engine
            )
            pipe = HybridDirectorPipeline(engine=eng, refiner=refiner)
            res = pipe.run(
                args["gax"],
                prompt=str(args.get("prompt") or ""),
                width=_safe_int_param(args.get("width"), "width", 512, 16, 2048),
                height=_safe_int_param(args.get("height"), "height", 512, 16, 2048),
                strength=strength_val,
                preserve_text=bool(args.get("preserve_text", True)),
                fallback_to_math=True,
            )
            payload = {
                "refined_used": res.refined_used,
                "refiner_provider": res.refiner_provider,
                "director_ms": res.director_ms,
                "refine_ms": res.refine_ms,
                "restamp_ms": res.restamp_ms,
                "passed": res.verdict.passed,
                "score": res.verdict.score,
                "warnings": res.warnings[:8],
            }
            return {
                "content": [
                    {"type": "text", "text": json.dumps(payload, indent=2)},
                    {"type": "image", "data": _png_b64(res.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "render_mesh3d":
            w = _safe_int_param(args.get("width"), "width", 512, 16, 2048)
            h = _safe_int_param(args.get("height"), "height", 512, 16, 2048)
            if args.get("preset") == "torus_knot":
                data = generate_torus_knot_glb(
                    metallic=max(0.0, min(1.0, float(args.get("metallic", 0.85)))),
                    roughness=max(0.05, min(1.0, float(args.get("roughness", 0.20)))),
                )
                fmt = "glb"
            elif isinstance(args.get("mesh_b64"), str) and args["mesh_b64"].strip():
                if len(args["mesh_b64"]) > _MAX_B64_IMAGE_CHARS:
                    raise InvalidParamsError("mesh_b64 exceeds 20 MiB limit.")
                data = base64.b64decode(args["mesh_b64"], validate=True)
                fmt = str(args.get("format", "glb")).lower()
            else:
                raise InvalidParamsError("Tool 'render_mesh3d' requires 'mesh_b64' or preset='torus_knot'.")
            mat = MeshMaterial(
                metallic=max(0.0, min(1.0, float(args.get("metallic", 0.82)))),
                roughness=max(0.05, min(1.0, float(args.get("roughness", 0.22)))),
                sky=str(args.get("sky", "studio")),  # type: ignore[arg-type]
                quality=normalize_quality(args.get("quality")),  # type: ignore[arg-type]
            )
            res_m = render_mesh_bytes(data, fmt, width=w, height=h, material=mat)
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "triangle_count": res_m.triangle_count,
                                "bvh_nodes": res_m.bvh_nodes,
                                "render_ms": res_m.render_ms,
                            },
                            indent=2,
                        ),
                    },
                    {"type": "image", "data": _png_b64(res_m.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "compose_2dgs":
            raw_pl = args.get("placements")
            if not isinstance(raw_pl, list):
                raise InvalidParamsError("Tool 'compose_2dgs' requires list parameter 'placements'.")
            placements = [AtomPlacement.model_validate(item) for item in raw_pl[:32]]
            c_res = compose_2dgs_scene(
                placements,
                backdrop_gax=str(args["backdrop_gax"]) if args.get("backdrop_gax") else None,
                store=self.atom_store,
                width=_safe_int_param(args.get("width"), "width", 512, 16, 2048),
                height=_safe_int_param(args.get("height"), "height", 512, 16, 2048),
            )
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "atoms_composed": c_res.atoms_composed,
                                "compose_ms": c_res.compose_ms,
                                "warnings": c_res.warnings,
                            },
                            indent=2,
                        ),
                    },
                    {"type": "image", "data": _png_b64(c_res.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        if name == "render_reality_module":
            action = str(args.get("action", "render")).strip().lower()
            if action == "list":
                q = str(args.get("prompt") or "").strip()
                mods = self.reality_registry.search(q) if q else self.reality_registry.list_modules()
                return {
                    "content": [
                        {
                            "type": "text",
                            "text": json.dumps({"modules": [m.summary() for m in mods], "count": len(mods)}, indent=2),
                        }
                    ],
                    "isError": False,
                }
            mod_id = str(args.get("module_id") or "arcos_queretaro").strip()
            preset = str(args.get("preset") or "golden_hour").strip()
            pref = str(args.get("preferred_path") or "auto").strip()
            if pref not in ("auto", "D", "C", "B", "A"):
                pref = "auto"
            q_norm = normalize_quality(args.get("quality"))
            prov = str(args.get("refiner_provider") or "none").strip().lower()
            if prov not in ("none", "comfyui", "a1111", "openai-compatible"):
                raise InvalidParamsError("Invalid 'refiner_provider'.")
            raw_loras = args.get("loras") if isinstance(args.get("loras"), list) else []
            lora_objs = [LoraAdapter.model_validate(item) for item in raw_loras[:8]]
            refiner = None
            ref_url = str(args.get("refiner_url") or "").strip()
            if prov != "none" and ref_url:
                ref_cfg = RefinerConfig(
                    provider=prov,  # type: ignore[arg-type]
                    base_url=ref_url,
                    model=str(args.get("refiner_model") or ""),
                    loras=lora_objs,
                )
                refiner = UniversalPhotoRefiner(ref_cfg)
            cascade = PhotoRealismCascade(
                engine=self.engine,
                config=GraphAxisConfig.from_preset(q_norm, device=self.device),
                refiner=refiner,
                atom_store=self.atom_store,
                registry=self.reality_registry,
            )
            c_res_r = cascade.render(
                str(args.get("prompt") or ""),
                module_id=mod_id,
                preset=preset,
                loras=lora_objs,
                preferred_path=pref,  # type: ignore[arg-type]
                width=_safe_int_param(args.get("width"), "width", 640, 16, 2048),
                height=_safe_int_param(args.get("height"), "height", 480, 16, 2048),
                quality=q_norm,
            )
            return {
                "content": [
                    {
                        "type": "text",
                        "text": json.dumps(
                            {
                                "module_id": c_res_r.module_id,
                                "path_used": c_res_r.path_used,
                                "fallback_chain": [s.model_dump() for s in c_res_r.fallback_chain],
                                "total_ms": c_res_r.total_ms,
                                "quality": c_res_r.quality,
                                "refined_used": c_res_r.refined_used,
                                "refiner_provider": c_res_r.refiner_provider,
                                "loras_applied": c_res_r.loras_applied,
                                "warnings": c_res_r.warnings[:8],
                            },
                            indent=2,
                        ),
                    },
                    {"type": "image", "data": _png_b64(c_res_r.rgba), "mimeType": "image/png"},
                ],
                "isError": False,
            }

        raise UnknownToolError(f"Unknown tool '{name}'.")

    def handle_request(self, msg: dict[str, Any]) -> Optional[dict[str, Any]]:
        if not isinstance(msg, dict):
            return {"jsonrpc": "2.0", "id": None, "error": {"code": -32600, "message": "Invalid Request: expected JSON object."}}
        method = msg.get("method", "")
        req_id = msg.get("id")
        raw_params = msg.get("params")

        if req_id is None:
            # JSON-RPC notification
            return None

        if raw_params is None:
            params: dict[str, Any] = {}
        elif isinstance(raw_params, dict):
            params = raw_params
        else:
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Invalid params: expected object."}}

        if method == "initialize":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": MCP_PROTOCOL_VERSION,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "graphaxis-mcp", "version": __version__},
                },
            }
        if method == "ping":
            return {"jsonrpc": "2.0", "id": req_id, "result": {}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOL_SCHEMAS}}
        if method == "resources/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resources": []}}
        if method == "resources/templates/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"resourceTemplates": []}}
        if method == "prompts/list":
            return {"jsonrpc": "2.0", "id": req_id, "result": {"prompts": []}}
        if method == "tools/call":
            tname = str(params.get("name", ""))
            raw_args = params.get("arguments")
            if raw_args is None:
                targs: dict[str, Any] = {}
            elif isinstance(raw_args, dict):
                targs = dict(raw_args)
            else:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": "Tool 'arguments' must be an object."}}
            try:
                res = self._call_tool(tname, targs)
                return {"jsonrpc": "2.0", "id": req_id, "result": res}
            except UnknownToolError as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": str(exc)}}
            except InvalidParamsError as exc:
                return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32602, "message": str(exc)}}
            except Exception as exc:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "result": {"content": [{"type": "text", "text": f"Error: {sanitize_error_message(exc)}"}], "isError": True},
                }

        return {"jsonrpc": "2.0", "id": req_id, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> None:
        while True:
            line = sys.stdin.readline(_MAX_STDIO_LINE_BYTES + 1)
            if not line:
                break
            if len(line) > _MAX_STDIO_LINE_BYTES:
                while line and not line.endswith("\n"):
                    line = sys.stdin.readline(_MAX_STDIO_LINE_BYTES + 1)
                resp: Optional[dict[str, Any]] = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32600, "message": "Request line exceeds 32 MiB limit."},
                }
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
                continue
            raw = line.strip()
            if not raw:
                continue
            try:
                msg = json.loads(raw)
                resp = self.handle_request(msg)
            except Exception as exc:
                resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": sanitize_error_message(exc)}}
            if resp is not None:
                sys.stdout.write(json.dumps(resp) + "\n")
                sys.stdout.flush()
