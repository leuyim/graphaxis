"""FastAPI server exposing GraphAxis REST, SSE live streaming, OpenAI Drop-In API & Web Studio."""

from __future__ import annotations

import base64
import io
import json
import os
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field

from .. import __version__
from ..config import GraphAxisConfig, list_presets, normalize_quality
from ..demos import DEMO_SCENES
from ..edit import EditOp, HybridImageEditor
from ..engine.router import GraphAxisEngine, colorize_masks, probe_devices, validate_device_name
from ..engine.svg_import import svg_to_graph
from ..experts import ExpertRegistry
from ..img2graph import image_to_graph
from ..ir import apply_patch, heal_scene, scene_to_gax
from ..llm import AgenticGraphGenerator, LLMClient, LLMConfig
from ..llm.adapter import sanitize_error_message
from ..memory import GraphMemoryStore, VisualAtomStore
from ..mesh3d import MeshMaterial, generate_torus_knot_glb, render_mesh_bytes
from ..plugins import HybridDirectorPipeline, LoraAdapter, RefinerConfig, UniversalPhotoRefiner
from ..reality import CascadePath, PhotoRealismCascade, RealityModuleRegistry
from ..splat2d import AtomPlacement, compose_2dgs_scene, fit_image_to_2dgs, render_2dgs
from ..understand import DualVerifier, analyze_image, analyze_render, select_regions_semantic, summarize_for_llm

Image.MAX_IMAGE_PIXELS = 4096 * 4096 * 2
_MAX_IMAGE_DIM = 4096
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_MAX_UPLOAD_BYTES = 20 * 1024 * 1024
_MAX_JSON_BODY_BYTES = 2 * 1024 * 1024
_MAX_B64_BODY_BYTES = 28 * 1024 * 1024
_MAX_B64_IMAGE_CHARS = (_MAX_UPLOAD_BYTES * 4 // 3) + 128
_MAX_EDIT_OPS = 32
_MAX_SSE_NODES = 128
_MAX_SSE_DIM = 2048
_CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; "
    "script-src 'self'; connect-src 'self'; object-src 'none'; "
    "form-action 'self'; frame-ancestors 'none'; base-uri 'self'"
)


async def _read_upload_bounded(image: UploadFile) -> bytes:
    raw = await image.read(_MAX_UPLOAD_BYTES + 1)
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MiB limit.")
    return raw


def _png_b64(arr: np.ndarray, mode: str = "RGBA") -> str:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _safe_open_image(raw: bytes) -> np.ndarray:
    if not raw:
        raise HTTPException(status_code=400, detail="Uploaded image is empty.")
    if len(raw) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Image exceeds 20 MiB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width > _MAX_IMAGE_DIM or im.height > _MAX_IMAGE_DIM or im.width < 1 or im.height < 1:
                raise HTTPException(status_code=400, detail=f"Image dimensions must be within [1, {_MAX_IMAGE_DIM}].")
            return np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
    except HTTPException:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
        raise HTTPException(status_code=400, detail="Image exceeds safe pixel limit.") from exc
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise HTTPException(status_code=400, detail="Invalid or unsupported image file.") from exc


def _parse_size(size: Optional[str], fallback: int = 1024) -> tuple[int, int]:
    if not size:
        return fallback, fallback
    if "x" not in size.lower():
        raise HTTPException(status_code=400, detail="Size must use 'WxH' format (e.g. '1024x1024').")
    parts = size.lower().split("x", 1)
    try:
        w, h = int(parts[0].strip()), int(parts[1].strip())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail="Size must use numeric 'WxH' format (e.g. '1024x1024').") from exc
    if not (16 <= w <= 4096 and 16 <= h <= 4096):
        raise HTTPException(status_code=400, detail="Size must be within [16, 4096].")
    return w, h


class RenderRequest(BaseModel):
    gax: Optional[str] = Field(default=None, max_length=524_288)
    atom_id: Optional[str] = Field(default=None, max_length=256)
    scene: Optional[dict[str, Any]] = None
    width: Optional[int] = Field(default=None, ge=16, le=4096)
    height: Optional[int] = Field(default=None, ge=16, le=4096)
    device: Optional[str] = Field(default=None, max_length=32)
    quality: Optional[str] = Field(default=None, max_length=24)
    include_channels: bool = False
    include_svg: bool = False


class PatchRequest(BaseModel):
    gax: Optional[str] = Field(default=None, max_length=524_288)
    atom_id: Optional[str] = Field(default=None, max_length=256)
    patch: str = Field(max_length=131_072)
    width: Optional[int] = Field(default=None, ge=16, le=4096)
    height: Optional[int] = Field(default=None, ge=16, le=4096)
    device: Optional[str] = Field(default=None, max_length=32)
    include_channels: bool = False
    include_svg: bool = False


class OpenAIImageRequest(BaseModel):
    prompt: str = Field(default="", max_length=16_384)
    model: str = Field(default="graphaxis", max_length=128)
    n: int = Field(default=1, ge=1, le=4)
    size: Optional[str] = Field(default="1024x1024", max_length=32)
    response_format: str = Field(default="b64_json", max_length=32)
    # GraphAxis extensions
    gax: Optional[str] = Field(default=None, max_length=524_288)
    demo: Optional[str] = Field(default=None, max_length=128)
    experts: Optional[list[str]] = Field(default=None, max_length=16)
    device: Optional[str] = Field(default=None, max_length=32)
    llm_provider: Optional[str] = Field(default=None, max_length=64)
    llm_base_url: Optional[str] = Field(default=None, max_length=512)
    llm_model: Optional[str] = Field(default=None, max_length=128)
    llm_api_key: Optional[str] = Field(default=None, max_length=512)
    refine_rounds: int = Field(default=1, ge=0, le=4)


class UnderstandRequest(BaseModel):
    gax: Optional[str] = Field(default=None, max_length=524_288)
    image_b64: Optional[str] = Field(default=None, max_length=_MAX_B64_IMAGE_CHARS)
    n_regions: int = Field(default=12, ge=2, le=64)
    device: Optional[str] = Field(default=None, max_length=32)


class PointSegmentRequest(BaseModel):
    image_b64: str = Field(max_length=_MAX_B64_IMAGE_CHARS)
    points: list[list[float]] = Field(min_length=1, max_length=32)
    negative_points: Optional[list[list[float]]] = Field(default=None, max_length=32)
    roi_box: Optional[list[float]] = Field(default=None, max_length=4)
    threshold: float = Field(default=0.28, ge=0.05, le=1.0)
    include_mask_png: bool = False


class Compose2DGSRequest(BaseModel):
    placements: list[dict[str, Any]] = Field(default_factory=list, max_length=32)
    backdrop_gax: Optional[str] = Field(default=None, max_length=524_288)
    width: int = Field(default=512, ge=16, le=2048)
    height: int = Field(default=512, ge=16, le=2048)
    vignette: float = Field(default=0.14, ge=0.0, le=1.0)
    device: Optional[str] = Field(default=None, max_length=32)


class SvgImportRequest(BaseModel):
    svg: str = Field(max_length=1_048_576)
    width: Optional[int] = Field(default=None, ge=16, le=4096)
    height: Optional[int] = Field(default=None, ge=16, le=4096)
    device: Optional[str] = Field(default=None, max_length=32)
    render_preview: bool = True
    include_channels: bool = False


class RefineRequest(BaseModel):
    gax: str = Field(max_length=524_288)
    prompt: str = Field(default="", max_length=4096)
    width: Optional[int] = Field(default=None, ge=16, le=2048)
    height: Optional[int] = Field(default=None, ge=16, le=2048)
    device: Optional[str] = Field(default=None, max_length=32)
    quality: Optional[str] = Field(default=None, max_length=24)
    refiner_provider: str = Field(default="none", max_length=32)
    refiner_url: str = Field(default="", max_length=512)
    refiner_model: str = Field(default="", max_length=128)
    refiner_api_key: Optional[str] = Field(default=None, max_length=512)
    strength: float = Field(default=0.42, ge=0.05, le=0.95)
    steps: int = Field(default=4, ge=1, le=20)
    preserve_text: bool = True
    fallback_to_math: bool = True


class RealityRenderRequest(BaseModel):
    module_id: Optional[str] = Field(default=None, max_length=128)
    prompt: str = Field(default="", max_length=4096)
    preset: str = Field(default="golden_hour", max_length=64)
    gax: Optional[str] = Field(default=None, max_length=524_288)
    preferred_path: CascadePath = "auto"
    allow_fallback: bool = True
    width: int = Field(default=640, ge=16, le=2048)
    height: int = Field(default=640, ge=16, le=2048)
    device: Optional[str] = Field(default=None, max_length=32)
    quality: Optional[str] = Field(default=None, max_length=24)
    refiner_provider: str = Field(default="none", max_length=32)
    refiner_url: str = Field(default="", max_length=512)
    refiner_model: str = Field(default="", max_length=128)
    refiner_api_key: Optional[str] = Field(default=None, max_length=512)
    loras: list[dict[str, Any]] = Field(default_factory=list, max_length=8)
    qdrant_atom_ids: list[str] = Field(default_factory=list, max_length=8)
    strength: Optional[float] = Field(default=None, ge=0.05, le=0.95)
    steps: int = Field(default=4, ge=1, le=20)
    overlay_title: Optional[str] = Field(default=None, max_length=120)
    preserve_text: bool = True


def create_app(
    *,
    device: str = "auto",
    memory_path: Optional[str | Path] = ":memory:",
    qdrant_url: Optional[str] = None,
    experts_dir: Optional[str] = None,
    api_key: Optional[str] = None,
) -> FastAPI:
    raw_key = api_key if api_key is not None else os.environ.get("GRAPHAXIS_API_KEY")
    required_key = (raw_key or "").strip() or None
    store = GraphMemoryStore(path=memory_path, url=qdrant_url)
    atom_store = VisualAtomStore(path=memory_path, url=qdrant_url)
    registry = ExpertRegistry(extra_dirs=[experts_dir] if experts_dir else None)
    reality_registry = RealityModuleRegistry()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        try:
            yield
        finally:
            store.close()
            atom_store.close()

    app = FastAPI(title="GraphAxis API", version=__version__, docs_url="/docs", redoc_url=None, lifespan=lifespan)

    @app.exception_handler(Exception)
    async def safe_unhandled_exception(_request: Request, _exc: Exception):
        return JSONResponse({"detail": "Internal server error."}, status_code=500)

    app.state.memory_store = store
    app.state.atom_store = atom_store
    app.state.expert_registry = registry
    app.state.reality_registry = reality_registry
    app.state.default_device = device

    def _apply_sec_headers(resp, path: str):
        resp.headers["X-Content-Type-Options"] = "nosniff"
        resp.headers["X-Frame-Options"] = "DENY"
        resp.headers["Referrer-Policy"] = "no-referrer"
        resp.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
        resp.headers["Cross-Origin-Opener-Policy"] = "same-origin"
        resp.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        resp.headers["Content-Security-Policy"] = _CSP
        if path.startswith("/v1/"):
            resp.headers["Cache-Control"] = "no-store"
        return resp

    @app.middleware("http")
    async def security_middleware(request: Request, call_next):
        path = request.url.path
        protected_schema = path in ("/docs", "/openapi.json", "/redoc")
        if required_key and (path.startswith("/v1/") or protected_schema):
            auth = request.headers.get("authorization", "")
            token = auth[7:].strip() if auth.lower().startswith("bearer ") else ""
            if not secrets.compare_digest(token, required_key):
                return _apply_sec_headers(JSONResponse({"error": "Unauthorized"}, status_code=401), path)
        cl_header = request.headers.get("content-length")
        if cl_header:
            try:
                cl = int(cl_header)
                limit = _MAX_B64_BODY_BYTES if path in ("/v1/graph/understand", "/v1/graph/img2graph", "/v1/images/edits", "/v1/graph/fit_2dgs", "/v1/graph/select_regions", "/v1/graph/render_mesh3d") else _MAX_JSON_BODY_BYTES
                if cl > limit:
                    return _apply_sec_headers(JSONResponse({"detail": "Request payload too large."}, status_code=413), path)
            except ValueError:
                return _apply_sec_headers(JSONResponse({"detail": "Invalid Content-Length header."}, status_code=400), path)
        response = await call_next(request)
        return _apply_sec_headers(response, path)

    if _STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")

    @app.get("/")
    def index():
        idx = _STATIC_DIR / "index.html"
        if not idx.exists():
            return {"name": "GraphAxis", "status": "ok"}
        return FileResponse(str(idx))

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "version": __version__,
            "memory_backend": store.backend_mode,
            "memory_count": store.count(),
            "atoms_count": atom_store.count(),
            "experts_count": len(registry.list_experts()),
        }

    @app.get("/v1/devices")
    def v1_devices():
        return probe_devices()

    @app.get("/v1/config")
    def v1_config():
        cfg = GraphAxisConfig.from_env(device=device)
        return {
            "version": __version__,
            "active": cfg.public_dict(),
            "presets": list_presets(),
        }

    @app.get("/v1/experts")
    def v1_experts():
        return [
            {
                "id": e.manifest.id,
                "name": e.manifest.name,
                "version": e.manifest.version,
                "description": e.manifest.description,
                "macros": sorted(e.macros.keys()),
                "exemplars": sorted(e.exemplars.keys()),
                "style_dna": e.manifest.style_dna,
            }
            for e in registry.list_experts()
        ]

    @app.get("/v1/demos")
    def v1_demos():
        return {"demos": DEMO_SCENES}

    def _serialize_render(res, include_channels: bool, include_svg: bool) -> dict[str, Any]:
        audit = analyze_render(res)
        verdict = DualVerifier().verify(res)
        payload: dict[str, Any] = {
            "width": res.width,
            "height": res.height,
            "rgb_png_b64": _png_b64(res.rgba, "RGBA"),
            "gax": scene_to_gax(res.scene),
            "audit": audit.model_dump(),
            "llm_summary": summarize_for_llm(audit),
            "verdict": {
                "passed": verdict.passed,
                "score": verdict.score,
                "style_profile": verdict.style_profile,
                "issues": [i.__dict__ for i in verdict.issues],
            },
        }
        if include_channels:
            d_u8 = (np.clip(res.depth, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
            payload["depth_png_b64"] = _png_b64(d_u8, "L")
            payload["normals_png_b64"] = _png_b64(res.normals, "RGB")
            payload["masks_png_b64"] = _png_b64(colorize_masks(res.masks), "RGB")
        if include_svg and res.svg:
            payload["svg"] = res.svg
        return payload

    def _resolve_gax_or_atom(gax: Optional[str], atom_id: Optional[str]) -> Optional[str]:
        if atom_id and atom_id.strip():
            aid = atom_id.strip()
            if len(aid) > 256 or ".." in aid or "\\" in aid or "\x00" in aid or "\r" in aid or "\n" in aid:
                raise HTTPException(status_code=400, detail="Invalid 'atom_id'.")
            atom = atom_store.get(aid)
            if atom is None or not atom.gax:
                raise HTTPException(status_code=404, detail=f"Atom '{aid}' not found or has no .gax scene.")
            return atom.gax
        if gax and gax.strip():
            cand = gax.strip()
            if "\n" not in cand and " " not in cand and len(cand) <= 256 and ".." not in cand and "\\" not in cand:
                atom = atom_store.get(cand)
                if atom is not None and atom.gax:
                    return atom.gax
            return gax
        return None

    @app.post("/v1/graph/render")
    def v1_graph_render(req: RenderRequest):
        resolved_gax = _resolve_gax_or_atom(req.gax, req.atom_id)
        source = resolved_gax if resolved_gax is not None else req.scene
        if source is None:
            raise HTTPException(status_code=400, detail="Provide 'gax', 'atom_id', or 'scene'.")
        try:
            engine = GraphAxisEngine(device=req.device or device)
            res = engine.render(source, width=req.width, height=req.height, quality=req.quality, include_svg=req.include_svg)
            return _serialize_render(res, req.include_channels, req.include_svg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid scene: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/stream")
    def v1_graph_stream(req: RenderRequest):
        source = req.gax if req.gax is not None else req.scene
        if source is None:
            raise HTTPException(status_code=400, detail="Provide either 'gax' or 'scene'.")
        try:
            dev = validate_device_name(req.device or device)
            scene, _ = heal_scene(source)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid request: {sanitize_error_message(exc)}") from exc
        if len(scene.nodes) > _MAX_SSE_NODES:
            raise HTTPException(status_code=400, detail=f"SSE streaming limited to {_MAX_SSE_NODES} nodes.")
        sw = min(req.width or scene.meta.width, _MAX_SSE_DIM)
        sh = min(req.height or scene.meta.height, _MAX_SSE_DIM)

        engine = GraphAxisEngine(device=dev)

        def event_gen():
            try:
                total = len(scene.nodes)
                for step_i, frame in enumerate(engine.render_stream(scene, width=sw, height=sh, device=dev), 1):
                    data = {
                        "step": step_i,
                        "total": total,
                        "render_ms": frame.audit.render_ms,
                        "device": frame.audit.render_device,
                        "rgb_png_b64": _png_b64(frame.rgba, "RGBA"),
                    }
                    yield f"data: {json.dumps(data)}\n\n"
                yield "event: done\ndata: {}\n\n"
            except Exception as exc:
                yield f"event: error\ndata: {json.dumps({'error': sanitize_error_message(exc)})}\n\n"

        return StreamingResponse(
            event_gen(),
            media_type="text/event-stream",
            headers={"X-Accel-Buffering": "no"},
        )

    @app.post("/v1/graph/patch")
    def v1_graph_patch(req: PatchRequest):
        resolved_gax = _resolve_gax_or_atom(req.gax, req.atom_id)
        if resolved_gax is None:
            raise HTTPException(status_code=400, detail="Provide 'gax' or 'atom_id' along with 'patch'.")
        try:
            sc, _ = heal_scene(resolved_gax)
            patched = apply_patch(sc, req.patch)
            engine = GraphAxisEngine(device=req.device or device)
            res = engine.render(patched, width=req.width, height=req.height, include_svg=req.include_svg)
            return _serialize_render(res, req.include_channels, req.include_svg)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid patch: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/understand")
    def v1_graph_understand(req: UnderstandRequest):
        try:
            if req.gax:
                engine = GraphAxisEngine(device=req.device or device)
                res = engine.render(req.gax)
                audit = analyze_render(res)
                return {"audit": audit.model_dump(), "llm_summary": summarize_for_llm(audit)}
            if req.image_b64:
                if len(req.image_b64) > _MAX_B64_IMAGE_CHARS:
                    raise HTTPException(status_code=413, detail="Image payload exceeds 20 MiB limit.")
                try:
                    raw = base64.b64decode(req.image_b64, validate=True)
                except Exception as exc:
                    raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc
                arr = _safe_open_image(raw)
                return analyze_image(arr, n_regions=req.n_regions)
            raise HTTPException(status_code=400, detail="Provide 'gax' or 'image_b64'.")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Understand error: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/segment_point")
    def v1_graph_segment_point(req: PointSegmentRequest):
        if len(req.image_b64) > _MAX_B64_IMAGE_CHARS:
            raise HTTPException(status_code=413, detail="Image payload exceeds 20 MiB limit.")
        try:
            raw = base64.b64decode(req.image_b64, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid base64 image payload.") from exc
        arr = _safe_open_image(raw)
        try:
            from ..img2graph import segment_by_points

            pm = segment_by_points(
                arr,
                req.points,
                negative_points=req.negative_points,
                roi_box=req.roi_box,
                threshold=req.threshold,
            )
            payload = pm.to_dict()
            if req.include_mask_png:
                payload["mask_png_b64"] = _png_b64((pm.mask.astype(np.uint8) * 255), "L")
            return payload
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=sanitize_error_message(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Segment point error: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/img2graph")
    async def v1_graph_img2graph(
        image: UploadFile = File(...),
        mode: str = Form("hybrid"),
        n_primitives: int = Form(48),
        req_device: Optional[str] = Form(None),
    ):
        raw = await _read_upload_bounded(image)
        if mode not in ("gaussians", "regions", "hybrid"):
            raise HTTPException(status_code=400, detail="Invalid mode.")
        n_primitives = max(4, min(160, int(n_primitives)))
        arr = _safe_open_image(raw)
        try:
            dev = validate_device_name(req_device or device)
            dec = image_to_graph(arr, mode=mode, n_primitives=n_primitives, width=min(arr.shape[1], 512), height=min(arr.shape[0], 512), verify=True, device=dev)
            return {
                "mode": dec.mode,
                "decompose_ms": dec.decompose_ms,
                "ssim": dec.ssim,
                "psnr": dec.psnr,
                "delta_e": dec.delta_e,
                "node_count": len(dec.scene.nodes),
                "gax": scene_to_gax(dec.scene),
                "preview_png_b64": _png_b64(dec.preview_rgba, "RGBA") if dec.preview_rgba is not None else None,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"img2graph error: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/images/generations")
    def v1_images_generations(req: OpenAIImageRequest):
        w, h = _parse_size(req.size, 1024)
        engine = GraphAxisEngine(device=req.device or device)
        def _render_n_variants(source_scene, count: int) -> tuple[list[dict[str, str]], Any]:
            base_sc, _ = heal_scene(source_scene)
            data_out: list[dict[str, str]] = []
            first_res = None
            for i in range(max(1, min(4, int(count)))):
                if i == 0:
                    sc_i = base_sc
                else:
                    sc_data = base_sc.model_dump()
                    sc_data["meta"]["seed"] = int(base_sc.meta.seed) + i
                    sc_i = sc_data
                ri = engine.render(sc_i, width=w, height=h)
                if first_res is None:
                    first_res = ri
                data_out.append({"b64_json": _png_b64(ri.rgba, "RGBA")})
            return data_out, first_res

        try:
            if req.gax:
                data_items, res = _render_n_variants(req.gax, req.n)
                audit = analyze_render(res)
                return {
                    "created": int(time.time()),
                    "data": data_items,
                    "graphaxis": {
                        "render_device": audit.render_device,
                        "render_ms": audit.render_ms,
                        "gax": scene_to_gax(res.scene),
                        "audit": audit.model_dump(),
                    },
                }

            if req.demo and req.demo in DEMO_SCENES:
                data_items, res = _render_n_variants(DEMO_SCENES[req.demo], req.n)
                audit = analyze_render(res)
                return {
                    "created": int(time.time()),
                    "data": data_items,
                    "graphaxis": {
                        "render_device": audit.render_device,
                        "render_ms": audit.render_ms,
                        "gax": scene_to_gax(res.scene),
                        "demo": req.demo,
                    },
                }

            if req.llm_provider and req.llm_model:
                cfg = LLMConfig(
                    provider=req.llm_provider,
                    base_url=req.llm_base_url or "http://127.0.0.1:11434/v1",
                    model=req.llm_model,
                    api_key=req.llm_api_key,
                )
                gen = AgenticGraphGenerator(
                    LLMClient(cfg),
                    engine=engine,
                    memory_store=store,
                    expert_registry=registry,
                )
                out = gen.generate(req.prompt, experts=req.experts, width=w, height=h, max_refine_rounds=req.refine_rounds)
                data_items, _ = _render_n_variants(out.scene, req.n)
                return {
                    "created": int(time.time()),
                    "data": data_items,
                    "graphaxis": {
                        "render_device": out.result.audit.render_device,
                        "render_ms": out.result.audit.render_ms,
                        "cache_hit": out.cache_hit,
                        "indexed": out.indexed_in_memory,
                        "verdict_passed": out.verdict.passed,
                        "verdict_score": out.verdict.score,
                        "gax": scene_to_gax(out.scene),
                    },
                }

            # Zero-LLM smart fallback: search Qdrant verified library by prompt
            if req.prompt:
                hits = store.search_by_prompt(req.prompt, limit=1, min_score=0.35, expert_ids=req.experts)
                if hits and hits[0].payload.get("gax"):
                    data_items, res = _render_n_variants(str(hits[0].payload["gax"]), req.n)
                    return {
                        "created": int(time.time()),
                        "data": data_items,
                        "graphaxis": {
                            "mode": "qdrant_match",
                            "match_id": hits[0].point_id,
                            "match_score": hits[0].score,
                            "render_device": res.audit.render_device,
                            "render_ms": res.audit.render_ms,
                        },
                    }
            raise HTTPException(
                status_code=400,
                detail="Provide 'gax', 'demo', or ('llm_provider' + 'llm_model'), or index Qdrant exemplars first.",
            )
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Generation failed: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/images/edits")
    async def v1_images_edits(
        image: UploadFile = File(...),
        ops_json: Optional[str] = Form(None),
        overlay_gax: Optional[str] = Form(None),
        n_regions: int = Form(16),
        req_device: Optional[str] = Form(None),
    ):
        raw = await _read_upload_bounded(image)
        arr = _safe_open_image(raw)
        try:
            dev = validate_device_name(req_device or device)
            ops: list[EditOp] = []
            if ops_json:
                if len(ops_json) > 131_072:
                    raise HTTPException(status_code=413, detail="'ops_json' exceeds size limit.")
                parsed_ops = json.loads(ops_json)
                if not isinstance(parsed_ops, list) or not all(isinstance(x, dict) for x in parsed_ops):
                    raise HTTPException(status_code=400, detail="'ops_json' must be a JSON array of objects.")
                if len(parsed_ops) > _MAX_EDIT_OPS:
                    raise HTTPException(status_code=400, detail=f"At most {_MAX_EDIT_OPS} edit ops allowed per request.")
                for item in parsed_ops:
                    ops.append(EditOp.from_dict(item))
            if overlay_gax:
                if len(overlay_gax) > 524_288:
                    raise HTTPException(status_code=413, detail="'overlay_gax' exceeds size limit.")
                ops.append(EditOp(op="overlay", overlay_scene=overlay_gax))
            editor = HybridImageEditor(arr, n_regions=max(2, min(64, int(n_regions))))
            ed = editor.apply(ops, device=dev)
            return {
                "created": int(time.time()),
                "data": [{"b64_json": _png_b64(ed.rgba, "RGBA")}],
                "graphaxis": {
                    "edit_ms": ed.edit_ms,
                    "untouched_preserved_ratio": ed.untouched_preserved_ratio,
                    "psnr_untouched": ed.psnr_untouched,
                    "warnings": ed.warnings,
                },
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Edit failed: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/svg2gax")
    def v1_graph_svg2gax(req: SvgImportRequest):
        try:
            imp = svg_to_graph(req.svg, width=req.width, height=req.height)
            out: dict[str, Any] = {
                "gax": imp.gax,
                "imported_nodes": imp.imported_nodes,
                "source_elements": imp.source_elements,
                "import_ms": imp.import_ms,
                "warnings": imp.warnings,
            }
            if req.render_preview:
                engine = GraphAxisEngine(device=req.device or device)
                res = engine.render(imp.scene, width=req.width, height=req.height)
                out["rgb_png_b64"] = _png_b64(res.rgba, "RGBA")
                out["render_ms"] = res.audit.render_ms
                if req.include_channels:
                    d_u8 = (np.clip(res.depth, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                    out["depth_png_b64"] = _png_b64(d_u8, "L")
                    out["normals_png_b64"] = _png_b64(res.normals, "RGB")
                    out["masks_png_b64"] = _png_b64(colorize_masks(res.masks), "RGB")
            return out
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"svg2gax error: {sanitize_error_message(exc)}") from exc

    @app.get("/v1/memory/search")
    def v1_memory_search(q: str, limit: int = 3, min_score: float = 0.35):
        if len(q) > 4096:
            raise HTTPException(status_code=400, detail="Search query exceeds 4096 characters.")
        hits = store.search_by_prompt(q, limit=max(1, min(20, limit)), min_score=max(-1.0, min(1.0, min_score)))
        return {"backend": store.backend_mode, "hits": [h.model_dump() for h in hits]}

    @app.get("/v1/atoms")
    def v1_atoms_list(q: str = "", kind: Optional[str] = None, limit: int = 12):
        if len(q) > 1024:
            raise HTTPException(status_code=400, detail="Atom query exceeds 1024 characters.")
        if kind is not None and kind not in ("gax_3d", "gax_2d", "gs2d"):
            raise HTTPException(status_code=400, detail="Parameter 'kind' must be one of: gax_3d, gax_2d, gs2d.")
        lim = max(1, min(50, int(limit)))
        if q.strip():
            return {"backend": atom_store.backend_mode, "matches": atom_store.search(q, kind=kind, limit=lim), "total_atoms": atom_store.count()}
        return {"backend": atom_store.backend_mode, "atoms": atom_store.list_atoms(kind=kind)[:lim], "total_atoms": atom_store.count()}

    @app.get("/v1/atoms/{atom_id:path}")
    def v1_atom_get(atom_id: str, render_preview: bool = False):
        aid = (atom_id or "").strip()
        if not aid or len(aid) > 256 or ".." in aid or "\\" in aid or "\x00" in aid or "\r" in aid or "\n" in aid:
            raise HTTPException(status_code=400, detail="Invalid atom_id.")
        atom = atom_store.get(aid)
        if atom is None:
            raise HTTPException(status_code=404, detail="Atom not found.")
        payload = atom.model_dump()
        if render_preview and atom.gax:
            engine = GraphAxisEngine(device=device)
            res = engine.render(atom.gax, width=384, height=384)
            payload["preview_png_b64"] = _png_b64(res.rgba, "RGBA")
        return payload

    @app.post("/v1/graph/fit_2dgs")
    async def v1_graph_fit_2dgs(
        image: UploadFile = File(...),
        n_gaussians: int = Form(1024),
        steps: int = Form(80),
        max_dim: int = Form(256),
        width: Optional[int] = Form(None),
        height: Optional[int] = Form(None),
        include_atom_json: bool = Form(True),
    ):
        raw = await _read_upload_bounded(image)
        arr = _safe_open_image(raw)
        try:
            n_g = max(16, min(8192, int(n_gaussians)))
            st = max(10, min(300, int(steps)))
            md = max(32, min(512, int(max_dim)))
            atom, preview = fit_image_to_2dgs(arr, n_gaussians=n_g, steps=st, max_dim=md)
            if width is not None or height is not None:
                ow = max(16, min(2048, int(width or atom.width)))
                oh = max(16, min(2048, int(height or atom.height)))
                preview = render_2dgs(atom, width=ow, height=oh)
            out: dict[str, Any] = {
                "psnr": atom.psnr,
                "ssim": atom.ssim,
                "fit_ms": atom.fit_ms,
                "n_gaussians": len(atom.gaussians),
                "preview_png_b64": _png_b64(preview, "RGBA"),
            }
            if include_atom_json:
                out["atom"] = atom.model_dump()
            return out
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"fit_2dgs failed: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/refine")
    def v1_graph_refine(req: RefineRequest):
        prov = req.refiner_provider.strip().lower()
        if prov not in ("none", "comfyui", "a1111", "openai-compatible"):
            raise HTTPException(status_code=400, detail="refiner_provider must be one of: none, comfyui, a1111, openai-compatible.")
        try:
            cfg = RefinerConfig(
                provider=prov,  # type: ignore[arg-type]
                base_url=req.refiner_url,
                model=req.refiner_model,
                api_key=req.refiner_api_key,
                steps=req.steps,
                strength=req.strength,
            )
            refiner = UniversalPhotoRefiner(cfg) if prov != "none" else None
            cfg_obj = GraphAxisConfig.from_preset(req.quality, device=req.device or device) if req.quality else GraphAxisConfig.from_env(device=req.device or device)
            eng = GraphAxisEngine(config=cfg_obj)
            pipe = HybridDirectorPipeline(engine=eng, refiner=refiner)
            res = pipe.run(
                req.gax,
                prompt=req.prompt,
                width=req.width,
                height=req.height,
                strength=req.strength,
                preserve_text=req.preserve_text,
                fallback_to_math=req.fallback_to_math,
            )
            return {
                "rgb_png_b64": _png_b64(res.rgba, "RGBA"),
                "refined_used": res.refined_used,
                "refiner_provider": res.refiner_provider,
                "director_ms": res.director_ms,
                "refine_ms": res.refine_ms,
                "restamp_ms": res.restamp_ms,
                "passed": res.verdict.passed,
                "score": res.verdict.score,
                "warnings": res.warnings[:8],
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=f"Refiner config error: {sanitize_error_message(exc)}") from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Refine failed: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/select_regions")
    async def v1_graph_select_regions(
        image: UploadFile = File(...),
        query: str = Form(...),
        n_regions: int = Form(16),
    ):
        if not query or len(query) > 512:
            raise HTTPException(status_code=400, detail="'query' must be 1..512 characters.")
        raw = await _read_upload_bounded(image)
        arr = _safe_open_image(raw)
        try:
            sel = select_regions_semantic(arr, query, n_regions=max(2, min(64, int(n_regions))))
            return sel.model_dump()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"select_regions failed: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/render_mesh3d")
    async def v1_graph_render_mesh3d(
        mesh: Optional[UploadFile] = File(None),
        preset: Optional[str] = Form(None),
        mesh_format: Optional[str] = Form(None),
        width: int = Form(512),
        height: int = Form(512),
        metallic: float = Form(0.82),
        roughness: float = Form(0.22),
        sky: str = Form("studio"),
        quality: str = Form("balanced"),
        texture: Optional[UploadFile] = File(None),
        hdri: Optional[UploadFile] = File(None),
    ):
        try:
            if mesh is not None:
                m_bytes = await mesh.read(16 * 1024 * 1024 + 1)
                if len(m_bytes) > 16 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="Mesh exceeds 16 MiB limit.")
                fname = (mesh.filename or "").lower()
                fmt = (mesh_format or ("obj" if fname.endswith(".obj") else "glb")).lower()
            elif preset == "torus_knot":
                m_bytes = generate_torus_knot_glb(
                    metallic=max(0.0, min(1.0, float(metallic))),
                    roughness=max(0.05, min(1.0, float(roughness))),
                )
                fmt = "glb"
            else:
                raise HTTPException(status_code=400, detail="Provide 'mesh' file upload or preset='torus_knot'.")
            tex_arr = _safe_open_image(await _read_upload_bounded(texture)) if texture is not None else None
            hdri_arr = _safe_open_image(await _read_upload_bounded(hdri)) if hdri is not None else None
            q_norm = normalize_quality(quality)
            mat = MeshMaterial(
                metallic=max(0.0, min(1.0, float(metallic))),
                roughness=max(0.05, min(1.0, float(roughness))),
                sky=sky if sky in ("studio", "white_studio", "sunset", "cyber", "night") else "studio",  # type: ignore[arg-type]
                quality=q_norm,  # type: ignore[arg-type]
            )
            res_m = render_mesh_bytes(
                m_bytes,
                fmt,
                width=max(16, min(2048, int(width))),
                height=max(16, min(2048, int(height))),
                material=mat,
                texture_rgba=tex_arr,
                hdri_rgba=hdri_arr,
            )
            return {
                "rgb_png_b64": _png_b64(res_m.rgba, "RGBA"),
                "triangle_count": res_m.triangle_count,
                "bvh_nodes": res_m.bvh_nodes,
                "render_ms": res_m.render_ms,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"render_mesh3d failed: {sanitize_error_message(exc)}") from exc

    @app.post("/v1/graph/compose_2dgs")
    def v1_graph_compose_2dgs(req: Compose2DGSRequest):
        try:
            placements = [AtomPlacement.model_validate(item) for item in req.placements]
            c_res = compose_2dgs_scene(
                placements,
                backdrop_gax=req.backdrop_gax,
                store=atom_store,
                width=req.width,
                height=req.height,
                vignette=req.vignette,
                device=req.device or device,
            )
            return {
                "rgb_png_b64": _png_b64(c_res.rgba, "RGBA"),
                "atoms_composed": c_res.atoms_composed,
                "compose_ms": c_res.compose_ms,
                "warnings": c_res.warnings,
            }
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"compose_2dgs failed: {sanitize_error_message(exc)}") from exc

    @app.get("/v1/reality/modules")
    def v1_reality_modules(query: Optional[str] = None):
        mods = reality_registry.search(query) if query else reality_registry.list_modules()
        return {"modules": [m.summary() for m in mods], "count": len(mods)}

    @app.post("/v1/reality/render")
    def v1_reality_render(req: RealityRenderRequest):
        prov = req.refiner_provider.strip().lower()
        if prov not in ("none", "comfyui", "a1111", "openai-compatible"):
            raise HTTPException(status_code=400, detail="refiner_provider must be one of: none, comfyui, a1111, openai-compatible.")
        try:
            lora_objs = [LoraAdapter.model_validate(item) for item in req.loras[:8]]
            cfg_obj = (
                GraphAxisConfig.from_preset(req.quality, device=req.device or device)
                if req.quality
                else GraphAxisConfig.from_env(device=req.device or device)
            )
            refiner = None
            if prov != "none" and req.refiner_url.strip():
                ref_cfg = RefinerConfig(
                    provider=prov,  # type: ignore[arg-type]
                    base_url=req.refiner_url,
                    model=req.refiner_model,
                    api_key=req.refiner_api_key,
                    steps=req.steps,
                    strength=req.strength if req.strength is not None else cfg_obj.refiner_strength,
                    loras=lora_objs,
                )
                refiner = UniversalPhotoRefiner(ref_cfg)
            cascade = PhotoRealismCascade(
                engine=GraphAxisEngine(config=cfg_obj),
                config=cfg_obj,
                refiner=refiner,
                atom_store=atom_store,
                registry=reality_registry,
            )
            res = cascade.render(
                req.prompt,
                module_id=req.module_id,
                preset=req.preset,
                gax=req.gax,
                qdrant_atom_ids=req.qdrant_atom_ids or None,
                loras=lora_objs,
                preferred_path=req.preferred_path,
                allow_fallback=req.allow_fallback,
                width=req.width,
                height=req.height,
                quality=req.quality,
                strength=req.strength,
                overlay_title=req.overlay_title,
                preserve_text=req.preserve_text,
            )
            return {
                "rgb_png_b64": _png_b64(res.rgba, "RGBA"),
                "path_used": res.path_used,
                "fallback_chain": [s.model_dump() for s in res.fallback_chain],
                "total_ms": res.total_ms,
                "quality": res.quality,
                "module_id": res.module_id,
                "refined_used": res.refined_used,
                "refiner_provider": res.refiner_provider,
                "loras_applied": res.loras_applied,
                "warnings": res.warnings[:8],
            }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=sanitize_error_message(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"reality render failed: {sanitize_error_message(exc)}") from exc

    return app
