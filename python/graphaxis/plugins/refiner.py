"""Optional pluggable micro-refiner adapters & Hybrid Director pipeline (`Director -> Refiner -> Re-Stamp`).

GraphAxis core remains 100% zero-diffusion and 0 MB VRAM. When an optional distilled refiner
(e.g. SD-Turbo, SDXS, FLUX-Schnell/Klein via ComfyUI, A1111/Forge, OpenAI-compatible `/images/edits`,
or a custom Python callable) is configured, GraphAxis supplies exact mathematical guide channels
(`RGB + Depth + Normals + Masks`), refines micro-texture at low denoise, and re-stamps razor-sharp
text/UI layers on top.
"""

from __future__ import annotations

import base64
import io
import json
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Optional

import httpx
import numpy as np
from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel, Field, field_validator

from ..engine.router import GraphAxisEngine, RenderResult
from ..engine.text_overlay import composite_text_nodes
from ..ir.healer import heal_scene
from ..ir.schema import SceneGraph
from ..llm.adapter import sanitize_error_message, validate_service_url
from ..understand.verifier import DualVerifier, VerificationVerdict
from .contracts import PhotoRefinerPlugin

_MAX_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_IMAGE_DIM = 4096
RefinerProvider = Literal["none", "comfyui", "a1111", "openai-compatible", "custom"]


def _rgba_to_png_bytes(arr: np.ndarray, *, mode: str = "RGBA") -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr, mode=mode).save(buf, format="PNG")
    return buf.getvalue()


def _rgba_to_b64(arr: np.ndarray, *, mode: str = "RGBA") -> str:
    return base64.b64encode(_rgba_to_png_bytes(arr, mode=mode)).decode("ascii")


def _depth_to_u8(depth: np.ndarray) -> np.ndarray:
    return (np.clip(depth, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)


def _decode_png_rgba(raw: bytes, target_wh: tuple[int, int]) -> np.ndarray:
    if not raw or len(raw) > _MAX_IMAGE_BYTES:
        raise ValueError("Refiner image response is empty or exceeds 20 MiB limit.")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            if im.width < 1 or im.height < 1 or im.width > _MAX_IMAGE_DIM or im.height > _MAX_IMAGE_DIM:
                raise ValueError(f"Refiner returned out-of-bounds dimensions: {im.width}x{im.height}.")
            conv = im.convert("RGBA")
            if conv.size != target_wh:
                conv = conv.resize(target_wh, Image.Resampling.LANCZOS)
            return np.asarray(conv, dtype=np.uint8).copy()
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise ValueError("Refiner returned an invalid or unsupported image.") from exc


def _normalize_rgba(arr: np.ndarray, target_wh: tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 3 or a.shape[2] not in (3, 4):
        raise ValueError(f"Refiner output must be HxWx3 or HxWx4, got {a.shape}.")
    if a.dtype != np.uint8:
        a = np.clip(a, 0, 255).astype(np.uint8)
    if a.shape[2] == 3:
        alpha = np.full((a.shape[0], a.shape[1], 1), 255, dtype=np.uint8)
        a = np.concatenate([a, alpha], axis=2)
    tw, th = target_wh
    if a.shape[1] != tw or a.shape[0] != th:
        a = np.asarray(Image.fromarray(a, mode="RGBA").resize((tw, th), Image.Resampling.LANCZOS), dtype=np.uint8)
    return np.ascontiguousarray(a)


def _apply_edit_mask(base_rgba: np.ndarray, refined_rgba: np.ndarray, edit_mask: Optional[np.ndarray]) -> np.ndarray:
    if edit_mask is None:
        return refined_rgba
    m = np.asarray(edit_mask, dtype=bool)
    if m.shape != base_rgba.shape[:2]:
        m_img = Image.fromarray((m.astype(np.uint8) * 255), mode="L").resize(
            (base_rgba.shape[1], base_rgba.shape[0]),
            Image.Resampling.NEAREST,
        )
        m = np.asarray(m_img) > 127
    return np.where(m[..., None], refined_rgba, base_rgba).copy()


def _substitute_placeholders(obj: Any, mapping: dict[str, Any]) -> Any:
    if isinstance(obj, str):
        if obj in mapping:
            return mapping[obj]
        out = obj
        for k, v in mapping.items():
            if k in out:
                out = out.replace(k, str(v))
        return out
    if isinstance(obj, list):
        return [_substitute_placeholders(x, mapping) for x in obj]
    if isinstance(obj, dict):
        return {k: _substitute_placeholders(v, mapping) for k, v in obj.items()}
    return obj


class LoraAdapter(BaseModel):
    """Declarative LoRA adapter descriptor for FLUX / SDXL / ComfyUI / A1111 refiners."""

    name: str = Field(min_length=1, max_length=128)
    weight: float = Field(default=0.75, ge=-2.0, le=2.0)
    trigger: str = Field(default="", max_length=128)

    @field_validator("name")
    @classmethod
    def _validate_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("LoRA name cannot be empty.")
        if any(bad in s for bad in ("\r", "\n", "\x00", "<", ">", "..", "/", "\\")):
            raise ValueError("LoRA name contains disallowed characters.")
        return s

    @field_validator("trigger")
    @classmethod
    def _validate_trigger(cls, v: str) -> str:
        if any(bad in v for bad in ("\r", "\n", "\x00", "<", ">")):
            raise ValueError("LoRA trigger contains disallowed characters.")
        return v.strip()


def _apply_lora_prompt(
    prompt: str,
    loras: list[LoraAdapter],
    *,
    include_a1111_tags: bool,
) -> str:
    """Append deduplicated LoRA trigger phrases and optional A1111 `<lora:name:weight>` tags."""
    out = (prompt or "").strip()
    low = out.lower()
    extras: list[str] = []
    for lora in loras:
        trig = lora.trigger.strip()
        if trig and trig.lower() not in low:
            extras.append(trig)
            low += f" {trig.lower()}"
        if include_a1111_tags:
            tag = f"<lora:{lora.name}:{lora.weight:.2f}>"
            if tag.lower() not in low:
                extras.append(tag)
                low += f" {tag.lower()}"
    if not extras:
        return out
    return f"{out}, {', '.join(extras)}" if out else ", ".join(extras)


class RefinerConfig(BaseModel):
    """Configuration for optional lightweight distilled micro-texture refiners."""

    provider: RefinerProvider = "none"
    base_url: str = ""
    model: str = ""
    api_key: Optional[str] = None
    steps: int = Field(default=4, ge=1, le=20)
    strength: float = Field(default=0.42, ge=0.05, le=0.95)
    cfg_scale: float = Field(default=1.5, ge=0.5, le=12.0)
    timeout_s: float = Field(default=45.0, ge=1.0, le=180.0)
    use_depth_guide: bool = True
    use_normals_guide: bool = True
    seed: Optional[int] = 42
    comfy_workflow: Optional[dict[str, Any]] = None
    loras: list[LoraAdapter] = Field(default_factory=list, max_length=8)


class UniversalPhotoRefiner(PhotoRefinerPlugin):
    """Pluggable adapter supporting `none`, `comfyui`, `a1111`, `openai-compatible`, and `custom`."""

    def __init__(
        self,
        config: Optional[RefinerConfig] = None,
        *,
        custom_fn: Optional[Callable[..., np.ndarray]] = None,
    ) -> None:
        self.config = config or RefinerConfig()
        self.custom_fn = custom_fn
        if self.config.provider in ("comfyui", "a1111", "openai-compatible"):
            if not self.config.base_url.strip():
                raise ValueError(f"Refiner provider '{self.config.provider}' requires a non-empty 'base_url'.")
            self._validated_url = validate_service_url(
                self.config.base_url,
                env_flag="GRAPHAXIS_BLOCK_PRIVATE_URLS",
            )
        else:
            self._validated_url = ""

    def _headers(self) -> dict[str, str]:
        hdrs: dict[str, str] = {}
        if self.config.api_key:
            hdrs["Authorization"] = f"Bearer {self.config.api_key}"
        return hdrs

    def refine(
        self,
        prompt: str,
        *,
        rgba: np.ndarray,
        depth: np.ndarray,
        normals: np.ndarray,
        masks: np.ndarray,
        edit_mask: Optional[np.ndarray] = None,
        strength: Optional[float] = None,
    ) -> np.ndarray:
        base = _normalize_rgba(rgba, (int(rgba.shape[1]), int(rgba.shape[0])))
        tw, th = base.shape[1], base.shape[0]
        eff_strength = float(self.config.strength if strength is None else max(0.05, min(0.95, strength)))
        prov = self.config.provider

        if prov == "none":
            return base.copy()

        if prov == "custom":
            if self.custom_fn is None:
                raise ValueError("Refiner provider 'custom' requires 'custom_fn'.")
            enriched = _apply_lora_prompt(prompt, self.config.loras, include_a1111_tags=False)
            out = self.custom_fn(
                prompt=enriched,
                rgba=base,
                depth=depth,
                normals=normals,
                masks=masks,
                edit_mask=edit_mask,
                strength=eff_strength,
            )
            return _apply_edit_mask(base, _normalize_rgba(out, (tw, th)), edit_mask)

        # Re-validate URL at call time against DNS rebinding / SSRF
        safe_url = validate_service_url(self._validated_url, env_flag="GRAPHAXIS_BLOCK_PRIVATE_URLS")

        if prov == "a1111":
            refined = self._call_a1111(safe_url, prompt, base, depth, normals, edit_mask, eff_strength)
        elif prov == "openai-compatible":
            refined = self._call_openai_compat(safe_url, prompt, base, edit_mask, eff_strength)
        elif prov == "comfyui":
            refined = self._call_comfyui(safe_url, prompt, base, depth, normals, eff_strength)
        else:
            raise ValueError(f"Unsupported refiner provider '{prov}'.")

        return _apply_edit_mask(base, refined, edit_mask)

    def _call_a1111(
        self,
        base_url: str,
        prompt: str,
        rgba: np.ndarray,
        depth: np.ndarray,
        normals: np.ndarray,
        edit_mask: Optional[np.ndarray],
        strength: float,
    ) -> np.ndarray:
        w, h = rgba.shape[1], rgba.shape[0]
        full_prompt = _apply_lora_prompt(prompt, self.config.loras, include_a1111_tags=True)
        payload: dict[str, Any] = {
            "init_images": [_rgba_to_b64(rgba, mode="RGBA")],
            "prompt": full_prompt,
            "denoising_strength": strength,
            "steps": self.config.steps,
            "cfg_scale": self.config.cfg_scale,
            "width": w,
            "height": h,
            "seed": self.config.seed if self.config.seed is not None else -1,
        }
        if edit_mask is not None:
            m_u8 = (np.asarray(edit_mask, dtype=bool).astype(np.uint8) * 255)
            payload["mask"] = _rgba_to_b64(m_u8, mode="L")
        cn_args: list[dict[str, Any]] = []
        if self.config.use_depth_guide:
            cn_args.append(
                {
                    "enabled": True,
                    "input_image": _rgba_to_b64(_depth_to_u8(depth), mode="L"),
                    "module": "none",
                    "model": "depth",
                    "weight": 0.85,
                }
            )
        if self.config.use_normals_guide:
            cn_args.append(
                {
                    "enabled": True,
                    "input_image": _rgba_to_b64(normals, mode="RGB"),
                    "module": "none",
                    "model": "normal",
                    "weight": 0.65,
                }
            )
        if cn_args:
            payload["alwayson_scripts"] = {"controlnet": {"args": cn_args}}

        with httpx.Client(timeout=self.config.timeout_s, follow_redirects=False) as client:
            resp = client.post(f"{base_url}/sdapi/v1/img2img", json=payload, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        images = data.get("images") or []
        if not images or not isinstance(images[0], str):
            raise ValueError("A1111 refiner response missing 'images[0]'.")
        raw = base64.b64decode(images[0].split(",", 1)[-1])
        return _decode_png_rgba(raw, (w, h))

    def _call_openai_compat(
        self,
        base_url: str,
        prompt: str,
        rgba: np.ndarray,
        edit_mask: Optional[np.ndarray],
        strength: float,
    ) -> np.ndarray:
        w, h = rgba.shape[1], rgba.shape[0]
        endpoint = f"{base_url}/images/edits" if base_url.endswith("/v1") else f"{base_url}/v1/images/edits"
        files: dict[str, Any] = {
            "image": ("director.png", _rgba_to_png_bytes(rgba, mode="RGBA"), "image/png"),
        }
        if edit_mask is not None:
            m_u8 = (np.asarray(edit_mask, dtype=bool).astype(np.uint8) * 255)
            files["mask"] = ("mask.png", _rgba_to_png_bytes(m_u8, mode="L"), "image/png")
        full_prompt = _apply_lora_prompt(prompt, self.config.loras, include_a1111_tags=False)
        form_data: dict[str, Any] = {
            "prompt": full_prompt,
            "n": "1",
            "size": f"{w}x{h}",
            "response_format": "b64_json",
            "strength": str(round(strength, 3)),
            "steps": str(self.config.steps),
        }
        if self.config.model:
            form_data["model"] = self.config.model
        if self.config.loras:
            form_data["loras"] = json.dumps([la.model_dump() for la in self.config.loras])

        with httpx.Client(timeout=self.config.timeout_s, follow_redirects=False) as client:
            resp = client.post(endpoint, data=form_data, files=files, headers=self._headers())
            resp.raise_for_status()
            data = resp.json()
        items = data.get("data") or []
        if not items or not isinstance(items[0], dict):
            raise ValueError("OpenAI-compatible refiner response missing 'data[0]'.")
        b64 = items[0].get("b64_json")
        if not isinstance(b64, str) or not b64:
            raise ValueError("OpenAI-compatible refiner response missing 'b64_json'.")
        return _decode_png_rgba(base64.b64decode(b64), (w, h))

    def _call_comfyui(
        self,
        base_url: str,
        prompt: str,
        rgba: np.ndarray,
        depth: np.ndarray,
        normals: np.ndarray,
        strength: float,
    ) -> np.ndarray:
        w, h = rgba.shape[1], rgba.shape[0]
        with httpx.Client(timeout=self.config.timeout_s, follow_redirects=False) as client:
            def _upload(fname: str, png_bytes: bytes) -> str:
                r = client.post(
                    f"{base_url}/upload/image",
                    files={"image": (fname, png_bytes, "image/png")},
                    data={"overwrite": "true"},
                    headers=self._headers(),
                )
                r.raise_for_status()
                return str(r.json().get("name", fname))

            init_name = _upload("graphaxis_director.png", _rgba_to_png_bytes(rgba, mode="RGBA"))
            depth_name = _upload("graphaxis_depth.png", _rgba_to_png_bytes(_depth_to_u8(depth), mode="L")) if self.config.use_depth_guide else ""
            norm_name = _upload("graphaxis_normals.png", _rgba_to_png_bytes(normals, mode="RGB")) if self.config.use_normals_guide else ""

            seed_val = int(self.config.seed if self.config.seed is not None else 42)
            full_prompt = _apply_lora_prompt(prompt, self.config.loras, include_a1111_tags=False)
            if self.config.comfy_workflow:
                first_lora = self.config.loras[0] if self.config.loras else None
                mapping = {
                    "{{prompt}}": full_prompt,
                    "{{init_image}}": init_name,
                    "{{depth_image}}": depth_name,
                    "{{normals_image}}": norm_name,
                    "{{denoise}}": round(strength, 3),
                    "{{steps}}": int(self.config.steps),
                    "{{cfg}}": float(self.config.cfg_scale),
                    "{{seed}}": seed_val,
                    "{{LORAS_JSON}}": json.dumps([la.model_dump() for la in self.config.loras]),
                    "{{LORA_NAME}}": first_lora.name if first_lora else "",
                    "{{LORA_WEIGHT}}": round(first_lora.weight, 3) if first_lora else 0.0,
                }
                workflow = _substitute_placeholders(self.config.comfy_workflow, mapping)
            else:
                ckpt = self.config.model or "sd_xl_turbo_1.0_fp16.safetensors"
                workflow = {
                    "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ckpt}},
                    "2": {"class_type": "LoadImage", "inputs": {"image": init_name}},
                    "3": {"class_type": "VAEEncode", "inputs": {"pixels": ["2", 0], "vae": ["1", 2]}},
                    "4": {"class_type": "CLIPTextEncode", "inputs": {"text": full_prompt, "clip": ["1", 1]}},
                    "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "blurry, watermark, distorted text", "clip": ["1", 1]}},
                    "6": {
                        "class_type": "KSampler",
                        "inputs": {
                            "seed": seed_val,
                            "steps": int(self.config.steps),
                            "cfg": float(self.config.cfg_scale),
                            "sampler_name": "euler",
                            "scheduler": "simple",
                            "denoise": round(strength, 3),
                            "model": ["1", 0],
                            "positive": ["4", 0],
                            "negative": ["5", 0],
                            "latent_image": ["3", 0],
                        },
                    },
                    "7": {"class_type": "VAEDecode", "inputs": {"samples": ["6", 0], "vae": ["1", 2]}},
                    "8": {"class_type": "SaveImage", "inputs": {"filename_prefix": "graphaxis_refined", "images": ["7", 0]}},
                }

            q_resp = client.post(f"{base_url}/prompt", json={"prompt": workflow}, headers=self._headers())
            q_resp.raise_for_status()
            prompt_id = str(q_resp.json().get("prompt_id", "")).strip()
            if not prompt_id:
                raise ValueError("ComfyUI response missing 'prompt_id'.")

            deadline = time.monotonic() + self.config.timeout_s
            while time.monotonic() < deadline:
                h_resp = client.get(f"{base_url}/history/{prompt_id}", headers=self._headers())
                h_resp.raise_for_status()
                hist = h_resp.json().get(prompt_id, {})
                outputs = hist.get("outputs") or {}
                for node_out in outputs.values():
                    imgs = node_out.get("images") or []
                    if imgs:
                        meta = imgs[0]
                        v_resp = client.get(
                            f"{base_url}/view",
                            params={
                                "filename": meta.get("filename", ""),
                                "subfolder": meta.get("subfolder", ""),
                                "type": meta.get("type", "output"),
                            },
                            headers=self._headers(),
                        )
                        v_resp.raise_for_status()
                        return _decode_png_rgba(v_resp.content, (w, h))
                time.sleep(0.25)
            raise TimeoutError(f"ComfyUI refiner timed out after {self.config.timeout_s:.1f}s.")


@dataclass
class DirectorRefineResult:
    rgba: np.ndarray
    base_render: RenderResult
    refined_used: bool
    refiner_provider: str
    director_ms: float
    refine_ms: float
    restamp_ms: float
    verdict: VerificationVerdict
    warnings: list[str] = field(default_factory=list)


class HybridDirectorPipeline:
    """Three-stage pipeline: GraphAxis Director -> Optional Micro-Refiner -> Crisp Text Re-Stamp."""

    def __init__(
        self,
        engine: Optional[GraphAxisEngine] = None,
        refiner: Optional[PhotoRefinerPlugin] = None,
    ) -> None:
        self.engine = engine or GraphAxisEngine(device="cpu")
        self.refiner = refiner

    def run(
        self,
        scene_or_raw: SceneGraph | dict[str, Any] | str,
        prompt: str = "",
        *,
        width: Optional[int] = None,
        height: Optional[int] = None,
        refine: bool = True,
        strength: float = 0.42,
        preserve_text: bool = True,
        protected_node_ids: Optional[list[str]] = None,
        edit_mask: Optional[np.ndarray] = None,
        fallback_to_math: bool = True,
    ) -> DirectorRefineResult:
        full_scene, heal_warnings = heal_scene(scene_or_raw)
        warnings = list(heal_warnings)
        has_text = any(n.type == "text" and n.visible > 0.0 for n in full_scene.nodes)

        # Stage 1: Render base geometric/PBR director frame (without text when preserving crisp typography)
        t_dir = time.perf_counter()
        if preserve_text and has_text:
            base_dict = full_scene.model_dump()
            for nd in base_dict["nodes"]:
                if nd.get("type") == "text":
                    nd["visible"] = 0.0
            base_res = self.engine.render(base_dict, width=width, height=height)
        else:
            base_res = self.engine.render(full_scene, width=width, height=height)
        director_ms = round((time.perf_counter() - t_dir) * 1000.0, 2)

        working_rgba = base_res.rgba.copy()
        refined_used = False
        refiner_provider = "none"
        refine_ms = 0.0

        # Stage 2: Optional lightweight micro-refiner guided by RGB + Depth + Normals + Masks
        if refine and self.refiner is not None:
            ref_cfg = getattr(self.refiner, "config", None)
            refiner_provider = str(getattr(ref_cfg, "provider", type(self.refiner).__name__))
            if refiner_provider != "none":
                t_ref = time.perf_counter()
                try:
                    ref_prompt = (prompt or full_scene.meta.title or "high detail studio photography").strip()
                    working_rgba = self.refiner.refine(
                        ref_prompt,
                        rgba=base_res.rgba,
                        depth=base_res.depth,
                        normals=base_res.normals,
                        masks=base_res.masks,
                        edit_mask=edit_mask,
                        strength=strength,
                    )
                    working_rgba = _normalize_rgba(working_rgba, (base_res.width, base_res.height))
                    refined_used = True
                except Exception as exc:
                    msg = f"Refiner '{refiner_provider}' unavailable ({sanitize_error_message(exc)}); kept deterministic GraphAxis render."
                    if not fallback_to_math:
                        raise
                    warnings.append(msg)
                refine_ms = round((time.perf_counter() - t_ref) * 1000.0, 2)

        # Protect explicitly locked node masks bit-identically
        if protected_node_ids and refined_used:
            protected_set = set(protected_node_ids)
            protected_indices = {i + 1 for i, n in enumerate(base_res.scene.nodes) if n.id in protected_set}
            if protected_indices:
                lock_mask = np.isin(base_res.masks, list(protected_indices))
                working_rgba = np.where(lock_mask[..., None], base_res.rgba, working_rgba).copy()

        # Stage 3: Re-stamp razor-sharp text / UI nodes on top so typography is never distorted
        t_rs = time.perf_counter()
        final_depth = base_res.depth
        final_masks = base_res.masks
        if preserve_text and has_text:
            working_rgba, final_depth, final_masks, _ = composite_text_nodes(
                full_scene,
                working_rgba,
                base_res.depth,
                base_res.masks,
            )
        restamp_ms = round((time.perf_counter() - t_rs) * 1000.0, 2)

        final_res = RenderResult(
            width=base_res.width,
            height=base_res.height,
            rgba=working_rgba,
            depth=final_depth,
            normals=base_res.normals,
            masks=final_masks,
            scene=full_scene,
            audit=base_res.audit,
            svg=base_res.svg,
            warnings=warnings,
        )
        verdict = DualVerifier().verify(final_res)
        return DirectorRefineResult(
            rgba=working_rgba,
            base_render=final_res,
            refined_used=refined_used,
            refiner_provider=refiner_provider,
            director_ms=director_ms,
            refine_ms=refine_ms,
            restamp_ms=restamp_ms,
            verdict=verdict,
            warnings=warnings,
        )
