"""Modular Reality Module contract & OWASP-safe registry for GraphAxis v1.4.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Optional

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from ..mesh3d.renderer import MeshCamera, MeshMaterial
from ..plugins.refiner import LoraAdapter

_MAX_MANIFEST_BYTES = 512 * 1024
_MAX_MESH_FILE_BYTES = 16 * 1024 * 1024


def _validate_safe_id(val: str, label: str = "module_id") -> str:
    s = (val or "").strip()
    if not s:
        raise ValueError(f"{label} cannot be empty.")
    if len(s) > 128 or any(bad in s for bad in ("..", "/", "\\", "\x00", "\r", "\n")):
        raise ValueError(f"{label} '{s}' contains disallowed characters.")
    return s


def _safe_resolve_under(base_dir: Path, raw_rel: str) -> Path:
    if not raw_rel or "\x00" in raw_rel or "\r" in raw_rel or "\n" in raw_rel:
        raise ValueError("Invalid resource path in Reality Module manifest.")
    rel = Path(raw_rel)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Path traversal blocked in Reality Module manifest: '{raw_rel}'.")
    root = base_dir.resolve()
    target = (root / rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Manifest resource escapes module directory: '{raw_rel}'.") from exc
    return target


class RealityModule(BaseModel):
    """Composable plug-in module pairing 3D geometry, .gax fallback, Qdrant atoms, and LoRA hints."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    module_id: str
    name: str
    version: str = "1.0.0"
    category: str = "general"
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    verified: bool = True

    # Optional plug-in layers (combine freely)
    mesh_builder: Optional[Callable[..., bytes]] = Field(default=None, exclude=True)
    mesh_path: Optional[str] = None
    mesh_format: str = "glb"
    gax_scene: Optional[str] = None
    qdrant_atom_ids: list[str] = Field(default_factory=list)
    lora_adapters: list[LoraAdapter] = Field(default_factory=list, max_length=8)
    camera_presets: dict[str, MeshCamera] = Field(default_factory=dict)
    material_presets: dict[str, MeshMaterial] = Field(default_factory=dict)
    prompt_template: str = ""
    negative_prompt: str = "blurry, distorted geometry, deformed arches, watermark, lowres"

    @field_validator("module_id")
    @classmethod
    def _check_id(cls, v: str) -> str:
        return _validate_safe_id(v, "module_id")

    @field_validator("mesh_format")
    @classmethod
    def _check_fmt(cls, v: str) -> str:
        fmt = v.strip().lower().lstrip(".")
        if fmt not in ("obj", "glb", "gltf"):
            raise ValueError(f"Unsupported mesh_format '{v}'. Expected obj or glb.")
        return "glb" if fmt == "gltf" else fmt

    def has_mesh3d(self) -> bool:
        return self.mesh_builder is not None or bool(self.mesh_path)

    def load_mesh_bytes(self) -> Optional[tuple[bytes, str]]:
        if self.mesh_builder is not None:
            data = self.mesh_builder()
            if not data or len(data) > _MAX_MESH_FILE_BYTES:
                raise ValueError("RealityModule mesh_builder returned empty or oversized payload.")
            return bytes(data), self.mesh_format
        if self.mesh_path:
            p = Path(self.mesh_path)
            if not p.is_file():
                raise FileNotFoundError(f"RealityModule mesh file not found: {p.name}")
            if p.stat().st_size > _MAX_MESH_FILE_BYTES:
                raise ValueError("RealityModule mesh file exceeds 16 MiB limit.")
            return p.read_bytes(), self.mesh_format
        return None

    def resolve_prompt(self, preset: str, user_prompt: str = "") -> str:
        if user_prompt and user_prompt.strip():
            return user_prompt.strip()
        if self.prompt_template:
            try:
                return self.prompt_template.format(preset=preset.replace("_", " "))
            except (KeyError, ValueError):
                return self.prompt_template
        return self.name

    def summary(self) -> dict[str, Any]:
        presets = sorted(set(self.camera_presets.keys()) | set(self.material_presets.keys()))
        return {
            "module_id": self.module_id,
            "name": self.name,
            "version": self.version,
            "category": self.category,
            "description": self.description,
            "tags": list(self.tags),
            "verified": self.verified,
            "capabilities": {
                "has_mesh3d": self.has_mesh3d(),
                "has_gax": bool(self.gax_scene),
                "has_qdrant_atoms": bool(self.qdrant_atom_ids),
                "has_loras": bool(self.lora_adapters),
            },
            "presets": presets,
            "loras": [la.model_dump() for la in self.lora_adapters],
            "qdrant_atom_ids": list(self.qdrant_atom_ids),
        }


def _load_manifest_file(manifest_path: Path, root_dir: Path) -> RealityModule:
    if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise ValueError(f"Manifest exceeds {_MAX_MANIFEST_BYTES} bytes limit.")
    raw_text = manifest_path.read_text(encoding="utf-8")
    if manifest_path.suffix.lower() == ".json":
        data = json.loads(raw_text)
    else:
        data = yaml.safe_load(raw_text)
    if not isinstance(data, dict):
        raise ValueError("RealityModule manifest must be a JSON/YAML object.")

    # Resolve any referenced local assets safely inside root_dir
    if data.get("mesh_path"):
        resolved_mesh = _safe_resolve_under(root_dir, str(data["mesh_path"]))
        if resolved_mesh.is_file():
            data["mesh_path"] = str(resolved_mesh)
        else:
            raise FileNotFoundError(f"Mesh asset not found: {resolved_mesh.name}")

    if data.get("gax_path") and not data.get("gax_scene"):
        gax_file = _safe_resolve_under(root_dir, str(data.pop("gax_path")))
        if gax_file.stat().st_size > _MAX_MANIFEST_BYTES:
            raise ValueError("Referenced .gax file exceeds 512 KiB limit.")
        data["gax_scene"] = gax_file.read_text(encoding="utf-8")

    # Never allow manifests to inject Python callables
    data.pop("mesh_builder", None)
    return RealityModule.model_validate(data)


class RealityModuleRegistry:
    """Registry managing built-in and user-supplied Reality Modules."""

    def __init__(
        self,
        *,
        preload_builtins: bool = True,
        extra_dirs: Optional[list[str | Path]] = None,
    ) -> None:
        self._modules: dict[str, RealityModule] = {}
        if preload_builtins:
            from .arcos_queretaro import build_arcos_queretaro_module
            from .eiffel_tower import build_eiffel_tower_module

            self.register(build_arcos_queretaro_module())
            self.register(build_eiffel_tower_module())

        for d in extra_dirs or []:
            self.load_directory(d)

    def register(self, module: RealityModule) -> None:
        self._modules[module.module_id] = module

    def load_directory(self, directory: str | Path) -> list[str]:
        root = Path(directory)
        if not root.is_dir():
            return []
        loaded: list[str] = []
        resolved_root = root.resolve()
        for cand in sorted(resolved_root.rglob("*")):
            if cand.name not in ("module.yaml", "module.yml", "module.json"):
                continue
            try:
                cand_resolved = cand.resolve()
                cand_resolved.relative_to(resolved_root)
                mod = _load_manifest_file(cand_resolved, cand_resolved.parent)
                self.register(mod)
                loaded.append(mod.module_id)
            except Exception:
                continue
        return loaded

    def get(self, module_id: str) -> Optional[RealityModule]:
        key = _validate_safe_id(module_id, "module_id")
        return self._modules.get(key)

    def list_modules(self) -> list[RealityModule]:
        return [self._modules[k] for k in sorted(self._modules.keys())]

    def search(self, query: str) -> list[RealityModule]:
        q_tokens = {t.strip(".,:;!?()[]{}\"'").lower() for t in (query or "").split()}
        q_tokens.discard("")
        if not q_tokens:
            return self.list_modules()
        scored: list[tuple[int, RealityModule]] = []
        for mod in self._modules.values():
            hay = " ".join([mod.module_id, mod.name, mod.category, mod.description, *mod.tags]).lower()
            score = sum(1 for tok in q_tokens if tok in hay)
            if score > 0:
                scored.append((score, mod))
        scored.sort(key=lambda item: (-item[0], item[1].module_id))
        return [m for _, m in scored]
