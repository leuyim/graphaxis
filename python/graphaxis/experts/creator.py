"""create-expert: generate a training-free `.gpack` Expert Pack from reference images."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional

import numpy as np
import yaml
from PIL import Image

from ..img2graph.decomposer import image_to_graph
from ..ir.parser import scene_to_gax
from ..memory.qdrant_store import GraphMemoryStore
from ..understand.analyzer import analyze_image
from .loader import LoadedExpert, load_expert_dir

_EXPERT_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$")
_EX_ID_SANITIZE_RE = re.compile(r"[^a-z0-9_-]+")


def create_expert_from_images(
    expert_id: str,
    name: str,
    image_paths: list[str | Path],
    out_dir: str | Path,
    *,
    mode: str = "hybrid",
    n_primitives: int = 40,
    description: str = "",
    preset: str = "cinematic_3d",
    device: str = "auto",
    memory_store: Optional[GraphMemoryStore] = None,
) -> LoadedExpert:
    """Build a `.gpack` from reference images via img2graph + deterministic palette/symmetry analysis."""
    if not _EXPERT_ID_RE.match(expert_id or ""):
        raise ValueError(f"Invalid expert_id '{expert_id}': must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$.")
    if not image_paths:
        raise ValueError("Provide at least one reference image path.")

    root = Path(out_dir).resolve()
    ex_dir = root / "exemplars"
    mac_dir = root / "macros"
    ex_dir.mkdir(parents=True, exist_ok=True)
    mac_dir.mkdir(parents=True, exist_ok=True)

    palette_hints: list[str] = []
    brightness_vals: list[float] = []
    symmetry_vals: list[float] = []
    exemplar_refs: list[dict[str, object]] = []
    used_ex_ids: set[str] = set()

    for idx, p in enumerate(image_paths):
        ip = Path(p)
        with Image.open(ip) as im:
            if im.width > 4096 or im.height > 4096:
                raise ValueError(f"Reference image '{ip.name}' exceeds 4096x4096 limit.")
            arr = np.asarray(im.convert("RGBA"), dtype=np.uint8).copy()
        info = analyze_image(arr, n_regions=10)
        for hx in info.get("dominant_colors_hex", []):
            if hx not in palette_hints:
                palette_hints.append(hx)
        brightness_vals.append(float(info.get("mean_brightness", 0.5)))
        symmetry_vals.append(float(info.get("symmetry_x_score", 0.5)))

        dec = image_to_graph(arr, mode=mode, n_primitives=n_primitives, width=512, height=512, verify=True, device=device)
        raw_stem = _EX_ID_SANITIZE_RE.sub("_", ip.stem.lower()).strip("_-")
        ex_id = (raw_stem[:48] if raw_stem else f"ref_{idx:02d}")
        if ex_id in used_ex_ids:
            ex_id = f"{ex_id}_{idx:02d}"
        used_ex_ids.add(ex_id)
        ex_file = f"exemplars/{ex_id}.gax"
        ex_path = (root / ex_file).resolve()
        if not ex_path.is_relative_to(ex_dir.resolve()):
            raise ValueError(f"Sanitized exemplar path escapes directory: {ex_file}")
        ex_path.write_text(scene_to_gax(dec.scene), encoding="utf-8")
        exemplar_refs.append({"id": ex_id, "file": ex_file, "tags": [expert_id, mode]})

        if memory_store is not None:
            memory_store.index_scene(
                dec.scene,
                point_id=f"{expert_id}:{ex_id}",
                prompt=f"{name} {description} {ex_id}",
                tags=[expert_id, mode, ex_id],
                expert_id=expert_id,
                verified=True,
                rgba=dec.preview_rgba,
            )

    mean_bright = sum(brightness_vals) / len(brightness_vals)
    mean_sym = sum(symmetry_vals) / len(symmetry_vals)
    ambient = round(max(0.18, min(0.55, 0.22 + mean_bright * 0.35)), 3)

    directives = [
        f"Match the visual palette and tonal mood of '{name}' (mean brightness ~{mean_bright:.2f}).",
        "Anchor key subjects in centered Cartesian coordinates [-1, 1] with balanced framing.",
    ]
    if mean_sym >= 0.78:
        directives.append("Favor bilateral X symmetry around x=0 (mirror_x=true where appropriate).")

    manifest = {
        "id": expert_id,
        "version": "1.0.0",
        "name": name,
        "description": description or f"Auto-extracted Expert Pack generated from {len(image_paths)} reference image(s).",
        "license": "MIT",
        "style_dna": {
            "preset": preset,
            "palette_hints": palette_hints[:8],
            "ambient": ambient,
            "grain": 0.012,
            "vignette": 0.16,
            "bloom": 0.35,
        },
        "directives": directives,
        "verification": {
            "min_contrast_ratio": 3.5,
            "min_entropy": 0.6,
            "max_occluded_ratio": 0.35,
        },
        "macros": [],
        "exemplars": exemplar_refs,
    }
    (root / "expert.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    return load_expert_dir(root)


def create_expert_from_svgs(
    expert_id: str,
    name: str,
    svg_paths: list[str | Path],
    out_dir: str | Path,
    *,
    description: str = "",
    preset: str = "swiss_vector",
    device: str = "auto",
    memory_store: Optional[GraphMemoryStore] = None,
) -> LoadedExpert:
    """Build a `.gpack` Expert Pack (exemplars + reusable macros) directly from SVG files."""
    if not _EXPERT_ID_RE.match(expert_id or ""):
        raise ValueError(f"Invalid expert_id '{expert_id}': must match ^[a-zA-Z0-9][a-zA-Z0-9_-]{{0,63}}$.")
    if not svg_paths:
        raise ValueError("Provide at least one SVG file path.")

    from ..engine.svg_import import import_svg_file, svg_to_macro_gax

    root = Path(out_dir).resolve()
    ex_dir = root / "exemplars"
    mac_dir = root / "macros"
    ex_dir.mkdir(parents=True, exist_ok=True)
    mac_dir.mkdir(parents=True, exist_ok=True)

    palette_hints: list[str] = []
    exemplar_refs: list[dict[str, object]] = []
    macro_refs: list[dict[str, object]] = []
    used_ids: set[str] = set()

    for idx, p in enumerate(svg_paths):
        sp = Path(p)
        imp = import_svg_file(sp, width=512, height=512)
        for n in imp.scene.nodes:
            if n.fill and n.fill.startswith("#") and n.fill not in palette_hints:
                palette_hints.append(n.fill)

        raw_stem = _EX_ID_SANITIZE_RE.sub("_", sp.stem.lower()).strip("_-")
        item_id = raw_stem[:48] if raw_stem else f"svg_{idx:02d}"
        if item_id in used_ids:
            item_id = f"{item_id}_{idx:02d}"
        used_ids.add(item_id)

        ex_file = f"exemplars/{item_id}.gax"
        ex_path = (root / ex_file).resolve()
        if not ex_path.is_relative_to(ex_dir.resolve()):
            raise ValueError(f"Sanitized exemplar path escapes directory: {ex_file}")
        ex_path.write_text(imp.gax, encoding="utf-8")
        exemplar_refs.append({"id": item_id, "file": ex_file, "tags": [expert_id, "svg", item_id]})

        mac_file = f"macros/{item_id}.gax"
        mac_path = (root / mac_file).resolve()
        if not mac_path.is_relative_to(mac_dir.resolve()):
            raise ValueError(f"Sanitized macro path escapes directory: {mac_file}")
        mac_txt = svg_to_macro_gax(sp.read_text(encoding="utf-8"), prefix=item_id)
        mac_path.write_text(mac_txt, encoding="utf-8")
        macro_refs.append({"name": item_id, "file": mac_file, "description": f"Imported SVG icon '{item_id}'"})

        if memory_store is not None:
            memory_store.index_scene(
                imp.scene,
                point_id=f"{expert_id}:{item_id}",
                prompt=f"{name} {description} svg icon {item_id}",
                tags=[expert_id, "svg", item_id],
                expert_id=expert_id,
                verified=True,
            )

    manifest = {
        "id": expert_id,
        "version": "1.0.0",
        "name": name,
        "description": description or f"Vector Expert Pack imported from {len(svg_paths)} SVG file(s).",
        "license": "MIT",
        "style_dna": {
            "preset": preset,
            "palette_hints": palette_hints[:8],
            "ambient": 0.45,
            "grain": 0.0,
            "vignette": 0.0,
            "bloom": 0.0,
        },
        "directives": [
            f"Reuse imported SVG vector macros from '{name}' for crisp icons and diagrams.",
            "Keep centered Cartesian framing within [-1, 1] with high contrast.",
        ],
        "verification": {
            "min_contrast_ratio": 3.5,
            "min_entropy": 0.3,
            "max_occluded_ratio": 0.4,
        },
        "macros": macro_refs,
        "exemplars": exemplar_refs,
    }
    (root / "expert.yaml").write_text(yaml.safe_dump(manifest, sort_keys=False), encoding="utf-8")
    _ = device
    return load_expert_dir(root)
