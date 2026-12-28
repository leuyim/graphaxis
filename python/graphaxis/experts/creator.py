"""create-expert: generate a training-free `.gpack` Expert Pack from reference images."""

from __future__ import annotations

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

    for idx, p in enumerate(image_paths):
        ip = Path(p)
        arr = np.asarray(Image.open(ip).convert("RGBA"))
        info = analyze_image(arr, n_regions=10)
        for hx in info.get("dominant_colors_hex", []):
            if hx not in palette_hints:
                palette_hints.append(hx)
        brightness_vals.append(float(info.get("mean_brightness", 0.5)))
        symmetry_vals.append(float(info.get("symmetry_x_score", 0.5)))

        dec = image_to_graph(arr, mode=mode, n_primitives=n_primitives, width=512, height=512, verify=True, device=device)
        ex_id = ip.stem.lower().replace(" ", "_") or f"ref_{idx:02d}"
        ex_file = f"exemplars/{ex_id}.gax"
        (root / ex_file).write_text(scene_to_gax(dec.scene), encoding="utf-8")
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
