"""Offline structural & bilingual EN/ES semantic vectorizers for Visual Graph-RAG."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Optional

import numpy as np

from ..engine.numpy_backend import parse_color_rgba
from ..img2graph.metrics import rgb_to_oklch_array
from ..ir.schema import SceneGraph

STRUCTURAL_DIM = 32
SEMANTIC_DIM = 64

_PRIMITIVE_ORDER = [
    "bg_grad",
    "sdf_circle",
    "sdf_box",
    "sdf_rbox",
    "sdf_capsule",
    "sdf_ellipse",
    "sdf_star",
    "sdf_polygon",
    "bezier",
    "gaussian2d",
    "fbm_ridge",
    "noise_field",
    "text",
]

# Bilingual EN/ES canonical concepts -> deterministic concept bucket indices
_CONCEPT_MAP: dict[str, str] = {
    # Landscape / sunset
    "atardecer": "sunset",
    "sunset": "sunset",
    "amanecer": "sunset",
    "sunrise": "sunset",
    "sol": "sun",
    "sun": "sun",
    "cielo": "sky",
    "sky": "sky",
    "montaña": "mountain",
    "montana": "mountain",
    "montañas": "mountain",
    "mountain": "mountain",
    "mountains": "mountain",
    "paisaje": "landscape",
    "landscape": "landscape",
    "agua": "water",
    "water": "water",
    "reflejo": "reflection",
    "reflection": "reflection",
    "nubes": "cloud",
    "clouds": "cloud",
    "ciberpunk": "cyber",
    "cyberpunk": "cyber",
    "cyber": "cyber",
    "neon": "cyber",
    # Marketing / UI / Poster
    "cartel": "poster",
    "poster": "poster",
    "anuncio": "marketing",
    "ad": "marketing",
    "ads": "marketing",
    "marketing": "marketing",
    "banner": "poster",
    "tarjeta": "card",
    "card": "card",
    "boton": "cta",
    "botón": "cta",
    "button": "cta",
    "cta": "cta",
    "titulo": "text_ui",
    "título": "text_ui",
    "ui": "text_ui",
    "logo": "logo",
    "marca": "marketing",
    "brand": "marketing",
    "lanzamiento": "marketing",
    "launch": "marketing",
    "vertical": "vertical",
    # Diagrams
    "diagrama": "diagram",
    "diagram": "diagram",
    "arquitectura": "architecture",
    "architecture": "architecture",
    "pipeline": "pipeline",
    "flujo": "pipeline",
    "flow": "pipeline",
    "sistema": "architecture",
    "system": "architecture",
    "nodos": "diagram",
    "nodes": "diagram",
    "tecnico": "diagram",
    "técnico": "diagram",
    # Pixel art / sprite
    "pixel": "pixel",
    "sprite": "sprite",
    "robot": "robot",
    "mascota": "sprite",
    "mascot": "sprite",
    "icono": "icon",
    "ícono": "icon",
    "icon": "icon",
    "simetrico": "symmetric",
    "simétrico": "symmetric",
    "symmetric": "symmetric",
    # 3D / SDF sculpture
    "escultura": "sculpture",
    "sculpture": "sculpture",
    "3d": "3d",
    "sdf": "sdf",
    "csg": "csg",
    "metalico": "metallic",
    "metálico": "metallic",
    "metallic": "metallic",
    "esfera": "orb",
    "orb": "orb",
    "orbita": "orb",
    # Photo editing
    "foto": "photo",
    "photo": "photo",
    "imagen": "photo",
    "image": "photo",
    "editar": "edit",
    "edit": "edit",
    "recolor": "recolor",
    "recolorear": "recolor",
    "color": "recolor",
    "bokeh": "bokeh",
    "fondo": "background",
    "background": "background",
    "badge": "badge",
    "etiqueta": "badge",
    "oferta": "badge",
    "promo": "marketing",
}

_TOKEN_RE = re.compile(r"[a-zA-ZáéíóúÁÉÍÓÚñÑ0-9_]+")


def _l2_normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8:
        vec = vec.copy()
        vec[0] = 1.0
        norm = 1.0
    return [round(float(v / norm), 6) for v in vec]


def compute_structural_vector(scene: SceneGraph, rgba: Optional[np.ndarray] = None) -> list[float]:
    """Compute a 32-dim L2-normalized offline mathematical descriptor of a SceneGraph."""
    v = np.zeros(STRUCTURAL_DIM, dtype=np.float32)
    n_total = max(len(scene.nodes), 1)

    # [0..12] Primitive type histogram (13 dims)
    for n in scene.nodes:
        if n.type in _PRIMITIVE_ORDER:
            v[_PRIMITIVE_ORDER.index(n.type)] += 1.0
    v[:13] /= n_total

    # [13..17] Material & lighting richness (5 dims)
    mats = scene.materials
    if mats:
        v[13] = float(np.mean([m.roughness for m in mats]))
        v[14] = float(np.mean([m.metallic for m in mats]))
        v[15] = float(np.mean([m.elevation for m in mats]))
        v[16] = min(1.0, float(np.mean([m.emissive for m in mats])))
    v[17] = min(1.0, len(scene.lights) / 4.0)

    # [18..23] Spatial Cartesian statistics (6 dims)
    txs = np.array([n.transform.tx for n in scene.nodes], dtype=np.float32) if scene.nodes else np.zeros(1)
    tys = np.array([n.transform.ty for n in scene.nodes], dtype=np.float32) if scene.nodes else np.zeros(1)
    v[18] = float(np.mean(txs)) * 0.5
    v[19] = float(np.mean(tys)) * 0.5
    v[20] = min(1.0, float(np.std(txs)))
    v[21] = min(1.0, float(np.std(tys)))
    has_mirror = any(bool(n.csg and n.csg.mirror_x) for n in scene.nodes)
    has_csg = any(bool(n.csg and n.csg.op not in ("", "none")) for n in scene.nodes)
    v[22] = 1.0 if has_mirror else 0.0
    v[23] = 1.0 if has_csg else 0.0

    # [24..29] OKLCH palette moments (6 dims)
    if rgba is not None and rgba.size > 0:
        sample = rgba[:: max(1, rgba.shape[0] // 32), :: max(1, rgba.shape[1] // 32), :3]
        ok = rgb_to_oklch_array(sample)
        v[24] = float(np.mean(ok[..., 0]))
        v[25] = float(np.std(ok[..., 0]))
        v[26] = float(np.mean(ok[..., 1])) * 2.5
        v[27] = float(np.mean(np.cos(np.radians(ok[..., 2]))))
        v[28] = float(np.mean(np.sin(np.radians(ok[..., 2]))))
        v[29] = min(1.0, float(np.mean(np.abs(sample - np.flip(sample, axis=1)))) / 128.0)
    else:
        colors = [parse_color_rgba(c, scene.palette, (0.5, 0.5, 0.5, 1.0))[:3] for c in scene.palette]
        if not colors:
            colors = [parse_color_rgba(n.fill, scene.palette, (0.5, 0.5, 0.5, 1.0))[:3] for n in scene.nodes if n.fill]
        if colors:
            ok = rgb_to_oklch_array(np.asarray(colors, dtype=np.float32)[None, ...])[0]
            v[24] = float(np.mean(ok[:, 0]))
            v[25] = float(np.std(ok[:, 0]))
            v[26] = float(np.mean(ok[:, 1])) * 2.5
            v[27] = float(np.mean(np.cos(np.radians(ok[:, 2]))))
            v[28] = float(np.mean(np.sin(np.radians(ok[:, 2]))))
        v[29] = float(scene.meta.ambient)

    # [30..31] Aspect ratio & log density (2 dims)
    aspect = scene.meta.width / max(scene.meta.height, 1)
    v[30] = math.tanh(math.log(max(aspect, 0.1)))
    v[31] = min(1.0, math.log1p(len(scene.nodes)) / math.log1p(128.0))
    return _l2_normalize(v)


def _hash_slot(token: str, dim: int, salt: str = "") -> tuple[int, float]:
    digest = hashlib.blake2b(f"{salt}:{token}".encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    idx = raw % dim
    sign = 1.0 if ((raw >> 32) & 1) == 0 else -1.0
    return idx, sign


def compute_text_vector(text: str, dim: int = SEMANTIC_DIM) -> list[float]:
    """Deterministic bilingual EN/ES semantic hashing vector (offline, zero neural weights)."""
    v = np.zeros(dim, dtype=np.float32)
    tokens = [t.lower() for t in _TOKEN_RE.findall(text or "")]
    if not tokens:
        return _l2_normalize(v)

    for tok in tokens:
        # Strong weight for canonical bilingual concepts
        concept = _CONCEPT_MAP.get(tok)
        if concept:
            idx, sign = _hash_slot(concept, dim, "concept")
            v[idx] += sign * 3.0
        # Exact token contribution
        idx, sign = _hash_slot(tok, dim, "tok")
        v[idx] += sign * 1.0
        # Character 3-grams for fuzzy matching across inflections
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                gi, gs = _hash_slot(tok[i : i + 3], dim, "tri")
                v[gi] += gs * 0.25

    return _l2_normalize(v)
