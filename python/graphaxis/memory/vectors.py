"""Pure-Rust mathematical embeddings, 3D-aware structural descriptors, 1-bit Binary Quantization,
Rayon cosine search, and optional RemoteEmbedder (OpenAI/Ollama) for Visual Graph-RAG.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
from typing import Any, Optional

import numpy as np

from ..engine.numpy_backend import parse_color_rgba
from ..img2graph.metrics import rgb_to_oklch_array
from ..ir.schema import SceneGraph

STRUCTURAL_DIM = 32
SEMANTIC_DIM = 64
HIGH_RES_STRUCTURAL_DIM = 64
HIGH_RES_SEMANTIC_DIM = 256

try:
    from .. import _native as _native_mod  # type: ignore[attr-defined]
except Exception:
    _native_mod = None

_PRIMITIVE_2D_ORDER = [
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

# Map 3D & extended vector primitives into the 13 core geometry family slots for 32-dim compat
_PRIMITIVE_32_FAMILY_MAP: dict[str, int] = {
    "bg_grad": 0,
    "sdf_circle": 1,
    "sdf3d_sphere": 1,
    "sdf_box": 2,
    "sdf3d_box": 2,
    "sdf_rbox": 3,
    "sdf3d_round_box": 3,
    "sdf_capsule": 4,
    "sdf3d_capsule": 4,
    "sdf3d_cylinder": 4,
    "sdf_ellipse": 5,
    "sdf3d_ellipsoid": 5,
    "sdf_star": 6,
    "sdf3d_torus": 6,
    "ring": 6,
    "sdf_polygon": 7,
    "sdf3d_cone": 7,
    "sdf3d_plane": 0,
    "bezier": 8,
    "arc": 8,
    "gaussian2d": 9,
    "fbm_ridge": 10,
    "noise_field": 11,
    "text": 12,
}

_PRIMITIVE_FULL_ORDER = [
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
    "ring",
    "arc",
    "sdf3d_sphere",
    "sdf3d_box",
    "sdf3d_torus",
    "sdf3d_capsule",
    "sdf3d_cylinder",
    "sdf3d_plane",
    "sdf3d_cone",
]

# Bilingual EN/ES fallback concept map (used only if Rust native extension is unavailable)
_CONCEPT_MAP: dict[str, str] = {
    "atardecer": "sunset", "sunset": "sunset", "amanecer": "sunset", "sunrise": "sunset",
    "sol": "sun", "sun": "sun", "cielo": "sky", "sky": "sky",
    "montana": "mountain", "montanas": "mountain", "mountain": "mountain", "mountains": "mountain",
    "paisaje": "landscape", "landscape": "landscape",
    "agua": "water", "water": "water", "reflejo": "reflection", "reflection": "reflection",
    "nubes": "cloud", "clouds": "cloud", "ciberpunk": "cyber", "cyberpunk": "cyber", "neon": "neon",
    "cartel": "poster", "poster": "poster", "anuncio": "marketing", "marketing": "marketing",
    "banner": "poster", "tarjeta": "card", "card": "card", "boton": "cta", "button": "cta", "cta": "cta",
    "titulo": "text_ui", "ui": "ui", "logo": "logo", "marca": "marketing", "lanzamiento": "launch",
    "diagrama": "diagram", "diagram": "diagram", "arquitectura": "architecture", "architecture": "architecture",
    "pipeline": "pipeline", "flujo": "pipeline", "flow": "pipeline", "sistema": "architecture", "system": "architecture",
    "pixel": "pixel", "sprite": "sprite", "robot": "robot", "mascota": "sprite", "icono": "icon", "icon": "icon",
    "simetrico": "symmetric", "symmetric": "symmetric",
    "escultura": "sculpture", "sculpture": "sculpture", "3d": "3d", "sdf": "sdf", "csg": "csg",
    "metalico": "metallic", "metallic": "metallic", "esfera": "orb", "orb": "orb",
    "futbol": "soccer", "soccer": "soccer", "balon": "ball", "ball": "ball",
    "cesped": "grass", "grass": "grass", "rojo": "red", "red": "red",
    "foto": "photo", "photo": "photo", "imagen": "photo", "image": "photo",
    "editar": "edit", "edit": "edit", "recolor": "recolor", "recolorear": "recolor", "color": "recolor",
    "bokeh": "bokeh", "fondo": "background", "background": "background",
}

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def fold_text_ascii(text: str) -> str:
    """Fold Unicode accents/diacritics into lowercase ASCII."""
    norm = unicodedata.normalize("NFKD", str(text or ""))
    return "".join(ch for ch in norm if not unicodedata.combining(ch)).lower()


def tokenize_folded(text: str) -> list[str]:
    return _TOKEN_RE.findall(fold_text_ascii(text))


def _l2_normalize(vec: np.ndarray) -> list[float]:
    norm = float(np.linalg.norm(vec))
    if norm <= 1e-8 or not math.isfinite(norm):
        out = np.zeros_like(vec, dtype=np.float32)
        if out.size > 0:
            out[0] = 1.0
        return [float(x) for x in out]
    return [round(float(v / norm), 6) for v in vec]


def _is_3d_scene(scene: SceneGraph) -> bool:
    if str(getattr(scene.meta, "mode", "") or "").lower() == "3d":
        return True
    return any(n.type.startswith("sdf3d_") for n in scene.nodes)


def compute_structural_vector(
    scene: SceneGraph,
    rgba: Optional[np.ndarray] = None,
    dim: int = STRUCTURAL_DIM,
) -> list[float]:
    """Compute a 32-dim (default) or 64-dim L2-normalized descriptor for 2D & 3D SceneGraphs."""
    d = max(STRUCTURAL_DIM, int(dim))
    v = np.zeros(d, dtype=np.float32)
    n_total = max(len(scene.nodes), 1)
    is_3d = _is_3d_scene(scene)

    # [0..12] Geometry family histogram (supports BOTH 2D and 3D primitives!)
    for n in scene.nodes:
        fam = _PRIMITIVE_32_FAMILY_MAP.get(n.type)
        if fam is not None:
            v[fam] += 1.0
    v[:13] /= n_total

    # [13..17] Material & lighting richness (5 dims)
    mats = scene.materials
    if mats:
        v[13] = float(np.mean([m.roughness for m in mats]))
        v[14] = float(np.mean([m.metallic for m in mats]))
        v[15] = float(np.mean([m.elevation for m in mats]))
        v[16] = min(1.0, float(np.mean([m.emissive for m in mats])))
    v[17] = min(1.0, len(scene.lights) / 4.0)

    # [18..23] Spatial Cartesian statistics (6 dims; encodes 3D mode into slot 23 boost)
    txs = np.array([n.transform.tx for n in scene.nodes], dtype=np.float32) if scene.nodes else np.zeros(1)
    tys = np.array([n.transform.ty for n in scene.nodes], dtype=np.float32) if scene.nodes else np.zeros(1)
    v[18] = float(np.mean(txs)) * 0.5
    v[19] = float(np.mean(tys)) * 0.5
    v[20] = min(1.0, float(np.std(txs)))
    v[21] = min(1.0, float(np.std(tys)))
    has_mirror = any(bool(n.csg and n.csg.mirror_x) for n in scene.nodes)
    has_csg = any(bool(n.csg and n.csg.op not in ("", "none")) for n in scene.nodes)
    v[22] = 1.0 if has_mirror else 0.0
    v[23] = 1.0 if (has_csg or is_3d) else 0.0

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

    # Extended high-res structural block [32..63] when dim >= 64
    if d >= HIGH_RES_STRUCTURAL_DIM:
        # [32..53] Fine-grained 2D+3D primitive counts (22 dims)
        for n in scene.nodes:
            if n.type in _PRIMITIVE_FULL_ORDER:
                v[32 + _PRIMITIVE_FULL_ORDER.index(n.type)] += 1.0
        v[32:54] /= n_total
        # [54] Explicit 3D mode indicator
        v[54] = 1.0 if is_3d else 0.0
        # [55..58] 2x2 Cartesian quadrant occupancy (NW, NE, SW, SE)
        for n in scene.nodes:
            qi = (0 if n.transform.ty >= 0 else 2) + (0 if n.transform.tx < 0 else 1)
            v[55 + qi] += 1.0
        v[55:59] /= n_total
        # [59..60] CSG op ratio & parent/hierarchy depth ratio
        csg_count = sum(1 for n in scene.nodes if n.csg and n.csg.op not in ("", "none"))
        v[59] = csg_count / n_total
        has_group = sum(1 for n in scene.nodes if getattr(n, "parent", None))
        v[60] = has_group / n_total
        # [61..63] Scale & Z dispersion + emissive/glass richness
        zs = np.array([n.z for n in scene.nodes], dtype=np.float32) if scene.nodes else np.zeros(1)
        v[61] = min(1.0, float(np.std(zs)) / 10.0)
        if mats:
            v[62] = min(1.0, float(np.max([m.emissive for m in mats])))
            v[63] = float(np.mean([1.0 - m.roughness for m in mats]))

    return _l2_normalize(v)


def _hash_slot(token: str, dim: int, salt: str = "") -> tuple[int, float]:
    digest = hashlib.blake2b(f"{salt}:{token}".encode("utf-8"), digest_size=8).digest()
    raw = int.from_bytes(digest, "little")
    idx = raw % dim
    sign = 1.0 if ((raw >> 32) & 1) == 0 else -1.0
    return idx, sign


def _compute_text_vector_py(text: str, dim: int = SEMANTIC_DIM) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    tokens = tokenize_folded(text)
    if not tokens:
        return _l2_normalize(v)
    for tok in tokens:
        concept = _CONCEPT_MAP.get(tok)
        if concept:
            idx, sign = _hash_slot(concept, dim, "concept")
            v[idx] += sign * 3.2
        idx, sign = _hash_slot(tok, dim, "tok")
        v[idx] += sign * 1.25
        if len(tok) >= 4:
            for i in range(len(tok) - 2):
                gi, gs = _hash_slot(tok[i : i + 3], dim, "tri")
                v[gi] += gs * 0.22
    return _l2_normalize(v)


def compute_text_vector(text: str, dim: int = SEMANTIC_DIM) -> list[float]:
    """Deterministic bilingual EN/ES mathematical embedding (pure Rust when available, 0 VRAM)."""
    d = max(16, min(2048, int(dim)))
    if _native_mod is not None and hasattr(_native_mod, "embed_text_native"):
        vec = _native_mod.embed_text_native(str(text or ""), d)
        return [round(float(x), 6) for x in vec]
    return _compute_text_vector_py(text, d)


def compute_text_vectors_batch(texts: list[str], dim: int = SEMANTIC_DIM) -> np.ndarray:
    """Batch-embed texts into a contiguous `(N, dim)` float32 matrix using Rayon in Rust."""
    d = max(16, min(2048, int(dim)))
    if not texts:
        return np.zeros((0, d), dtype=np.float32)
    str_texts = [str(t or "") for t in texts]
    if _native_mod is not None and hasattr(_native_mod, "embed_texts_batch_native"):
        raw = _native_mod.embed_texts_batch_native(str_texts, d)
        return np.frombuffer(raw, dtype=np.float32).reshape(len(str_texts), d).copy()
    rows = [_compute_text_vector_py(t, d) for t in str_texts]
    return np.asarray(rows, dtype=np.float32)


def binary_quantize_vectors(matrix: np.ndarray) -> tuple[np.ndarray, int]:
    """Sign-pack a `(N, dim)` float32 matrix into 1-bit `uint64` words (32x compression)."""
    mat = np.ascontiguousarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] == 0:
        return np.zeros((0, 1), dtype=np.uint64), 1
    n, d = mat.shape
    if _native_mod is not None and hasattr(_native_mod, "binary_quantize_native"):
        raw, wpv = _native_mod.binary_quantize_native(mat.tobytes(), d)
        return np.frombuffer(raw, dtype=np.uint64).reshape(n, wpv).copy(), int(wpv)
    wpv = (d + 63) // 64
    out = np.zeros((n, wpv), dtype=np.uint64)
    for i in range(d):
        mask = (mat[:, i] >= 0.0).astype(np.uint64)
        out[:, i // 64] |= mask << np.uint64(i % 64)
    return out, wpv


def fast_cosine_search(
    query: np.ndarray | list[float],
    matrix: np.ndarray,
    *,
    top_k: int = 10,
    min_score: float = -1.0,
    use_bq_prefilter: bool = False,
    prefilter_factor: int = 16,
) -> list[tuple[int, float]]:
    """2-stage BQ+POPCNT -> exact f32 cosine top-K search (Rayon Rust with BLAS NumPy fallback)."""
    mat = np.ascontiguousarray(matrix, dtype=np.float32)
    if mat.ndim != 2 or mat.shape[0] == 0 or top_k <= 0:
        return []
    n, d = mat.shape
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    if q.shape[0] != d:
        raise ValueError(f"Query dim {q.shape[0]} does not match matrix dim {d}.")
    if _native_mod is not None and hasattr(_native_mod, "search_vectors_native"):
        hits = _native_mod.search_vectors_native(
            q.tolist(),
            mat.tobytes(),
            d,
            int(top_k),
            float(min_score),
            bool(use_bq_prefilter),
            int(prefilter_factor),
        )
        return [(int(i), float(s)) for i, s in hits]

    # NumPy BLAS fallback
    qn = float(np.linalg.norm(q))
    if qn <= 1e-8:
        return []
    qu = q / qn
    norms = np.linalg.norm(mat, axis=1)
    valid = norms > 1e-8
    scores = np.full(n, -2.0, dtype=np.float32)
    scores[valid] = (mat[valid] @ qu) / norms[valid]
    idxs = np.where(scores >= min_score)[0]
    if idxs.size == 0:
        return []
    order = idxs[np.argsort(-scores[idxs], kind="stable")][:top_k]
    return [(int(i), float(scores[i])) for i in order]


class RemoteEmbedder:
    """Optional pluggable OpenAI `/v1/embeddings` or Ollama `/api/embeddings` client.

    OWASP-hardened: enforces SSRF URL validation, strict timeout, L2 normalization,
    and graceful fallback to the pure-Rust zero-VRAM `compute_text_vector` embedder.
    """

    def __init__(
        self,
        url: str,
        *,
        model: str = "nomic-embed-text",
        api_key: Optional[str] = None,
        dim: int = SEMANTIC_DIM,
        timeout: float = 4.0,
        fallback_to_rust: bool = True,
    ) -> None:
        from ..llm.adapter import validate_service_url

        self.url = validate_service_url(url, env_flag="GRAPHAXIS_BLOCK_PRIVATE_URLS")
        self.model = str(model)
        self.api_key = api_key
        self.dim = max(16, min(2048, int(dim)))
        self.timeout = max(0.5, min(30.0, float(timeout)))
        self.fallback_to_rust = bool(fallback_to_rust)
        self.last_error: Optional[str] = None

    def _project_and_norm(self, raw_vec: list[float]) -> list[float]:
        arr = np.asarray(raw_vec, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            raise ValueError("Remote embedder returned empty vector.")
        if arr.size >= self.dim:
            arr = arr[: self.dim]  # Matryoshka-compatible prefix slice
        else:
            padded = np.zeros(self.dim, dtype=np.float32)
            padded[: arr.size] = arr
            arr = padded
        return _l2_normalize(arr)

    def __call__(self, text: str) -> list[float]:
        try:
            import httpx

            headers: dict[str, str] = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            is_ollama = "/api/embeddings" in self.url
            payload: dict[str, Any] = (
                {"model": self.model, "prompt": str(text or "")}
                if is_ollama
                else {"model": self.model, "input": str(text or "")}
            )
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.post(self.url, json=payload, headers=headers)
                resp.raise_for_status()
                body = resp.json()
            if is_ollama and isinstance(body.get("embedding"), list):
                self.last_error = None
                return self._project_and_norm(body["embedding"])
            data = body.get("data")
            if isinstance(data, list) and data and isinstance(data[0].get("embedding"), list):
                self.last_error = None
                return self._project_and_norm(data[0]["embedding"])
            raise ValueError("Unexpected embeddings response schema.")
        except Exception as exc:
            from ..llm.adapter import sanitize_error_message

            self.last_error = sanitize_error_message(exc)
            if self.fallback_to_rust:
                return compute_text_vector(text, self.dim)
            raise
