"""Qdrant Visual Atom Store for verified `gax_3d`, `gax_2d`, and `gs2d` reusable atoms.

Reuses GraphAxis's Qdrant SSRF guard, `verified=True` anti-poisoning gate, and
Server -> Embedded -> Stateless NumPy cosine fallback cascade.
"""

from __future__ import annotations

import hashlib
import os
import threading
import warnings as py_warnings
from pathlib import Path
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field, field_validator

import math
from .vectors import SEMANTIC_DIM, compute_text_vector, fast_cosine_search, tokenize_folded

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, FieldCondition, Filter, MatchValue, PointStruct, VectorParams

    _QDRANT_AVAILABLE = True
except ImportError:
    QdrantClient = None  # type: ignore[assignment,misc]
    _QDRANT_AVAILABLE = False

AtomKind = Literal["gax_3d", "gax_2d", "gs2d"]


def _stable_uuid_int(atom_id: str) -> int:
    digest = hashlib.blake2b(atom_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


def _tokenize(text: str) -> set[str]:
    return {t for t in tokenize_folded(text) if len(t) >= 2}


class VisualAtom(BaseModel):
    """Reusable verified visual asset stored in `VisualAtomStore`."""

    atom_id: str
    kind: AtomKind
    name: str
    description: str = ""
    tags: list[str] = Field(default_factory=list)
    gax: Optional[str] = None
    gs2d: Optional[dict[str, Any]] = None
    verified: bool = True
    source_expert: str = ""

    @field_validator("atom_id")
    @classmethod
    def _validate_atom_id(cls, v: str) -> str:
        s = (v or "").strip()
        if not s or len(s) > 256:
            raise ValueError("VisualAtom.atom_id must be 1..256 characters.")
        if ".." in s or "\\" in s or "\x00" in s or "\r" in s or "\n" in s:
            raise ValueError("VisualAtom.atom_id contains disallowed traversal or control characters.")
        return s


class VisualAtomStore:
    """Stores and retrieves verified `gax_3d`, `gax_2d`, and `gs2d` visual atoms."""

    def __init__(
        self,
        *,
        path: Optional[str | Path] = ":memory:",
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: str = "graphaxis_visual_atoms",
        max_atoms: int = 10_000,
        preload_builtins: bool = True,
    ) -> None:
        self.collection_name = collection_name
        self.max_atoms = max(1, int(max_atoms))
        self.backend_mode = "stateless"
        self.client: Any = None
        self._mem_atoms: dict[str, dict[str, Any]] = {}
        self._matrix_dirty = True
        self._mem_ids: list[str] = []
        self._mem_mat: Optional[np.ndarray] = None
        self._df_counts: dict[str, int] = {}
        self.init_warnings: list[str] = []
        self._lock = threading.RLock()

        remote_url = url or os.environ.get("GRAPHAXIS_QDRANT_URL")
        remote_key = api_key or os.environ.get("GRAPHAXIS_QDRANT_API_KEY")

        if remote_url:
            from ..llm.adapter import sanitize_error_message, validate_service_url

            try:
                safe_url = validate_service_url(remote_url, env_flag="GRAPHAXIS_BLOCK_PRIVATE_URLS")
                if _QDRANT_AVAILABLE:
                    cli = QdrantClient(url=safe_url, api_key=remote_key, timeout=3.0)
                    cli.get_collections()
                    self.client = cli
                    self.backend_mode = "qdrant-server"
                    self._ensure_collection()
                else:
                    msg = "qdrant-client not installed; remote Qdrant URL ignored."
                    self.init_warnings.append(msg)
                    py_warnings.warn(msg, RuntimeWarning, stacklevel=2)
            except Exception as exc:
                msg = f"Qdrant server rejected/unreachable ({sanitize_error_message(exc)}); falling back."
                self.init_warnings.append(msg)
                py_warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if self.client is None and _QDRANT_AVAILABLE and path is not None:
            try:
                if path == ":memory:":
                    cli = QdrantClient(":memory:")
                    self.backend_mode = "qdrant-memory"
                else:
                    p = Path(path)
                    p.mkdir(parents=True, exist_ok=True)
                    cli = QdrantClient(path=str(p))
                    self.backend_mode = "qdrant-embedded"
                self.client = cli
                self._ensure_collection()
            except Exception as exc:
                msg = f"Qdrant embedded init failed ({exc}); falling back to stateless memory."
                self.init_warnings.append(msg)
                py_warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if self.client is None and not _QDRANT_AVAILABLE:
            self.init_warnings.append("qdrant-client not installed; using stateless NumPy cosine store.")

        if preload_builtins:
            self._preload_builtin_atoms()

    def _ensure_collection(self) -> None:
        if self.client is None:
            return
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(size=SEMANTIC_DIM, distance=Distance.COSINE),
            )

    def _preload_builtin_atoms(self) -> None:
        from ..experts import ExpertRegistry

        try:
            reg = ExpertRegistry()
            for exp in reg.list_experts():
                exp_id = exp.manifest.id
                exemplar_meta = {
                    str(item.id): [str(t).lower() for t in (item.tags or [])]
                    for item in (exp.manifest.exemplars or [])
                }
                for ex_name, ex_gax in sorted(exp.exemplars.items()):
                    gax_low = ex_gax.lower()
                    is_3d = ("mode=3d" in gax_low) or ("mode 3d" in gax_low) or ("sdf3d_" in gax_low)
                    kind: AtomKind = "gax_3d" if is_3d else "gax_2d"
                    pretty_name = ex_name.replace("_", " ")
                    ex_tags = exemplar_meta.get(ex_name, [])
                    tags = list(dict.fromkeys([exp_id, kind, *ex_tags, *ex_name.lower().split("_")]))
                    desc = f"{pretty_name} from {exp.manifest.name} ({kind}). {exp.manifest.description}"
                    atom = VisualAtom(
                        atom_id=f"{exp_id}/{ex_name}",
                        kind=kind,
                        name=pretty_name,
                        description=desc.strip(),
                        tags=tags,
                        gax=ex_gax,
                        verified=True,
                        source_expert=exp_id,
                    )
                    self.upsert_atom(atom, verified=True)
        except Exception as exc:
            self.init_warnings.append(f"Failed preloading built-in visual atoms: {exc}")

    def _atom_search_text(self, atom: VisualAtom) -> str:
        return " ".join(
            [
                atom.atom_id.replace("/", " ").replace("_", " "),
                atom.name,
                atom.description,
                atom.kind.replace("_", " "),
                atom.source_expert.replace("_", " "),
                " ".join(atom.tags),
            ]
        )

    def upsert_atom(self, atom: VisualAtom, *, verified: bool = False) -> bool:
        """Anti-poisoning gate: only stores atoms explicitly marked verified=True."""
        if not verified or not atom.verified:
            return False
        if not atom.atom_id or not atom.atom_id.strip():
            raise ValueError("VisualAtom.atom_id must be non-empty.")
        if atom.kind not in ("gax_3d", "gax_2d", "gs2d"):
            raise ValueError(f"Unsupported VisualAtom.kind: {atom.kind!r}")
        if atom.gax is not None and len(atom.gax.encode("utf-8", errors="ignore")) > 524_288:
            raise ValueError("VisualAtom.gax exceeds 512 KiB limit.")
        if atom.gs2d is not None:
            import json as _json

            if len(_json.dumps(atom.gs2d).encode("utf-8", errors="ignore")) > 4 * 1024 * 1024:
                raise ValueError("VisualAtom.gs2d exceeds 4 MiB limit.")

        vec = compute_text_vector(self._atom_search_text(atom), SEMANTIC_DIM)
        payload = atom.model_dump()
        payload["verified"] = True
        payload["has_gax"] = bool(atom.gax)
        payload["has_gs2d"] = bool(atom.gs2d)

        with self._lock:
            if self.client is not None:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=[
                        PointStruct(
                            id=_stable_uuid_int(atom.atom_id),
                            vector=vec,
                            payload=payload,
                        )
                    ],
                )
            # Keep bounded mirror for fast exact get()/list_atoms() across backends
            if atom.atom_id not in self._mem_atoms and len(self._mem_atoms) >= self.max_atoms:
                oldest = next(iter(self._mem_atoms))
                self._mem_atoms.pop(oldest, None)
            toks = _tokenize(self._atom_search_text(atom))
            self._mem_atoms[atom.atom_id] = {
                "vec": np.asarray(vec, dtype=np.float32),
                "payload": payload,
                "tokens": toks,
            }
            self._matrix_dirty = True
            return True

    def get(self, atom_id: str) -> Optional[VisualAtom]:
        key = str(atom_id).strip()
        if not key:
            return None
        with self._lock:
            entry = self._mem_atoms.get(key)
            if entry is not None:
                pl = entry["payload"]
                return VisualAtom(
                    atom_id=pl["atom_id"],
                    kind=pl["kind"],
                    name=pl["name"],
                    description=pl.get("description", ""),
                    tags=list(pl.get("tags", [])),
                    gax=pl.get("gax"),
                    gs2d=pl.get("gs2d"),
                    verified=bool(pl.get("verified", True)),
                    source_expert=pl.get("source_expert", ""),
                )
            if self.client is not None:
                pts = self.client.retrieve(
                    collection_name=self.collection_name,
                    ids=[_stable_uuid_int(key)],
                    with_payload=True,
                )
                if pts:
                    pl = dict(pts[0].payload or {})
                    return VisualAtom(
                        atom_id=pl["atom_id"],
                        kind=pl["kind"],
                        name=pl["name"],
                        description=pl.get("description", ""),
                        tags=list(pl.get("tags", [])),
                        gax=pl.get("gax"),
                        gs2d=pl.get("gs2d"),
                        verified=bool(pl.get("verified", True)),
                        source_expert=pl.get("source_expert", ""),
                    )
            return None

    def list_atoms(self, *, kind: Optional[str] = None) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for entry in self._mem_atoms.values():
                pl = entry["payload"]
                if kind and pl.get("kind") != kind:
                    continue
                out.append(
                    {
                        "atom_id": pl["atom_id"],
                        "kind": pl["kind"],
                        "name": pl["name"],
                        "description": pl.get("description", ""),
                        "tags": list(pl.get("tags", [])),
                        "source_expert": pl.get("source_expert", ""),
                        "has_gax": bool(pl.get("has_gax", False)),
                        "has_gs2d": bool(pl.get("has_gs2d", False)),
                    }
                )
            out.sort(key=lambda d: d["atom_id"])
            return out

    def _rebuild_index_locked(self) -> None:
        self._mem_ids = list(self._mem_atoms.keys())
        if self._mem_ids:
            self._mem_mat = np.stack([self._mem_atoms[aid]["vec"] for aid in self._mem_ids], axis=0)
        else:
            self._mem_mat = np.zeros((0, SEMANTIC_DIM), dtype=np.float32)
        df: dict[str, int] = {}
        for aid in self._mem_ids:
            for tok in self._mem_atoms[aid]["tokens"]:
                df[tok] = df.get(tok, 0) + 1
        self._df_counts = df
        self._matrix_dirty = False

    def search(
        self,
        query: str,
        *,
        kind: Optional[str] = None,
        limit: int = 5,
        min_score: float = 0.05,
    ) -> list[dict[str, Any]]:
        """Hybrid Rust BQ+POPCNT vector cosine + IDF-weighted lexical overlap + RRF ranking."""
        q_txt = str(query or "").strip()
        if not q_txt:
            return self.list_atoms(kind=kind)[: max(1, int(limit))]

        q_tokens = _tokenize(q_txt)
        if not q_tokens:
            return []

        q_vec = np.asarray(compute_text_vector(q_txt, SEMANTIC_DIM), dtype=np.float32)
        lim = max(1, min(50, int(limit)))

        scored: list[dict[str, Any]] = []
        with self._lock:
            if self._matrix_dirty or self._mem_mat is None:
                self._rebuild_index_locked()

            q_scores: dict[str, float] = {}
            if self.client is not None:
                qf = Filter(must=[FieldCondition(key="kind", match=MatchValue(value=kind))]) if kind else None
                resp = self.client.query_points(
                    collection_name=self.collection_name,
                    query=q_vec.tolist(),
                    limit=min(64, max(lim * 4, 20)),
                    query_filter=qf,
                )
                for pt in resp.points:
                    pl = dict(pt.payload or {})
                    pid = str(pl.get("atom_id", ""))
                    if pid:
                        q_scores[pid] = float(pt.score)
            elif self._mem_mat is not None and self._mem_mat.shape[0] > 0:
                hits = fast_cosine_search(
                    q_vec,
                    self._mem_mat,
                    top_k=self._mem_mat.shape[0] if kind else min(128, max(lim * 8, 32)),
                    min_score=-1.0,
                    use_bq_prefilter=False,
                )
                for ridx, sc in hits:
                    q_scores[self._mem_ids[ridx]] = float(sc)

            n_docs = max(len(self._mem_ids), 1)
            q_idf = {
                tok: math.log(1.0 + (n_docs - self._df_counts.get(tok, 0) + 0.5) / (self._df_counts.get(tok, 0) + 0.5))
                for tok in q_tokens
            }
            q_idf_sum = max(sum(q_idf.values()), 1e-6)

            for aid, entry in self._mem_atoms.items():
                pl = entry["payload"]
                if kind and pl.get("kind") != kind:
                    continue
                vec_sim = q_scores.get(aid, 0.0)
                overlap_toks = q_tokens & entry["tokens"]
                idf_overlap = sum(q_idf[t] for t in overlap_toks) / q_idf_sum
                # Combine semantic vector cosine with IDF-weighted lexical overlap
                score = max(0.0, vec_sim) * 0.50 + idf_overlap * 0.50
                if score >= min_score:
                    scored.append(
                        {
                            "atom_id": pl["atom_id"],
                            "kind": pl["kind"],
                            "name": pl["name"],
                            "description": pl.get("description", ""),
                            "tags": list(pl.get("tags", [])),
                            "source_expert": pl.get("source_expert", ""),
                            "has_gax": bool(pl.get("has_gax", False)),
                            "has_gs2d": bool(pl.get("has_gs2d", False)),
                            "score": round(score, 4),
                        }
                    )

        scored.sort(key=lambda d: (-d["score"], d["atom_id"]))
        return scored[:lim]

    def count(self) -> int:
        with self._lock:
            return len(self._mem_atoms)

    def register_2dgs_image(
        self,
        atom_id: str,
        rgba: np.ndarray,
        *,
        name: str,
        description: str = "",
        tags: Optional[list[str]] = None,
        n_gaussians: int = 1024,
        steps: int = 80,
        max_dim: int = 256,
        verified: bool = True,
    ) -> tuple[VisualAtom, Any]:
        """Fit an image into a compact 2DGS atom and store it in Qdrant Visual Atom Store."""
        from ..splat2d import fit_image_to_2dgs

        ga, _ = fit_image_to_2dgs(
            rgba,
            n_gaussians=n_gaussians,
            steps=steps,
            max_dim=max_dim,
            atom_id=atom_id,
            tags=tags,
        )
        va = VisualAtom(
            atom_id=atom_id,
            kind="gs2d",
            name=name,
            description=description,
            tags=list(tags or []),
            gs2d=ga.model_dump(),
            verified=verified,
        )
        self.upsert_atom(va, verified=verified)
        return va, ga

    def close(self) -> None:
        with self._lock:
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass
                self.client = None

    def __enter__(self) -> "VisualAtomStore":
        return self

    def __exit__(self, *_args: object) -> None:
        self.close()
