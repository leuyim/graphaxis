"""Qdrant Visual Graph-RAG store with Server -> Embedded -> Stateless fallback cascade."""

from __future__ import annotations

import hashlib
import os
import threading
import warnings as py_warnings
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..ir.parser import scene_to_gax
from ..ir.schema import SceneGraph
from .contracts import MemoryHit, VectorMemoryStore
from .vectors import SEMANTIC_DIM, STRUCTURAL_DIM, compute_structural_vector, compute_text_vector

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Distance, FieldCondition, Filter, MatchAny, PointStruct, VectorParams
    _QDRANT_AVAILABLE = True
except ImportError:
    QdrantClient = None  # type: ignore[assignment,misc]
    _QDRANT_AVAILABLE = False


def _stable_uuid_int(point_id: str) -> int:
    digest = hashlib.blake2b(point_id.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little") & 0x7FFF_FFFF_FFFF_FFFF


class GraphMemoryStore(VectorMemoryStore):
    """Stores and retrieves verified SceneGraphs using Named Vectors (`semantic`, `structural`)."""

    def __init__(
        self,
        *,
        path: Optional[str | Path] = ":memory:",
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: str = "graphaxis_graphs",
        embed_fn: Optional[Callable[[str], list[float]]] = None,
        max_points: int = 10_000,
    ) -> None:
        self.collection_name = collection_name
        self.max_points = max(1, int(max_points))
        self.embed_fn = embed_fn or (lambda txt: compute_text_vector(txt, SEMANTIC_DIM))
        self.backend_mode = "stateless"
        self.client: Any = None
        self._mem_points: dict[str, dict[str, Any]] = {}
        self.init_warnings: list[str] = []
        self._lock = threading.RLock()

        remote_url = url or os.environ.get("GRAPHAXIS_QDRANT_URL")
        remote_key = api_key or os.environ.get("GRAPHAXIS_QDRANT_API_KEY")

        if _QDRANT_AVAILABLE and remote_url:
            from ..llm.adapter import sanitize_error_message, validate_service_url

            try:
                safe_url = validate_service_url(remote_url, env_flag="GRAPHAXIS_BLOCK_PRIVATE_URLS")
                cli = QdrantClient(url=safe_url, api_key=remote_key, timeout=3.0)
                cli.get_collections()
                self.client = cli
                self.backend_mode = "qdrant-server"
                self._ensure_collection()
                return
            except Exception as exc:
                msg = f"Qdrant server rejected/unreachable ({sanitize_error_message(exc)}); falling back."
                self.init_warnings.append(msg)
                py_warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if _QDRANT_AVAILABLE and path is not None:
            try:
                if path == ":memory:":
                    cli = QdrantClient(":memory:")
                else:
                    p = Path(path)
                    p.mkdir(parents=True, exist_ok=True)
                    cli = QdrantClient(path=str(p))
                self.client = cli
                self.backend_mode = "qdrant-embedded" if path != ":memory:" else "qdrant-memory"
                self._ensure_collection()
                return
            except Exception as exc:
                msg = f"Qdrant embedded init failed ({exc}); falling back to stateless memory."
                self.init_warnings.append(msg)
                py_warnings.warn(msg, RuntimeWarning, stacklevel=2)

        if not _QDRANT_AVAILABLE:
            self.init_warnings.append("qdrant-client not installed; using stateless NumPy cosine store.")

    def _ensure_collection(self) -> None:
        if self.client is None:
            return
        if not self.client.collection_exists(self.collection_name):
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config={
                    "semantic": VectorParams(size=SEMANTIC_DIM, distance=Distance.COSINE),
                    "structural": VectorParams(size=STRUCTURAL_DIM, distance=Distance.COSINE),
                },
            )

    def upsert_graph(
        self,
        point_id: str,
        structural_vector: list[float],
        semantic_vector: Optional[list[float]],
        payload: dict[str, Any],
        verified: bool = False,
    ) -> bool:
        """Anti-poisoning quality gate: reject unverified graphs."""
        if not verified:
            return False

        sem = semantic_vector if semantic_vector is not None else self.embed_fn(str(payload.get("prompt", "")))
        full_payload = {**payload, "point_id": point_id, "verified": True}

        with self._lock:
            if self.client is not None:
                self.client.upsert(
                    collection_name=self.collection_name,
                    points=[
                        PointStruct(
                            id=_stable_uuid_int(point_id),
                            vector={"structural": structural_vector, "semantic": sem},
                            payload=full_payload,
                        )
                    ],
                )
                return True

            if point_id not in self._mem_points and len(self._mem_points) >= self.max_points:
                oldest_key = next(iter(self._mem_points))
                self._mem_points.pop(oldest_key, None)
            self._mem_points[point_id] = {
                "structural": np.asarray(structural_vector, dtype=np.float32),
                "semantic": np.asarray(sem, dtype=np.float32),
                "payload": full_payload,
            }
            return True

    def index_scene(
        self,
        scene: SceneGraph,
        *,
        point_id: str,
        prompt: str,
        tags: Optional[list[str]] = None,
        expert_id: Optional[str] = None,
        verified: bool = True,
        rgba: Optional[np.ndarray] = None,
    ) -> bool:
        s_vec = compute_structural_vector(scene, rgba)
        t_vec = self.embed_fn(f"{prompt} {' '.join(tags or [])} {expert_id or ''}")
        payload: dict[str, Any] = {
            "prompt": prompt,
            "tags": list(tags or []),
            "expert_id": expert_id or "",
            "title": scene.meta.title,
            "style": scene.meta.style,
            "gax": scene_to_gax(scene),
        }
        return self.upsert_graph(point_id, s_vec, t_vec, payload, verified=verified)

    def search(
        self,
        vector: list[float],
        vector_name: str = "structural",
        limit: int = 3,
        min_score: float = 0.78,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[MemoryHit]:
        """Strict similarity gate: returns [] when nothing meets `min_score`."""
        if vector_name not in ("semantic", "structural"):
            raise ValueError(f"Invalid vector_name '{vector_name}': expected 'semantic' or 'structural'.")
        q_filter = None
        if self.client is not None and filters:
            must = []
            for k, v in filters.items():
                if isinstance(v, (list, tuple, set)) and v:
                    must.append(FieldCondition(key=k, match=MatchAny(any=list(v))))
            if must:
                q_filter = Filter(must=must)

        with self._lock:
            if self.client is not None:
                resp = self.client.query_points(
                    collection_name=self.collection_name,
                    query=vector,
                    using=vector_name,
                    limit=limit,
                    score_threshold=min_score,
                    query_filter=q_filter,
                )
                hits: list[MemoryHit] = []
                for pt in resp.points:
                    pl = dict(pt.payload or {})
                    hits.append(
                        MemoryHit(
                            point_id=str(pl.get("point_id", pt.id)),
                            score=round(float(pt.score), 4),
                            vector_name=vector_name,
                            tags=list(pl.get("tags", [])),
                            verified=bool(pl.get("verified", False)),
                            payload=pl,
                        )
                    )
                return hits

            # Stateless NumPy cosine fallback
            q = np.asarray(vector, dtype=np.float32)
            q_norm = float(np.linalg.norm(q))
            if q_norm <= 1e-8:
                return []
            q /= q_norm

            scored: list[MemoryHit] = []
            for pid, entry in self._mem_points.items():
                pl = entry["payload"]
                if filters:
                    skip = False
                    for k, allowed in filters.items():
                        if isinstance(allowed, (list, tuple, set)) and allowed:
                            if pl.get(k) not in allowed:
                                skip = True
                                break
                    if skip:
                        continue
                dv = entry[vector_name]
                d_norm = float(np.linalg.norm(dv))
                if d_norm <= 1e-8:
                    continue
                sc = float(np.dot(q, dv / d_norm))
                if sc >= min_score:
                    scored.append(
                        MemoryHit(
                            point_id=pid,
                            score=round(sc, 4),
                            vector_name=vector_name,
                            tags=list(pl.get("tags", [])),
                            verified=bool(pl.get("verified", False)),
                            payload=dict(pl),
                        )
                    )
            scored.sort(key=lambda h: h.score, reverse=True)
            return scored[:limit]

    def search_by_prompt(
        self,
        prompt: str,
        *,
        limit: int = 3,
        min_score: float = 0.40,
        expert_ids: Optional[list[str]] = None,
    ) -> list[MemoryHit]:
        filters = {"expert_id": list(expert_ids)} if expert_ids else None
        return self.search(
            self.embed_fn(prompt),
            vector_name="semantic",
            limit=limit,
            min_score=min_score,
            filters=filters,
        )

    def search_similar_structure(
        self,
        scene: SceneGraph,
        *,
        limit: int = 3,
        min_score: float = 0.75,
        rgba: Optional[np.ndarray] = None,
    ) -> list[MemoryHit]:
        return self.search(
            compute_structural_vector(scene, rgba),
            vector_name="structural",
            limit=limit,
            min_score=min_score,
        )

    def cache_lookup(self, prompt: str, *, min_score: float = 0.90) -> Optional[MemoryHit]:
        hits = self.search_by_prompt(prompt, limit=1, min_score=min_score)
        return hits[0] if hits else None

    def count(self) -> int:
        with self._lock:
            if self.client is not None:
                return int(self.client.count(collection_name=self.collection_name).count)
            return len(self._mem_points)

    def close(self) -> None:
        with self._lock:
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:
                    pass
                self.client = None
