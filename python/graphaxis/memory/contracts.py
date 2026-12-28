"""Base contracts for Visual Graph-RAG vector memory (Qdrant in Phase 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Optional

from pydantic import BaseModel, Field


class MemoryHit(BaseModel):
    point_id: str
    score: float
    vector_name: str = "structural"
    tags: list[str] = Field(default_factory=list)
    verified: bool = False
    payload: dict[str, Any] = Field(default_factory=dict)


class VectorMemoryStore(ABC):
    """Abstract interface backed by Qdrant Server / Embedded / Stateless."""

    @abstractmethod
    def upsert_graph(
        self,
        point_id: str,
        structural_vector: list[float],
        semantic_vector: Optional[list[float]],
        payload: dict[str, Any],
        verified: bool = False,
    ) -> bool:
        """Store a graph only when quality gate (`verified=True`) approves it."""

    @abstractmethod
    def search(
        self,
        vector: list[float],
        vector_name: str = "structural",
        limit: int = 3,
        min_score: float = 0.78,
        filters: Optional[dict[str, Any]] = None,
    ) -> list[MemoryHit]:
        """Search verified graphs above strict similarity threshold."""
