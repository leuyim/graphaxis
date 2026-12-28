"""Base contracts for deterministic scene understanding and verification."""

from __future__ import annotations

from typing import Any, Optional

from pydantic import BaseModel, Field


class SpatialRelation(BaseModel):
    subject_id: str
    relation: str  # above | below | left_of | right_of | inside | near | occludes
    object_id: str
    overlap_ratio: float = 0.0
    distance: float = 0.0


class NodeAudit(BaseModel):
    node_id: str
    node_index: int
    primitive: str
    visible_pixels: int = 0
    total_estimated_pixels: int = 0
    occluded: bool = False
    occluded_by: list[str] = Field(default_factory=list)
    out_of_bounds: bool = False
    bbox_cartesian: Optional[list[float]] = None  # [min_x, min_y, max_x, max_y]
    contrast_ratio: Optional[float] = None


class AuditReport(BaseModel):
    render_device: str
    aux_ml_device: str = "none"
    render_ms: float
    width: int
    height: int
    nodes_total: int
    nodes_visible: int
    nodes_occluded: int
    image_entropy: float
    coverage_ratio: float
    contrast_min: Optional[float] = None
    is_blank_or_collapsed: bool = False
    passed: bool = True
    warnings: list[str] = Field(default_factory=list)
    node_audits: list[NodeAudit] = Field(default_factory=list)
    relations: list[SpatialRelation] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)
