"""Base contracts for training-free Expert Packs (.gpack)."""

from __future__ import annotations

from pydantic import BaseModel, Field


class ExpertVerificationRules(BaseModel):
    min_contrast_ratio: float = 3.0
    min_entropy: float = 0.2
    max_occluded_ratio: float = 0.5


class ExpertMacroRef(BaseModel):
    name: str
    file: str
    description: str = ""


class ExpertExemplarRef(BaseModel):
    id: str
    file: str
    tags: list[str] = Field(default_factory=list)


class ExpertManifest(BaseModel):
    id: str
    version: str = "1.0.0"
    name: str
    description: str = ""
    license: str = "MIT"
    style_dna: dict[str, object] = Field(default_factory=dict)
    directives: list[str] = Field(default_factory=list)
    verification: ExpertVerificationRules = Field(default_factory=ExpertVerificationRules)
    macros: list[ExpertMacroRef] = Field(default_factory=list)
    exemplars: list[ExpertExemplarRef] = Field(default_factory=list)


class ExpertStackEntry(BaseModel):
    expert_id: str
    weight: float = Field(default=1.0, ge=0.0, le=2.0)
