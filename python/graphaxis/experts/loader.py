"""Expert Pack loader, weighted stacking, declarative macro expansion & Style DNA blending."""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from ..ir.schema import SceneGraph
from ..memory.qdrant_store import GraphMemoryStore
from .contracts import ExpertManifest, ExpertStackEntry, ExpertVerificationRules

_BUILTIN_DIR = Path(__file__).resolve().parent / "builtin"
_PLACEHOLDER_RE = re.compile(r"\{\{\s*([a-zA-Z0-9_]+)\s*\}\}")


@dataclass
class LoadedExpert:
    manifest: ExpertManifest
    root_dir: Path
    macros: dict[str, str] = field(default_factory=dict)
    exemplars: dict[str, str] = field(default_factory=dict)


@dataclass
class StackedExpertContext:
    entries: list[ExpertStackEntry]
    experts: list[LoadedExpert]
    style_dna: dict[str, Any]
    directives: list[str]
    verification: ExpertVerificationRules
    macros: dict[str, str]
    exemplars: dict[str, tuple[str, str]]  # id -> (expert_id, gax)

    def build_llm_context(
        self,
        prompt: str,
        *,
        memory_store: Optional[GraphMemoryStore] = None,
        max_exemplars: int = 2,
    ) -> str:
        """Build compact prompt instructions + top matching verified `.gax` few-shots."""
        lines: list[str] = []
        active = ", ".join(f"{e.expert_id}:{e.weight:.2f}" for e in self.entries)
        lines.append(f"[EXPERT STACK: {active}]")
        if self.style_dna:
            dna_parts = [f"{k}={v}" for k, v in self.style_dna.items() if k != "palette_hints"]
            lines.append("Style DNA: " + ", ".join(dna_parts))
            pal = self.style_dna.get("palette_hints")
            if isinstance(pal, list) and pal:
                lines.append("Palette hints: " + " ".join(str(c) for c in pal[:8]))
        if self.directives:
            lines.append("Directives:")
            for d in self.directives[:12]:
                lines.append(f"- {d}")
        if self.macros:
            lines.append("Available macros: " + ", ".join(sorted(self.macros.keys())))

        v = self.verification
        lines.append(
            f"Verification rules: min_contrast>={v.min_contrast_ratio:.1f}, "
            f"min_entropy>={v.min_entropy:.2f}, max_occluded_ratio<={v.max_occluded_ratio:.2f}"
        )

        # Pull top few-shots from Qdrant Visual Graph-RAG when available
        added = 0
        if memory_store is not None:
            exp_ids = [e.expert_id for e in self.entries]
            hits = memory_store.search_by_prompt(prompt, limit=max_exemplars, min_score=0.35, expert_ids=exp_ids)
            for hit in hits:
                gax = str(hit.payload.get("gax", "")).strip()
                if gax:
                    lines.append(f"\n[RAG EXEMPLAR {hit.point_id} | score={hit.score:.2f}]\n```gax\n{gax}\n```")
                    added += 1

        # Fallback to pack's local canonical exemplars
        if added < max_exemplars:
            for ex_id, (eid, gax) in self.exemplars.items():
                if added >= max_exemplars:
                    break
                lines.append(f"\n[EXEMPLAR {eid}/{ex_id}]\n```gax\n{gax.strip()}\n```")
                added += 1

        return "\n".join(lines)


def expand_macro(macro_gax: str, params: dict[str, Any]) -> str:
    """Safe declarative `{{key}}` substitution (zero eval/exec, newline/NUL injection blocked)."""

    def _sub(match: re.Match[str]) -> str:
        key = match.group(1)
        if key not in params:
            return match.group(0)
        val = str(params[key])
        if "\n" in val or "\r" in val or "\x00" in val:
            raise ValueError(f"Macro parameter '{key}' must not contain newlines or NUL bytes.")
        return val

    return _PLACEHOLDER_RE.sub(_sub, macro_gax)


def apply_style_dna(scene: SceneGraph, style_dna: dict[str, Any]) -> SceneGraph:
    """Return a copy of `scene` with numeric Style DNA parameters applied."""
    data = scene.model_dump()
    meta = data["meta"]
    if "preset" in style_dna and isinstance(style_dna["preset"], str):
        meta["style"] = style_dna["preset"]
    for key in ("ambient", "grain", "vignette", "bloom"):
        if key in style_dna and isinstance(style_dna[key], (int, float)):
            meta[key] = float(style_dna[key])
    return SceneGraph.model_validate(data)


_MAX_MANIFEST_BYTES = 256 * 1024
_MAX_PACK_FILE_BYTES = 1024 * 1024


def load_expert_dir(pack_dir: str | Path) -> LoadedExpert:
    root = Path(pack_dir).resolve()
    manifest_path = root / "expert.yaml"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing expert.yaml in {root}")
    if manifest_path.stat().st_size > _MAX_MANIFEST_BYTES:
        raise ValueError(f"expert.yaml exceeds {_MAX_MANIFEST_BYTES} bytes limit.")
    raw = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid expert.yaml in {root}: expected a YAML mapping.")
    manifest = ExpertManifest.model_validate(raw)

    macros: dict[str, str] = {}
    for mref in manifest.macros:
        mp = (root / mref.file).resolve()
        if not mp.is_relative_to(root):
            raise ValueError(f"Macro path escapes expert directory: {mref.file}")
        if mp.is_file():
            if mp.stat().st_size > _MAX_PACK_FILE_BYTES:
                raise ValueError(f"Macro file '{mref.file}' exceeds {_MAX_PACK_FILE_BYTES} bytes limit.")
            macros[mref.name] = mp.read_text(encoding="utf-8")

    exemplars: dict[str, str] = {}
    for eref in manifest.exemplars:
        ep = (root / eref.file).resolve()
        if not ep.is_relative_to(root):
            raise ValueError(f"Exemplar path escapes expert directory: {eref.file}")
        if ep.is_file():
            if ep.stat().st_size > _MAX_PACK_FILE_BYTES:
                raise ValueError(f"Exemplar file '{eref.file}' exceeds {_MAX_PACK_FILE_BYTES} bytes limit.")
            exemplars[eref.id] = ep.read_text(encoding="utf-8")

    return LoadedExpert(manifest=manifest, root_dir=root, macros=macros, exemplars=exemplars)


class ExpertRegistry:
    """Discovers built-in and user-supplied `.gpack` Expert Packs."""

    def __init__(self, extra_dirs: Optional[list[str | Path]] = None) -> None:
        self._packs: dict[str, LoadedExpert] = {}
        dirs: list[Path] = [_BUILTIN_DIR]
        env_dir = os.environ.get("GRAPHAXIS_EXPERTS_DIR")
        if env_dir:
            for item in env_dir.split(os.pathsep):
                if item.strip():
                    dirs.append(Path(item.strip()))
        for d in extra_dirs or []:
            dirs.append(Path(d))

        for base in dirs:
            if not base.exists() or not base.is_dir():
                continue
            if (base / "expert.yaml").exists():
                exp = load_expert_dir(base)
                self._packs[exp.manifest.id] = exp
                continue
            for child in sorted(base.iterdir()):
                if child.is_dir() and (child / "expert.yaml").exists():
                    exp = load_expert_dir(child)
                    self._packs[exp.manifest.id] = exp

    def list_experts(self) -> list[LoadedExpert]:
        return list(self._packs.values())

    def get(self, expert_id: str) -> LoadedExpert:
        if expert_id not in self._packs:
            avail = ", ".join(sorted(self._packs.keys()))
            raise KeyError(f"Unknown expert '{expert_id}'. Available: {avail}")
        return self._packs[expert_id]


def parse_expert_specs(specs: list[str]) -> list[ExpertStackEntry]:
    entries: list[ExpertStackEntry] = []
    for raw in specs:
        s = raw.strip()
        if not s:
            continue
        if ":" in s:
            eid, w_str = s.split(":", 1)
            try:
                w = float(w_str.strip())
            except ValueError as exc:
                raise ValueError(f"Invalid expert weight '{w_str}' in '{raw}'.") from exc
            if not math.isfinite(w) or w < 0.0:
                raise ValueError(f"Expert weight must be finite and >= 0 (got {w} in '{raw}').")
            entries.append(ExpertStackEntry(expert_id=eid.strip(), weight=w))
        else:
            entries.append(ExpertStackEntry(expert_id=s, weight=1.0))
    return entries


def stack_experts(
    specs: list[str] | list[ExpertStackEntry],
    registry: Optional[ExpertRegistry] = None,
) -> StackedExpertContext:
    reg = registry or ExpertRegistry()
    raw_entries = parse_expert_specs(specs) if specs and isinstance(specs[0], str) else list(specs)  # type: ignore[arg-type]
    if not raw_entries:
        raise ValueError("Cannot stack an empty expert list.")

    # Merge duplicate expert IDs by summing weights (and validate weights)
    merged: dict[str, float] = {}
    for e in raw_entries:
        if not math.isfinite(e.weight) or e.weight < 0.0:
            raise ValueError(f"Expert weight must be finite and >= 0 (got {e.weight} for '{e.expert_id}').")
        merged[e.expert_id] = merged.get(e.expert_id, 0.0) + e.weight
    entries = [ExpertStackEntry(expert_id=eid, weight=w) for eid, w in merged.items()]

    # Descending weight order so primary expert dominates directives/preset
    entries_sorted = sorted(entries, key=lambda e: e.weight, reverse=True)
    loaded = [reg.get(e.expert_id) for e in entries_sorted]
    total_w = sum(e.weight for e in entries_sorted) or 1.0

    # Blend numeric Style DNA parameters by normalized weight
    blended_dna: dict[str, Any] = {}
    primary_dna = loaded[0].manifest.style_dna
    if "preset" in primary_dna:
        blended_dna["preset"] = primary_dna["preset"]
    for key in ("ambient", "grain", "vignette", "bloom"):
        acc = 0.0
        w_used = 0.0
        for e, ex in zip(entries_sorted, loaded):
            val = ex.manifest.style_dna.get(key)
            if isinstance(val, (int, float)):
                acc += float(val) * e.weight
                w_used += e.weight
        if w_used > 0.0:
            blended_dna[key] = round(acc / w_used, 4)

    pal_merged: list[str] = []
    for ex in loaded:
        hints = ex.manifest.style_dna.get("palette_hints")
        if isinstance(hints, list):
            for c in hints:
                cs = str(c)
                if cs not in pal_merged:
                    pal_merged.append(cs)
    if pal_merged:
        blended_dna["palette_hints"] = pal_merged[:10]

    directives: list[str] = []
    seen_dir: set[str] = set()
    macros: dict[str, str] = {}
    exemplars: dict[str, tuple[str, str]] = {}
    for ex in loaded:
        for d in ex.manifest.directives:
            if d not in seen_dir:
                directives.append(d)
                seen_dir.add(d)
        for mname, mtext in ex.macros.items():
            macros.setdefault(mname, mtext)
        for eid, gax in ex.exemplars.items():
            exemplars.setdefault(eid, (ex.manifest.id, gax))

    # Strictest verification rules across the stack
    rules = ExpertVerificationRules(
        min_contrast_ratio=max(ex.manifest.verification.min_contrast_ratio for ex in loaded),
        min_entropy=max(ex.manifest.verification.min_entropy for ex in loaded),
        max_occluded_ratio=min(ex.manifest.verification.max_occluded_ratio for ex in loaded),
    )

    _ = total_w
    return StackedExpertContext(
        entries=entries_sorted,
        experts=loaded,
        style_dna=blended_dna,
        directives=directives,
        verification=rules,
        macros=macros,
        exemplars=exemplars,
    )
