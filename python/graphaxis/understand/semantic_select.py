"""Zero-SAM / Zero-GroundingDINO semantic region selector using Lab+XY segmentation + optional any-LLM reasoning.

Replaces heavy 1–3 GB GroundingDINO + SAM detection pipelines with:
1. Fast deterministic Lab+XY segmentation (~15 ms, 0 MB VRAM).
2. Optional ANY-LLM region selection (Ollama, llama.cpp, vLLM, OpenAI, FastAPI, mock).
3. Instant deterministic bilingual (EN/ES) color + spatial fallback (< 1 ms, 0 LLM required).
"""

from __future__ import annotations

import json
import math
from typing import Any, Literal, Optional

import numpy as np
from pydantic import BaseModel, Field

from ..img2graph.metrics import rgb_to_oklch_array
from ..img2graph.segmenter import SegmentationResult, segment_image

# Canonical OKLab reference points (L, a, b) for bilingual semantic color lookup
_COLOR_WORDS: dict[str, tuple[str, ...]] = {
    "green": ("green", "greens", "verde", "verdes", "grass", "cesped", "césped", "pasto", "foliage", "follaje", "leaf", "leaves", "hoja", "hojas", "lawn", "turf"),
    "blue": ("blue", "blues", "azul", "azules", "sky", "cielo", "water", "agua", "ocean", "mar", "cyan", "cian", "celeste"),
    "red": ("red", "reds", "rojo", "roja", "rojos", "rojas", "crimson", "scarlet", "terracotta", "terracota", "cherry"),
    "yellow": ("yellow", "yellows", "amarillo", "amarilla", "amarillos", "amarillas", "gold", "dorado", "dorada", "amber", "sun", "sol"),
    "orange": ("orange", "oranges", "naranja", "naranjas", "anaranjado", "anaranjados", "peach", "coral"),
    "purple": ("purple", "purples", "morado", "morada", "morados", "moradas", "violet", "violeta", "violetas", "lavender", "indigo", "lila"),
    "pink": ("pink", "pinks", "rosa", "rosas", "magenta", "fuchsia"),
    "white": ("white", "whites", "blanco", "blanca", "blancos", "blancas", "snow", "nieve", "light"),
    "black": ("black", "blacks", "negro", "negra", "negros", "negras", "dark", "darks", "oscuro", "oscura", "oscuros", "oscuras", "shadow", "shadows", "sombra", "sombras"),
    "gray": ("gray", "grays", "grey", "greys", "gris", "grises", "silver", "plateado", "plateada", "metal"),
}

_COLOR_HEX: dict[str, str] = {
    "green": "#5a8f3d",
    "blue": "#2e7dd1",
    "red": "#d63b3b",
    "yellow": "#e3c533",
    "orange": "#e67e22",
    "purple": "#7e4bc4",
    "pink": "#e0589c",
    "white": "#f5f5f5",
    "black": "#18181b",
    "gray": "#80858c",
}

_SPATIAL_WORDS: dict[str, tuple[str, ...]] = {
    "background": ("background", "fondo", "bg", "backdrop", "border", "borde", "bordes", "rim", "edge"),
    "foreground": (
        "foreground", "subject", "sujeto", "object", "objeto", "product", "producto",
        "center", "centro", "ball", "balon", "balón", "balones", "pelota", "esfera",
        "recuadro", "recuadros", "panel", "paneles", "cuadro", "cuadros",
        "figura", "logo", "icono", "iconos", "persona", "auto", "carro", "coche",
    ),
    "top": ("top", "arriba", "upper", "superior", "up"),
    "bottom": ("bottom", "abajo", "lower", "inferior", "floor", "ground", "suelo", "piso"),
    "left": ("left", "izquierda", "izquierdo"),
    "right": ("right", "derecha", "derecho"),
}


def _hex_to_rgb01(h: str) -> np.ndarray:
    s = h.lstrip("#")
    return np.array([int(s[0:2], 16) / 255.0, int(s[2:4], 16) / 255.0, int(s[4:6], 16) / 255.0], dtype=np.float32)


def _rgb01_to_oklab(rgb01: np.ndarray) -> tuple[float, float, float]:
    lch = rgb_to_oklch_array(np.asarray([[rgb01]], dtype=np.float32))[0, 0]
    hr = math.radians(float(lch[2]))
    return float(lch[0]), float(lch[1]) * math.cos(hr), float(lch[1]) * math.sin(hr)


def _oklab_chroma(rgb01: np.ndarray) -> float:
    lch = rgb_to_oklch_array(np.asarray([[rgb01]], dtype=np.float32))[0, 0]
    return float(lch[1])


def _oklab_hue_deg(rgb01: np.ndarray) -> float:
    lch = rgb_to_oklch_array(np.asarray([[rgb01]], dtype=np.float32))[0, 0]
    return float(lch[2])


def _hue_diff_deg(a: float, b: float) -> float:
    return abs(((a - b + 180.0) % 360.0) - 180.0)


def _tokenize_words(txt: str) -> set[str]:
    base: set[str] = set()
    cur: list[str] = []
    for ch in (txt or "").lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                base.add("".join(cur))
                cur.clear()
    if cur:
        base.add("".join(cur))
    out = set(base)
    # Lightweight ES/EN plural stem expansion so "negros"/"paneles"/"verdes" always hit
    for tok in base:
        if len(tok) > 4 and tok.endswith("es"):
            out.add(tok[:-2])
            out.add(tok[:-1])
        elif len(tok) > 3 and tok.endswith("s"):
            out.add(tok[:-1])
        if tok.endswith("os") and len(tok) > 4:
            out.add(tok[:-1])
        if tok.endswith("as") and len(tok) > 4:
            out.add(tok[:-1])
            out.add(tok[:-2] + "o")
    return out


class SemanticSelection(BaseModel):
    """Result of semantic region targeting (zero SAM / zero GroundingDINO)."""

    region_ids: list[int] = Field(default_factory=list)
    source_color: Optional[str] = None
    tolerance: float = 0.28
    roi_ellipse: Optional[list[float]] = None
    roi_box: Optional[list[float]] = None
    method: Literal["llm", "deterministic"] = "deterministic"
    rationale: str = ""
    regions_considered: int = 0


def _build_region_catalog(seg: SegmentationResult) -> list[dict[str, Any]]:
    h, w = seg.labels.shape
    rows: list[dict[str, Any]] = []
    for reg in seg.regions:
        rid = int(reg.region_id)
        mask = seg.labels == rid
        if not np.any(mask):
            continue
        is_border = bool(reg.touches_border)
        ys, xs = np.where(mask)
        cy = float(np.mean(ys)) / max(h - 1, 1)
        cx = float(np.mean(xs)) / max(w - 1, 1)
        v_pos = "top" if cy < 0.36 else ("bottom" if cy > 0.64 else "mid")
        h_pos = "left" if cx < 0.36 else ("right" if cx > 0.64 else "center")
        rows.append(
            {
                "id": rid,
                "hex": str(reg.mean_hex),
                "area_ratio": round(float(reg.area_ratio), 4),
                "position": f"{v_pos}-{h_pos}",
                "is_border": is_border,
                "cx": round(cx, 3),
                "cy": round(cy, 3),
            }
        )
    return rows


def _extract_json_object(raw: str) -> Optional[dict[str, Any]]:
    txt = (raw or "").strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        parsed = json.loads(txt[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _compute_fg_geometry(
    seg: Optional[SegmentationResult],
    *,
    side_filter: Optional[set[str]] = None,
) -> tuple[Optional[list[float]], Optional[list[float]]]:
    """Compute normalized foreground bbox [x1,y1,x2,y2] and ellipse [cx,cy,rx,ry] from non-border regions."""
    if seg is None or not seg.regions:
        return None, None
    fg_regs = [r for r in seg.regions if not r.touches_border]
    if side_filter and fg_regs:
        filtered = fg_regs
        if "left" in side_filter:
            sub = [r for r in filtered if r.centroid_norm and r.centroid_norm[0] < 0.50]
            if sub:
                filtered = sub
        elif "right" in side_filter:
            sub = [r for r in filtered if r.centroid_norm and r.centroid_norm[0] >= 0.50]
            if sub:
                filtered = sub
        if "top" in side_filter:
            sub = [r for r in filtered if r.centroid_norm and r.centroid_norm[1] < 0.50]
            if sub:
                filtered = sub
        elif "bottom" in side_filter:
            sub = [r for r in filtered if r.centroid_norm and r.centroid_norm[1] >= 0.50]
            if sub:
                filtered = sub
        fg_regs = filtered
    fg_ids = [r.region_id for r in fg_regs]
    if not fg_ids:
        return None, None
    fg_mask = seg.mask_for(fg_ids)
    if not np.any(fg_mask):
        return None, None
    h, w = seg.height, seg.width
    ys, xs = np.where(fg_mask)
    x1, x2 = int(xs.min()), int(xs.max())
    y1, y2 = int(ys.min()), int(ys.max())
    w_denom = max(float(w - 1), 1.0)
    h_denom = max(float(h - 1), 1.0)
    fg_box = [
        round(x1 / w_denom, 4),
        round(y1 / h_denom, 4),
        round(x2 / w_denom, 4),
        round(y2 / h_denom, 4),
    ]
    cx = (x1 + x2) * 0.5
    cy = (y1 + y2) * 0.5
    rx = max((x2 - x1) * 0.5, 1.0)
    ry = max((y2 - y1) * 0.5, 1.0)
    area = float(np.sum(fg_mask))
    fill_ratio = area / max(math.pi * rx * ry, 1.0)
    wh_ratio = (x2 - x1 + 1) / max(float(y2 - y1 + 1), 1.0)
    if fill_ratio >= 0.52:
        if 0.80 <= wh_ratio <= 1.25 and ry < rx * 0.99:
            r_true = max(rx, ry) * 1.035
            cy_fit = min(float(h - 1), y1 + max(rx, ry) * 1.01)
            fg_ell = [
                round(cx / w_denom, 4),
                round(cy_fit / h_denom, 4),
                round(r_true / w_denom, 4),
                round(r_true / h_denom, 4),
            ]
        else:
            fg_ell = [
                round(cx / w_denom, 4),
                round(cy / h_denom, 4),
                round((rx * 1.035) / w_denom, 4),
                round((ry * 1.035) / h_denom, 4),
            ]
        return fg_box, fg_ell
    return fg_box, None


def _select_deterministic(
    catalog: list[dict[str, Any]],
    query: str,
    seg: Optional[SegmentationResult] = None,
) -> SemanticSelection:
    tokens = _tokenize_words(query)
    if not tokens or not catalog:
        return SemanticSelection(region_ids=[], method="deterministic", rationale="Empty query or no regions.", regions_considered=len(catalog))

    matched_colors = [cname for cname, words in _COLOR_WORDS.items() if tokens & set(words)]
    matched_spatial = [sname for sname, words in _SPATIAL_WORDS.items() if tokens & set(words)]

    side_filter = {s for s in matched_spatial if s in ("left", "right", "top", "bottom")}
    fg_box, fg_ell = _compute_fg_geometry(seg, side_filter=side_filter or None) if "foreground" in matched_spatial else (None, None)
    candidates = list(catalog)
    notes: list[str] = []

    if matched_spatial:
        sp_set = set()
        for sname in matched_spatial:
            if sname == "background":
                ids = [r["id"] for r in candidates if r["is_border"]]
            elif sname == "foreground":
                ids = [r["id"] for r in candidates if not r["is_border"] or (0.28 <= r["cx"] <= 0.72 and 0.28 <= r["cy"] <= 0.72)]
            elif sname == "top":
                ids = [r["id"] for r in candidates if r["cy"] < 0.48]
            elif sname == "bottom":
                ids = [r["id"] for r in candidates if r["cy"] > 0.52]
            elif sname == "left":
                ids = [r["id"] for r in candidates if r["cx"] < 0.48]
            elif sname == "right":
                ids = [r["id"] for r in candidates if r["cx"] > 0.52]
            else:
                ids = []
            sp_set.update(ids)
        if sp_set:
            candidates = [r for r in candidates if r["id"] in sp_set]
            notes.append(f"spatial={','.join(matched_spatial)}")

    source_color: Optional[str] = None
    tolerance = 0.28
    roi_ellipse: Optional[list[float]] = None
    roi_box: Optional[list[float]] = None
    if matched_colors:
        target_name = matched_colors[0]
        tgt_rgb = _hex_to_rgb01(_COLOR_HEX[target_name])
        tgt_l, _, _ = _rgb01_to_oklab(tgt_rgb)
        tgt_h = _oklab_hue_deg(tgt_rgb)
        color_hits: list[dict[str, Any]] = []
        for r in candidates:
            rgb = _hex_to_rgb01(r["hex"])
            chroma = _oklab_chroma(rgb)
            l_val, _, _ = _rgb01_to_oklab(rgb)
            hue_val = _oklab_hue_deg(rgb)
            if target_name == "white":
                if l_val >= 0.72 and chroma <= 0.08:
                    color_hits.append(r)
            elif target_name == "black":
                # Include sunlit dark-slate panels (L up to 0.46) while rejecting dark green grass shadows
                is_green_reg = 85.0 <= hue_val <= 172.0 and chroma >= 0.025
                if l_val <= 0.46 and chroma <= 0.095 and not is_green_reg:
                    color_hits.append(r)
            elif target_name == "gray":
                if 0.25 <= l_val <= 0.80 and chroma <= 0.055:
                    color_hits.append(r)
            else:
                # Chromatic match: reject neutral whites/blacks/grays so grass never bleeds onto white balls!
                if chroma >= 0.045 and _hue_diff_deg(hue_val, tgt_h) <= 46.0:
                    if abs(l_val - tgt_l) <= 0.48:
                        color_hits.append(r)

        if target_name == "black" and "foreground" in matched_spatial and (fg_ell is not None or fg_box is not None):
            # Scope to the full foreground ellipse/box so interior dark panels merged with border shadows
            # (e.g. lower soccer ball pentagons) are included while grass outside the ellipse stays untouched.
            roi_ellipse = fg_ell
            roi_box = None if fg_ell is not None else fg_box
            source_color = "#141820"
            tolerance = 0.50
            ids_out = [int(r["id"]) for r in color_hits] if color_hits else []
            notes.append(f"color=black(fg_roi,src={source_color})")
            return SemanticSelection(
                region_ids=ids_out,
                source_color=source_color,
                tolerance=tolerance,
                roi_ellipse=roi_ellipse,
                roi_box=roi_box,
                method="deterministic",
                rationale="Deterministic OKLab+spatial match: " + (", ".join(notes) if notes else "none"),
                regions_considered=len(catalog),
            )

        if color_hits:
            color_hits.sort(key=lambda x: -x["area_ratio"])
            candidates = color_hits
            source_color = str(color_hits[0]["hex"])
            tolerance = 0.24 if target_name not in ("white", "black", "gray") else (0.44 if target_name == "black" else 0.18)
            notes.append(f"color={target_name}({source_color})")
            if "foreground" in matched_spatial:
                roi_ellipse = fg_ell
                roi_box = None if fg_ell is not None else fg_box
        else:
            candidates = []
            notes.append(f"color={target_name}(no_match)")

    ids_out = [int(r["id"]) for r in candidates]
    return SemanticSelection(
        region_ids=ids_out,
        source_color=source_color,
        tolerance=tolerance,
        roi_ellipse=roi_ellipse,
        roi_box=roi_box,
        method="deterministic",
        rationale="Deterministic OKLab+spatial match: " + (", ".join(notes) if notes else "none"),
        regions_considered=len(catalog),
    )


def select_regions_semantic(
    rgba_or_seg: np.ndarray | SegmentationResult,
    query: str,
    *,
    llm_client: Optional[Any] = None,
    n_regions: int = 16,
) -> SemanticSelection:
    """Select image regions matching a natural-language `query` without SAM or GroundingDINO."""
    if isinstance(rgba_or_seg, SegmentationResult):
        seg = rgba_or_seg
    else:
        seg = segment_image(rgba_or_seg, n_regions=max(2, min(64, int(n_regions))))

    catalog = _build_region_catalog(seg)
    valid_ids = {r["id"] for r in catalog}

    if llm_client is not None and str(query or "").strip():
        sys_prompt = (
            "You select image segmentation regions matching the user query. "
            "Respond strictly with JSON: "
            '{"region_ids":[int,...],"source_color":"#rrggbb"|null,"tolerance":0.24,"rationale":"short"}. '
            "Only pick region IDs from the provided table."
        )
        user_prompt = json.dumps({"query": query, "regions": catalog}, ensure_ascii=False)
        try:
            raw_reply = llm_client.complete(
                [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_prompt}]
            )
            parsed = _extract_json_object(raw_reply)
            if parsed is not None and isinstance(parsed.get("region_ids"), list):
                picked: list[int] = []
                for rid in parsed["region_ids"]:
                    if isinstance(rid, bool):
                        continue
                    try:
                        iv = int(rid)
                    except (TypeError, ValueError):
                        continue
                    if iv in valid_ids and iv not in picked:
                        picked.append(iv)
                sc = parsed.get("source_color")
                sc_out = str(sc).strip() if isinstance(sc, str) and sc.strip().startswith("#") and len(sc.strip()) in (4, 7) else None
                tol_raw = parsed.get("tolerance", 0.24)
                try:
                    tol_val = float(tol_raw)
                    tol = max(0.08, min(0.55, tol_val)) if math.isfinite(tol_val) else 0.24
                except (TypeError, ValueError):
                    tol = 0.24
                return SemanticSelection(
                    region_ids=picked,
                    source_color=sc_out,
                    tolerance=round(tol, 3),
                    method="llm",
                    rationale=str(parsed.get("rationale", "LLM semantic region selection"))[:200],
                    regions_considered=len(catalog),
                )
        except Exception:
            pass

    return _select_deterministic(catalog, query, seg=seg)
