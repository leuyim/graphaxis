"""Parser and serializer for compact `.gax` IR syntax and JSON files."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

from .healer import expand_hex, strip_markdown_fences
from .schema import (
    Camera3D,
    CsgDef,
    LayoutDef,
    LightDef,
    MaterialDef,
    MAX_LIGHTS,
    MAX_MATERIALS,
    MAX_PALETTE,
    NodeDef,
    SceneGraph,
    SceneMeta,
    Transform2D,
)


def _coerce(val: str) -> Any:
    low = val.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if (val.startswith("[") and val.endswith("]")) or (val.startswith("{") and val.endswith("}")):
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            pass
    try:
        if "." in val or "e" in low:
            return float(val)
        return int(val)
    except ValueError:
        return val


def _quote_str(s: str) -> str:
    """Safely quote a string for single-line `.gax` directives compatible with shlex.split."""
    escaped = (
        s.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\x00", "")
        .replace("\r", "")
        .replace("\n", "\\n")
        .replace("\t", "\\t")
    )
    return f'"{escaped}"'


def _safe_tok(s: str) -> str:
    """Sanitize a single `.gax` identifier/value token so newlines/NUL can never inject directives."""
    clean = str(s).replace("\x00", "").replace("\r", "").replace("\n", "")
    if any(ch.isspace() or ch in "\"'\\" for ch in clean):
        return _quote_str(clean)
    return clean


def _parse_kv(tokens: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in tokens:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k.strip()] = _coerce(v.strip())
    return out


def _safe_float(val: Any, key: str, lineno: int) -> float:
    try:
        return float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Line {lineno}: invalid float for '{key}': {val!r}") from exc


def _safe_int(val: Any, key: str, lineno: int) -> int:
    try:
        return int(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Line {lineno}: invalid int for '{key}': {val!r}") from exc


def _parse_indexed_kv(spec: str, lineno: int) -> tuple[int, dict[str, Any]]:
    if ":" not in spec:
        raise ValueError(f"Line {lineno}: indexed directive '{spec}' missing ':' separator (expected idx:k=v,...).")
    idx_str, body = spec.split(":", 1)
    idx = _safe_int(idx_str.strip(), "index", lineno)
    kv: dict[str, Any] = {}
    for part in body.split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            kv[k.strip()] = _coerce(v.strip())
    return idx, kv


_MAX_GAX_BYTES = 1_048_576
_MAX_SCENE_FILE_BYTES = 2 * 1024 * 1024


def parse_gax(text: str) -> SceneGraph:
    """Parse compact `.gax` text format into a validated SceneGraph."""
    if len(text.encode("utf-8", errors="ignore")) > _MAX_GAX_BYTES:
        raise ValueError(f"GAX input exceeds maximum size of {_MAX_GAX_BYTES} bytes.")
    cleaned = strip_markdown_fences(text)
    meta = SceneMeta()
    palette_map: dict[int, str] = {}
    materials_map: dict[int, MaterialDef] = {}
    lights_map: dict[int, LightDef] = {}
    nodes: list[NodeDef] = []
    camera: Camera3D | None = None

    for lineno, raw_line in enumerate(cleaned.splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            raise ValueError(f"Line {lineno}: syntax error: {exc}") from exc
        head = tokens[0].upper()
        rest = tokens[1:]

        if head == "META":
            kv = _parse_kv(rest)
            if "background" in kv and isinstance(kv["background"], str):
                kv["background"] = expand_hex(kv["background"])
            for ek in ("tonemap", "mode", "sky", "quality"):
                if ek in kv and isinstance(kv[ek], str):
                    kv[ek] = kv[ek].strip().lower()
            meta = SceneMeta(**{**meta.model_dump(), **kv})
        elif head == "P":
            for tok in rest:
                if ":" in tok:
                    idx_s, col = tok.split(":", 1)
                    idx = _safe_int(idx_s, "palette_index", lineno)
                else:
                    idx = max(palette_map.keys(), default=-1) + 1
                    col = tok
                if not (0 <= idx < MAX_PALETTE):
                    raise ValueError(f"Line {lineno}: palette index {idx} out of bounds [0, {MAX_PALETTE - 1}].")
                palette_map[idx] = expand_hex(col)
        elif head == "M":
            for tok in rest:
                idx, kv = _parse_indexed_kv(tok, lineno)
                if not (0 <= idx < MAX_MATERIALS):
                    raise ValueError(f"Line {lineno}: material index {idx} out of bounds [0, {MAX_MATERIALS - 1}].")
                mapped = {
                    "roughness": kv.get("roughness", kv.get("rough", 0.45)),
                    "metallic": kv.get("metallic", kv.get("metal", 0.0)),
                    "elevation": kv.get("elevation", kv.get("elev", 0.2)),
                    "emissive": kv.get("emissive", kv.get("emis", 0.0)),
                    "opacity": kv.get("opacity", kv.get("alpha", 1.0)),
                    "bevel": kv.get("bevel", 0.04),
                    "texture": str(kv.get("texture", kv.get("tex", "none"))).strip().lower(),
                    "bump": kv.get("bump", 0.0),
                    "tex_scale": kv.get("tex_scale", 8.0),
                    "ior": kv.get("ior", 1.5),
                    "transmission": kv.get("transmission", kv.get("trans", 0.0)),
                    "pattern": str(kv.get("pattern", "none")).strip().lower(),
                }
                materials_map[idx] = MaterialDef(**mapped)
        elif head == "CAM":
            kv = _parse_kv(rest)
            cam_pos = [0.0, 1.15, 2.8]
            cam_look = [0.0, 0.25, 0.0]
            cam_fov = 38.0
            if isinstance(kv.get("pos"), list):
                if len(kv["pos"]) != 3:
                    raise ValueError(f"Line {lineno}: CAM pos must have 3 floats.")
                cam_pos = [_safe_float(c, "cam.pos", lineno) for c in kv["pos"]]
            elif isinstance(kv.get("pos"), str) and "," in kv["pos"]:
                parts = [p.strip() for p in kv["pos"].split(",")]
                if len(parts) != 3:
                    raise ValueError(f"Line {lineno}: CAM pos must have 3 comma-separated floats.")
                cam_pos = [_safe_float(c, "cam.pos", lineno) for c in parts]
            elif any(k in kv for k in ("x", "y", "z")):
                cam_pos = [_safe_float(kv.get("x", 0.0), "cam.x", lineno), _safe_float(kv.get("y", 1.15), "cam.y", lineno), _safe_float(kv.get("z", 2.8), "cam.z", lineno)]
            if isinstance(kv.get("look_at"), list):
                if len(kv["look_at"]) != 3:
                    raise ValueError(f"Line {lineno}: CAM look_at must have 3 floats.")
                cam_look = [_safe_float(c, "cam.look_at", lineno) for c in kv["look_at"]]
            elif isinstance(kv.get("look_at"), str) and "," in kv["look_at"]:
                parts = [p.strip() for p in kv["look_at"].split(",")]
                if len(parts) != 3:
                    raise ValueError(f"Line {lineno}: CAM look_at must have 3 comma-separated floats.")
                cam_look = [_safe_float(c, "cam.look_at", lineno) for c in parts]
            elif any(k in kv for k in ("tx", "ty", "tz")):
                cam_look = [_safe_float(kv.get("tx", 0.0), "cam.tx", lineno), _safe_float(kv.get("ty", 0.25), "cam.ty", lineno), _safe_float(kv.get("tz", 0.0), "cam.tz", lineno)]
            if "fov" in kv:
                cam_fov = _safe_float(kv["fov"], "cam.fov", lineno)
            elif "fov_deg" in kv:
                cam_fov = _safe_float(kv["fov_deg"], "cam.fov_deg", lineno)
            camera = Camera3D(pos=cam_pos, look_at=cam_look, fov_deg=cam_fov)
        elif head == "L":
            for tok in rest:
                idx, kv = _parse_indexed_kv(tok, lineno)
                if not (0 <= idx < MAX_LIGHTS):
                    raise ValueError(f"Line {lineno}: light index {idx} out of bounds [0, {MAX_LIGHTS - 1}].")
                if "color" in kv:
                    kv["color"] = expand_hex(str(kv["color"]))
                lights_map[idx] = LightDef(**kv)
        elif head == "N":
            if not rest:
                raise ValueError(f"Line {lineno}: node directive missing id.")
            # Allow either `N my_id ...` or `N id=my_id ...`
            if "=" in rest[0]:
                kv = _parse_kv(rest)
                if "id" not in kv:
                    raise ValueError(f"Line {lineno}: node directive missing 'id='.")
                nid = str(kv.pop("id"))
            else:
                nid = rest[0]
                kv = _parse_kv(rest[1:])

            ntype = str(kv.pop("type", "sdf_circle"))
            z = _safe_float(kv.pop("z", 0.0), "z", lineno)
            parent = kv.pop("parent", None)
            if parent is not None:
                parent = str(parent)
            fill = kv.pop("fill", None)
            if fill is not None:
                fill = expand_hex(str(fill))
            fill2 = kv.pop("fill2", None)
            if fill2 is not None:
                fill2 = expand_hex(str(fill2))
            grad_angle = _safe_float(kv.pop("grad_angle_deg", kv.pop("angle", 0.0)), "angle", lineno)
            mat_idx = kv.pop("mat", kv.pop("material", None))
            if mat_idx is not None:
                mat_idx = _safe_int(mat_idx, "mat", lineno)
            softness = _safe_float(kv.pop("softness", kv.pop("soft", 0.008)), "softness", lineno)
            label = str(kv.pop("label", ""))
            visible = _safe_float(kv.pop("visible", 1.0), "visible", lineno)
            blend = str(kv.pop("blend", "normal")).strip().lower()

            tr_kwargs: dict[str, Any] = {
                "tx": _safe_float(kv.pop("tx", 0.0), "tx", lineno),
                "ty": _safe_float(kv.pop("ty", 0.0), "ty", lineno),
                "rot_deg": _safe_float(kv.pop("rot_deg", kv.pop("rot", 0.0)), "rot", lineno),
                "sx": _safe_float(kv.pop("sx", 1.0), "sx", lineno) if ntype != "gaussian2d" else 1.0,
                "sy": _safe_float(kv.pop("sy", 1.0), "sy", lineno) if ntype != "gaussian2d" else 1.0,
            }
            if "scale" in kv:
                sv = _safe_float(kv.pop("scale"), "scale", lineno)
                tr_kwargs["sx"] = sv
                tr_kwargs["sy"] = sv
            if "polar_r" in kv:
                tr_kwargs["polar_r"] = _safe_float(kv.pop("polar_r"), "polar_r", lineno)
            if "polar_theta" in kv:
                tr_kwargs["polar_theta_deg"] = _safe_float(kv.pop("polar_theta"), "polar_theta", lineno)
            if "polar_theta_deg" in kv:
                tr_kwargs["polar_theta_deg"] = _safe_float(kv.pop("polar_theta_deg"), "polar_theta_deg", lineno)

            csg = None
            csg_op = kv.pop("csg", None)
            csg_target = kv.pop("csg_target", None)
            csg_k = _safe_float(kv.pop("csg_k", 0.0), "csg_k", lineno)
            mirror_x = bool(kv.pop("mirror_x", False))
            repeat_x = _safe_float(kv.pop("repeat_x", 0.0), "repeat_x", lineno)
            repeat_y = _safe_float(kv.pop("repeat_y", 0.0), "repeat_y", lineno)
            if csg_op or mirror_x or repeat_x > 0 or repeat_y > 0:
                csg = CsgDef(
                    op=str(csg_op or "none"),
                    target=str(csg_target) if csg_target is not None else None,
                    k=csg_k,
                    repeat_x=repeat_x,
                    repeat_y=repeat_y,
                    mirror_x=mirror_x,
                )

            layout = None
            for rel in ("below", "above", "left_of", "right_of", "center_in"):
                if rel in kv:
                    layout = LayoutDef(
                        relation=rel,
                        target=str(kv.pop(rel)),
                        gap=_safe_float(kv.pop("gap", 0.04), "gap", lineno),
                    )
                    break

            if ntype == "bg_grad":
                kv.setdefault("angle", grad_angle)
            if ntype == "text" and "content" not in kv and "text" in kv:
                kv["content"] = kv.pop("text")
            if "t_sx" in kv:
                tr_kwargs["sx"] = _safe_float(kv.pop("t_sx"), "t_sx", lineno)
            if "t_sy" in kv:
                tr_kwargs["sy"] = _safe_float(kv.pop("t_sy"), "t_sy", lineno)

            nodes.append(
                NodeDef(
                    id=nid,
                    parent=parent,
                    z=z,
                    transform=Transform2D(**tr_kwargs),
                    type=ntype,
                    params=kv,
                    csg=csg,
                    fill=fill,
                    fill2=fill2,
                    grad_angle_deg=grad_angle,
                    material=mat_idx,
                    layout=layout,
                    softness=softness,
                    label=label,
                    visible=visible,
                    blend=blend,
                )
            )
        else:
            raise ValueError(f"Line {lineno}: unknown directive '{head}'.")

    palette = [palette_map.get(i, "#ffffff") for i in range(max(palette_map.keys(), default=-1) + 1)]
    materials = [materials_map.get(i, MaterialDef()) for i in range(max(materials_map.keys(), default=-1) + 1)]
    lights = [lights_map.get(i, LightDef()) for i in range(max(lights_map.keys(), default=-1) + 1)]

    return SceneGraph(meta=meta, palette=palette, materials=materials, lights=lights, nodes=nodes, camera=camera)


def load_scene(path_or_text: str | Path) -> SceneGraph:
    def _read_bounded(p: Path) -> str:
        if not p.is_file():
            raise ValueError(f"Scene path '{p.name}' is not a regular file.")
        if p.stat().st_size > _MAX_SCENE_FILE_BYTES:
            raise ValueError(f"Scene file '{p.name}' exceeds {_MAX_SCENE_FILE_BYTES} bytes limit.")
        return p.read_text(encoding="utf-8")

    if isinstance(path_or_text, Path):
        text = _read_bounded(path_or_text)
        if path_or_text.suffix.lower() == ".json":
            return SceneGraph.model_validate_json(text)
        return parse_gax(text)

    s = str(path_or_text)
    if "\n" not in s and len(s) <= 512:
        cand = Path(s)
        if cand.suffix.lower() in (".gax", ".json") and cand.exists():
            text = _read_bounded(cand)
            if cand.suffix.lower() == ".json":
                return SceneGraph.model_validate_json(text)
            return parse_gax(text)
    stripped = s.strip()
    if stripped.startswith("{"):
        if len(stripped.encode("utf-8", errors="ignore")) > _MAX_SCENE_FILE_BYTES:
            raise ValueError("JSON scene payload exceeds maximum allowed size.")
        return SceneGraph.model_validate_json(stripped)
    return parse_gax(stripped)


def scene_to_gax(scene: SceneGraph) -> str:
    lines: list[str] = []
    m = scene.meta
    meta_toks = [
        f"META title={_quote_str(m.title)}",
        f"width={m.width}",
        f"height={m.height}",
        f"style={_safe_tok(m.style)}",
        f"seed={m.seed}",
        f"ambient={m.ambient:.6g}",
        f"grain={m.grain:.6g}",
        f"vignette={m.vignette:.6g}",
        f"bloom={m.bloom:.6g}",
        f"background={_safe_tok(m.background)}",
    ]
    if m.tonemap and m.tonemap != "none":
        meta_toks.append(f"tonemap={_safe_tok(m.tonemap)}")
    if abs(m.exposure - 1.0) > 1e-6:
        meta_toks.append(f"exposure={m.exposure:.6g}")
    if m.dof > 0.0:
        meta_toks.append(f"dof={m.dof:.6g}")
    if abs(m.focus_z - 0.5) > 1e-6:
        meta_toks.append(f"focus_z={m.focus_z:.6g}")
    if abs(m.bloom_threshold - 0.72) > 1e-6:
        meta_toks.append(f"bloom_threshold={m.bloom_threshold:.6g}")
    if m.mode and m.mode != "2d":
        meta_toks.append(f"mode={_safe_tok(m.mode)}")
    if m.sky and m.sky != "studio":
        meta_toks.append(f"sky={_safe_tok(m.sky)}")
    if m.gi > 0.0:
        meta_toks.append(f"gi={m.gi:.6g}")
    if m.quality and m.quality != "balanced":
        meta_toks.append(f"quality={_safe_tok(m.quality)}")
    lines.append(" ".join(meta_toks))
    if scene.camera is not None:
        cp = scene.camera.pos
        cl = scene.camera.look_at
        lines.append(
            f"CAM pos={cp[0]:.6g},{cp[1]:.6g},{cp[2]:.6g} "
            f"look_at={cl[0]:.6g},{cl[1]:.6g},{cl[2]:.6g} fov={scene.camera.fov_deg:.6g}"
        )
    if scene.palette:
        lines.append("P " + " ".join(f"{i}:{c}" for i, c in enumerate(scene.palette)))
    if scene.materials:
        parts = []
        for i, mat in enumerate(scene.materials):
            mp = (
                f"{i}:rough={mat.roughness:.6g},metal={mat.metallic:.6g},elev={mat.elevation:.6g},"
                f"emissive={mat.emissive:.6g},opacity={mat.opacity:.6g},bevel={mat.bevel:.6g}"
            )
            if mat.texture and mat.texture != "none":
                mp += f",tex={mat.texture}"
            if mat.bump != 0.0:
                mp += f",bump={mat.bump:.6g}"
            if abs(mat.tex_scale - 8.0) > 1e-6:
                mp += f",tex_scale={mat.tex_scale:.6g}"
            if abs(mat.ior - 1.5) > 1e-6:
                mp += f",ior={mat.ior:.6g}"
            if mat.transmission != 0.0:
                mp += f",transmission={mat.transmission:.6g}"
            if mat.pattern and mat.pattern != "none":
                mp += f",pattern={mat.pattern}"
            parts.append(mp)
        lines.append("M " + " ".join(parts))
    if scene.lights:
        parts = [
            f"{i}:x={l.x:.6g},y={l.y:.6g},z={l.z:.6g},color={_safe_tok(l.color)},"
            f"intensity={l.intensity:.6g},radius={l.radius:.6g},kind={_safe_tok(l.kind)}"
            for i, l in enumerate(scene.lights)
        ]
        lines.append("L " + " ".join(parts))
    for n in scene.nodes:
        toks = [f"N {_safe_tok(n.id)}", f"z={n.z:.6g}", f"type={_safe_tok(n.type)}"]
        if n.parent:
            toks.append(f"parent={_safe_tok(n.parent)}")
        if n.transform.tx != 0:
            toks.append(f"tx={n.transform.tx:.6g}")
        if n.transform.ty != 0:
            toks.append(f"ty={n.transform.ty:.6g}")
        if n.transform.rot_deg != 0:
            toks.append(f"rot={n.transform.rot_deg:.6g}")
        if n.transform.sx != 1:
            toks.append(f"{'t_sx' if n.type == 'gaussian2d' else 'sx'}={n.transform.sx:.6g}")
        if n.transform.sy != 1:
            toks.append(f"{'t_sy' if n.type == 'gaussian2d' else 'sy'}={n.transform.sy:.6g}")
        if n.transform.polar_r is not None:
            toks.append(f"polar_r={n.transform.polar_r:.6g}")
        if n.transform.polar_theta_deg is not None:
            toks.append(f"polar_theta_deg={n.transform.polar_theta_deg:.6g}")
        if n.fill is not None:
            toks.append(f"fill={_safe_tok(n.fill)}")
        if n.fill2 is not None:
            toks.append(f"fill2={_safe_tok(n.fill2)}")
        if n.grad_angle_deg != 0:
            toks.append(f"angle={n.grad_angle_deg:.6g}")
        if n.material is not None:
            toks.append(f"mat={n.material}")
        if abs(n.softness - 0.008) > 1e-6:
            toks.append(f"softness={n.softness:.6g}")
        if n.label:
            toks.append(f"label={_quote_str(n.label)}")
        if n.visible != 1.0:
            toks.append(f"visible={n.visible:.6g}")
        if n.blend and n.blend != "normal":
            toks.append(f"blend={n.blend}")
        if n.csg is not None:
            if n.csg.op and n.csg.op != "none":
                toks.append(f"csg={n.csg.op}")
            if n.csg.target:
                toks.append(f"csg_target={_safe_tok(n.csg.target)}")
            if n.csg.k != 0.0:
                toks.append(f"csg_k={n.csg.k:.6g}")
            if n.csg.mirror_x:
                toks.append("mirror_x=true")
            if n.csg.repeat_x > 0.0:
                toks.append(f"repeat_x={n.csg.repeat_x:.6g}")
            if n.csg.repeat_y > 0.0:
                toks.append(f"repeat_y={n.csg.repeat_y:.6g}")
        if n.layout is not None and n.layout.relation and n.layout.target:
            toks.append(f"{_safe_tok(n.layout.relation)}={_safe_tok(n.layout.target)}")
            toks.append(f"gap={n.layout.gap:.6g}")
        for k, v in n.params.items():
            if n.type == "bg_grad" and k == "angle" and isinstance(v, (int, float)) and float(v) == n.grad_angle_deg:
                continue
            if isinstance(v, str):
                toks.append(f"{k}={_quote_str(v)}")
            elif isinstance(v, bool):
                toks.append(f"{k}={'true' if v else 'false'}")
            elif isinstance(v, (list, dict)):
                toks.append(f"{k}={json.dumps(v, separators=(',', ':'))}")
            else:
                toks.append(f"{k}={v}")
        lines.append(" ".join(toks))
    return "\n".join(lines) + "\n"
