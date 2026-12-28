"""Differential PATCH operations on a SceneGraph with strict validation."""

from __future__ import annotations

import math
import shlex
from typing import Any

from .healer import strip_markdown_fences
from .parser import _coerce, _parse_kv, parse_gax
from .schema import SceneGraph, VALID_BLENDS


def _to_float(val: Any, label: str) -> float:
    try:
        fv = float(val)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid float for '{label}': {val!r}") from exc
    if not math.isfinite(fv):
        raise ValueError(f"Non-finite float for '{label}': {val!r}")
    return fv


_MAX_PATCH_OPS = 256
_MAX_PATCH_BYTES = 262_144


def parse_patch_ops(text: str) -> list[dict[str, Any]]:
    if len(text.encode("utf-8", errors="ignore")) > _MAX_PATCH_BYTES:
        raise ValueError(f"PATCH input exceeds maximum size of {_MAX_PATCH_BYTES} bytes.")
    cleaned = strip_markdown_fences(text)
    ops: list[dict[str, Any]] = []
    for lineno, raw in enumerate(cleaned.splitlines(), 1):
        if len(ops) >= _MAX_PATCH_OPS:
            raise ValueError(f"PATCH exceeds maximum of {_MAX_PATCH_OPS} operations.")
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        try:
            tokens = shlex.split(line)
        except ValueError as exc:
            raise ValueError(f"PATCH line {lineno}: syntax error: {exc}") from exc
        verb = tokens[0].upper()
        rest = tokens[1:]
        if verb == "ADD":
            if not rest:
                raise ValueError(f"PATCH line {lineno}: ADD missing node definition.")
            quoted = [shlex.quote(tok) for tok in rest]
            if rest[0].upper() == "N":
                gax_line = " ".join(quoted)
            else:
                gax_line = "N " + " ".join(quoted)
            mini = parse_gax(gax_line)
            if not mini.nodes:
                raise ValueError(f"PATCH line {lineno}: ADD produced no node.")
            ops.append({"op": "ADD", "node": mini.nodes[0].model_dump()})
        elif verb == "DEL":
            if not rest:
                raise ValueError(f"PATCH line {lineno}: DEL missing node id.")
            ops.append({"op": "DEL", "id": rest[0]})
        elif verb == "MOVE":
            if not rest:
                raise ValueError(f"PATCH line {lineno}: MOVE missing node id.")
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append(
                {
                    "op": "MOVE",
                    "id": nid,
                    "dx": _to_float(kv.get("dx", 0.0), "dx"),
                    "dy": _to_float(kv.get("dy", 0.0), "dy"),
                    "dz": _to_float(kv.get("dz", 0.0), "dz"),
                }
            )
        elif verb == "SCALE":
            if not rest:
                raise ValueError(f"PATCH line {lineno}: SCALE missing node id.")
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "SCALE", "id": nid, **kv})
        elif verb == "ROTATE":
            if not rest:
                raise ValueError(f"PATCH line {lineno}: ROTATE missing node id.")
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "ROTATE", "id": nid, "deg": _to_float(kv.get("deg", kv.get("rot", 0.0)), "deg")})
        elif verb == "SET":
            if not rest:
                raise ValueError(f"PATCH line {lineno}: SET missing node id.")
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "SET", "id": nid, "values": kv})
        else:
            raise ValueError(f"PATCH line {lineno}: unknown PATCH verb '{verb}'.")
    return ops


def apply_patch(scene: SceneGraph, patch: str | list[dict[str, Any]]) -> SceneGraph:
    ops = parse_patch_ops(patch) if isinstance(patch, str) else patch
    data = scene.model_dump()
    nodes: list[dict[str, Any]] = data["nodes"]

    def find_idx(nid: str) -> int:
        for i, n in enumerate(nodes):
            if n["id"] == nid:
                return i
        raise ValueError(f"PATCH references missing node '{nid}'.")

    for op in ops:
        if not isinstance(op, dict) or "op" not in op:
            raise ValueError(f"Invalid PATCH op object: {op!r}")
        verb = str(op["op"]).upper()
        if verb == "ADD":
            node = op.get("node")
            if not isinstance(node, dict) or "id" not in node:
                raise ValueError("PATCH ADD missing valid 'node' dict with 'id'.")
            if any(n["id"] == node["id"] for n in nodes):
                raise ValueError(f"PATCH ADD duplicate node id '{node['id']}'.")
            nodes.append(node)
        elif verb == "DEL":
            del_id = str(op["id"])
            idx = find_idx(del_id)
            nodes.pop(idx)
            # Cleanly detach any references to the deleted node so the graph stays valid
            for other in nodes:
                if other.get("parent") == del_id:
                    other["parent"] = None
                lay = other.get("layout")
                if isinstance(lay, dict) and lay.get("target") == del_id:
                    other["layout"] = None
                csg = other.get("csg")
                if isinstance(csg, dict) and csg.get("target") == del_id:
                    csg["target"] = None
                    csg["op"] = "none"
        elif verb == "MOVE":
            idx = find_idx(str(op["id"]))
            nodes[idx]["transform"]["tx"] += _to_float(op.get("dx", 0.0), "dx")
            nodes[idx]["transform"]["ty"] += _to_float(op.get("dy", 0.0), "dy")
            nodes[idx]["z"] += _to_float(op.get("dz", 0.0), "dz")
        elif verb == "SCALE":
            idx = find_idx(str(op["id"]))
            if "factor" in op:
                f = _to_float(op["factor"], "factor")
                nodes[idx]["transform"]["sx"] *= f
                nodes[idx]["transform"]["sy"] *= f
            if "sx" in op:
                nodes[idx]["transform"]["sx"] = _to_float(op["sx"], "sx")
            if "sy" in op:
                nodes[idx]["transform"]["sy"] = _to_float(op["sy"], "sy")
        elif verb == "ROTATE":
            idx = find_idx(str(op["id"]))
            nodes[idx]["transform"]["rot_deg"] += _to_float(op.get("deg", 0.0), "deg")
        elif verb == "SET":
            idx = find_idx(str(op["id"]))
            n = nodes[idx]
            for k, v in (op.get("values") or {}).items():
                if k == "parent":
                    sv = str(v).strip() if v is not None else ""
                    n["parent"] = None if sv.lower() in ("", "none", "null") else sv
                elif k in ("fill", "fill2"):
                    from .healer import expand_hex

                    n[k] = expand_hex(str(v)) if v is not None else None
                elif k == "label":
                    n[k] = "" if v is None else str(v)
                elif k in ("z", "visible", "softness", "grad_angle_deg"):
                    n[k] = _to_float(v, k)
                elif k == "angle":
                    ang = _to_float(v, k)
                    n["grad_angle_deg"] = ang
                    if n.get("type") == "bg_grad":
                        n["params"]["angle"] = ang
                elif k in ("tx", "ty", "rot_deg", "sx", "sy"):
                    n["transform"][k] = _to_float(v, k)
                elif k == "rot":
                    n["transform"]["rot_deg"] = _to_float(v, k)
                elif k == "blend":
                    bv = str(v).strip().lower()
                    if bv not in VALID_BLENDS:
                        raise ValueError(f"Invalid blend mode '{bv}'. Allowed: {sorted(VALID_BLENDS)}.")
                    n["blend"] = bv
                elif k == "mat":
                    try:
                        n["material"] = int(v)
                    except (TypeError, ValueError) as exc:
                        raise ValueError(f"Invalid int for 'mat': {v!r}") from exc
                else:
                    n["params"][k] = _coerce(v) if isinstance(v, str) else v
        else:
            raise ValueError(f"Unsupported PATCH op '{verb}'.")

    return SceneGraph.model_validate(data)
