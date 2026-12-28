"""Differential PATCH operations on a SceneGraph."""

from __future__ import annotations

import shlex
from typing import Any

from .parser import _coerce, _parse_kv, parse_gax
from .schema import SceneGraph


def parse_patch_ops(text: str) -> list[dict[str, Any]]:
    ops: list[dict[str, Any]] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        tokens = shlex.split(line)
        verb = tokens[0].upper()
        rest = tokens[1:]
        if verb == "ADD":
            # Support `ADD N id ...` or `ADD id ...`
            if rest and rest[0].upper() == "N":
                gax_line = " ".join(rest)
            else:
                gax_line = "N " + " ".join(rest)
            mini = parse_gax(gax_line)
            ops.append({"op": "ADD", "node": mini.nodes[0].model_dump()})
        elif verb == "DEL":
            ops.append({"op": "DEL", "id": rest[0]})
        elif verb == "MOVE":
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "MOVE", "id": nid, "dx": float(kv.get("dx", 0.0)), "dy": float(kv.get("dy", 0.0)), "dz": float(kv.get("dz", 0.0))})
        elif verb == "SCALE":
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "SCALE", "id": nid, **kv})
        elif verb == "ROTATE":
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "ROTATE", "id": nid, "deg": float(kv.get("deg", kv.get("rot", 0.0)))})
        elif verb == "SET":
            nid = rest[0]
            kv = _parse_kv(rest[1:])
            ops.append({"op": "SET", "id": nid, "values": kv})
        else:
            raise ValueError(f"Unknown PATCH verb '{verb}'.")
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
        verb = str(op["op"]).upper()
        if verb == "ADD":
            node = op["node"]
            if any(n["id"] == node["id"] for n in nodes):
                raise ValueError(f"PATCH ADD duplicate node id '{node['id']}'.")
            nodes.append(node)
        elif verb == "DEL":
            idx = find_idx(op["id"])
            nodes.pop(idx)
        elif verb == "MOVE":
            idx = find_idx(op["id"])
            nodes[idx]["transform"]["tx"] += float(op.get("dx", 0.0))
            nodes[idx]["transform"]["ty"] += float(op.get("dy", 0.0))
            nodes[idx]["z"] += float(op.get("dz", 0.0))
        elif verb == "SCALE":
            idx = find_idx(op["id"])
            if "factor" in op:
                f = float(op["factor"])
                nodes[idx]["transform"]["sx"] *= f
                nodes[idx]["transform"]["sy"] *= f
            if "sx" in op:
                nodes[idx]["transform"]["sx"] = float(op["sx"])
            if "sy" in op:
                nodes[idx]["transform"]["sy"] = float(op["sy"])
        elif verb == "ROTATE":
            idx = find_idx(op["id"])
            nodes[idx]["transform"]["rot_deg"] += float(op.get("deg", 0.0))
        elif verb == "SET":
            idx = find_idx(op["id"])
            n = nodes[idx]
            for k, v in op.get("values", {}).items():
                if k in ("fill", "fill2", "z", "label", "visible", "softness", "grad_angle_deg"):
                    n[k] = v
                elif k in ("tx", "ty", "rot_deg", "sx", "sy"):
                    n["transform"][k] = float(v)
                elif k == "mat":
                    n["material"] = int(v)
                else:
                    n["params"][k] = _coerce(v) if isinstance(v, str) else v
        else:
            raise ValueError(f"Unsupported PATCH op '{verb}'.")

    return SceneGraph.model_validate(data)
