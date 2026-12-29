"""Pydantic schema mirroring crates/graphaxis-core/src/ir.rs."""

from __future__ import annotations

import math
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

MIN_DIM = 16
MAX_DIM = 4096
MAX_NODES = 4096
MAX_PALETTE = 256
MAX_MATERIALS = 64
MAX_LIGHTS = 16
MAX_POLY_VERTS = 32

KNOWN_PRIMITIVES = {
    "bg_grad",
    "sdf_circle",
    "sdf_box",
    "sdf_rbox",
    "sdf_capsule",
    "sdf_ellipse",
    "sdf_star",
    "sdf_polygon",
    "sdf_ring",
    "sdf_arc",
    "diffusion_curve",
    "bezier",
    "gaussian2d",
    "fbm_ridge",
    "noise_field",
    "text",
    "sdf3d_sphere",
    "sdf3d_box",
    "sdf3d_rbox",
    "sdf3d_torus",
    "sdf3d_cylinder",
    "sdf3d_capsule",
    "sdf3d_cone",
    "sdf3d_plane",
}

VALID_BLENDS = {"normal", "multiply", "screen", "overlay", "add", "soft_light"}
VALID_TEXTURES = {"none", "leather", "metal", "marble", "carbon", "water", "wood", "fabric"}
VALID_TONEMAPS = {"none", "aces", "reinhard"}
VALID_MODES = {"2d", "3d"}
VALID_SKIES = {"studio", "white_studio", "sunset", "cyber", "night", "daylight", "stadium", "meadow", "none"}
VALID_PATTERNS = {"none", "soccer", "checker", "stripes", "grid", "grass", "turf", "meadow"}
VALID_QUALITIES = {"ultra_fast", "balanced", "studio_max"}


def gax_syntax_reference() -> str:
    """Return a compact, canonical `.gax` IR grammar reference for LLMs and agents."""
    return (
        "GAX IR (2D Cartesian [-1,1] y-up, higher z draws ON TOP; or 3D Raymarching PBR with META mode=3d):\n"
        "Directives: META width= height= mode=2d|3d quality=ultra_fast|balanced|studio_max sky=studio|white_studio|sunset|cyber|night gi=0..2 tonemap=none|aces|reinhard exposure= dof= focus_z= bloom= | "
        "CAM pos=x,y,z look_at=x,y,z fov=38 (3D mode) | P 0:#hex ... | "
        "M 0:rough=,metal=,elev=,opacity=,bevel=,tex=none|leather|metal|marble|carbon|water|wood|fabric,bump=,tex_scale=,ior=,transmission=,pattern=none|soccer|checker|stripes|grid | "
        "L 0:x=,y=,z=,color=,intensity=,kind=point|directional | "
        "N <id> z=<num> type=<prim> tx= ty= rot= fill= fill2= mat= blend=normal|multiply|screen|overlay|add|soft_light\n"
        "2D Primitives (16): bg_grad(fill,fill2,angle), sdf_circle(r), sdf_ring(r,thickness), "
        "sdf_arc(r,thickness,start_deg,end_deg), sdf_box(w,h), sdf_rbox(w,h,corner), "
        "sdf_capsule(ax,ay,bx,by,r), sdf_ellipse(rx,ry), sdf_star(r,inner,points), "
        "sdf_polygon(points=[[x,y],...]), bezier(ax,ay,bx,by,cx,cy,width), "
        "diffusion_curve(ax,ay,bx,by,cx,cy,fill,fill2,blur), gaussian2d(sx,sy), fbm_ridge, noise_field, text(content,size).\n"
        "3D Primitives (8): sdf3d_sphere(r), sdf3d_box(sx,sy,sz), sdf3d_rbox(sx,sy,sz,corner), "
        "sdf3d_torus(r,tube), sdf3d_cylinder(r,h,corner), sdf3d_capsule(ax,ay,az,bx,by,bz,r), "
        "sdf3d_cone(r,h), sdf3d_plane(ny,offset) with px=,py=,pz=,rot_x=,rot_y=,rot_z=,scale=.\n"
        "Modifiers: csg=union|smooth_union|subtract|intersect csg_target=<id> csg_k=, mirror_x=true.\n"
        "Refinements: prefer patch_gax (SET/MOVE/ROTATE/ADD/DEL) for small tweaks."
    )


def _check_finite(v: float, name: str) -> float:
    if not math.isfinite(v):
        raise ValueError(f"Non-finite float in {name}: {v}")
    return v


def _reject_ctrl_chars(v: str, name: str) -> str:
    if "\r" in v or "\n" in v or "\x00" in v:
        raise ValueError(f"Control characters (CR/LF/NUL) are not allowed in {name}.")
    return v


class SceneMeta(BaseModel):
    title: str = ""
    width: int = Field(default=1024, ge=MIN_DIM, le=MAX_DIM)
    height: int = Field(default=1024, ge=MIN_DIM, le=MAX_DIM)
    style: str = "default"
    seed: int = 42
    ambient: float = 0.28
    grain: float = 0.0
    vignette: float = 0.0
    bloom: float = 0.0
    background: str = "#0b1020"
    tonemap: str = "none"
    exposure: float = 1.0
    dof: float = 0.0
    focus_z: float = 0.5
    bloom_threshold: float = 0.72
    mode: str = "2d"
    sky: str = "studio"
    gi: float = 0.0
    quality: str = "balanced"

    @field_validator("style", "background", "tonemap", "mode", "sky", "quality")
    @classmethod
    def _no_ctrl_meta(cls, v: str, info) -> str:
        return _reject_ctrl_chars(v, f"meta.{info.field_name}")

    @field_validator("ambient", "grain", "vignette", "bloom", "exposure", "dof", "focus_z", "bloom_threshold", "gi")
    @classmethod
    def _finite_meta(cls, v: float, info) -> float:
        return _check_finite(v, f"meta.{info.field_name}")


class Camera3D(BaseModel):
    pos: list[float] = Field(default_factory=lambda: [0.0, 1.15, 2.8])
    look_at: list[float] = Field(default_factory=lambda: [0.0, 0.25, 0.0])
    fov_deg: float = 38.0

    @field_validator("fov_deg")
    @classmethod
    def _finite_fov(cls, v: float) -> float:
        return _check_finite(v, "camera.fov_deg")

    @field_validator("pos", "look_at")
    @classmethod
    def _check_vec3(cls, v: list[float], info) -> list[float]:
        if len(v) != 3:
            raise ValueError(f"camera.{info.field_name} must have exactly 3 floats.")
        return [_check_finite(float(c), f"camera.{info.field_name}") for c in v]


class Transform2D(BaseModel):
    tx: float = 0.0
    ty: float = 0.0
    rot_deg: float = 0.0
    sx: float = 1.0
    sy: float = 1.0
    polar_r: Optional[float] = None
    polar_theta_deg: Optional[float] = None

    @field_validator("tx", "ty", "rot_deg", "sx", "sy")
    @classmethod
    def _finite_tr(cls, v: float, info) -> float:
        return _check_finite(v, f"transform.{info.field_name}")

    @field_validator("polar_r", "polar_theta_deg")
    @classmethod
    def _finite_polar(cls, v: Optional[float], info) -> Optional[float]:
        if v is None:
            return None
        return _check_finite(v, f"transform.{info.field_name}")


class MaterialDef(BaseModel):
    roughness: float = 0.45
    metallic: float = 0.0
    elevation: float = 0.2
    emissive: float = 0.0
    opacity: float = 1.0
    bevel: float = 0.04
    texture: str = "none"
    bump: float = 0.0
    tex_scale: float = 8.0
    ior: float = 1.5
    transmission: float = 0.0
    pattern: str = "none"

    @field_validator("roughness", "metallic", "elevation", "emissive", "opacity", "bevel", "bump", "tex_scale", "ior", "transmission")
    @classmethod
    def _finite_mat(cls, v: float, info) -> float:
        return _check_finite(v, f"material.{info.field_name}")


class LightDef(BaseModel):
    x: float = 0.35
    y: float = 0.55
    z: float = 0.85
    color: str = "#ffffff"
    intensity: float = 1.0
    radius: float = 1.2
    kind: str = "point"

    @field_validator("x", "y", "z", "intensity", "radius")
    @classmethod
    def _finite_light(cls, v: float, info) -> float:
        return _check_finite(v, f"light.{info.field_name}")


class CsgDef(BaseModel):
    op: str = "none"
    target: Optional[str] = None
    k: float = 0.0
    repeat_x: float = 0.0
    repeat_y: float = 0.0
    mirror_x: bool = False

    @field_validator("k", "repeat_x", "repeat_y")
    @classmethod
    def _finite_csg(cls, v: float, info) -> float:
        return _check_finite(v, f"csg.{info.field_name}")


class LayoutDef(BaseModel):
    relation: str = ""
    target: str = ""
    gap: float = 0.04

    @field_validator("gap")
    @classmethod
    def _finite_gap(cls, v: float) -> float:
        return _check_finite(v, "layout.gap")


class NodeDef(BaseModel):
    id: str
    parent: Optional[str] = None
    z: float = 0.0
    transform: Transform2D = Field(default_factory=Transform2D)
    type: str
    params: dict[str, Any] = Field(default_factory=dict)
    csg: Optional[CsgDef] = None
    fill: Optional[str] = None
    fill2: Optional[str] = None
    grad_angle_deg: float = 0.0
    material: Optional[int] = None
    layout: Optional[LayoutDef] = None
    softness: float = 0.008
    label: str = ""
    visible: float = 1.0
    blend: str = "normal"

    @field_validator("z", "grad_angle_deg", "softness", "visible")
    @classmethod
    def _finite_node(cls, v: float, info) -> float:
        return _check_finite(v, f"node.{info.field_name}")

    @model_validator(mode="after")
    def _check_node(self) -> "NodeDef":
        if not self.id.strip():
            raise ValueError("Node id cannot be empty.")
        _reject_ctrl_chars(self.id, "node.id")
        if self.parent is not None:
            _reject_ctrl_chars(self.parent, "node.parent")
        if self.fill is not None:
            _reject_ctrl_chars(self.fill, "node.fill")
        if self.fill2 is not None:
            _reject_ctrl_chars(self.fill2, "node.fill2")
        if self.type == "sdf_polygon":
            pts = self.params.get("points", [])
            if isinstance(pts, list) and len(pts) > MAX_POLY_VERTS:
                raise ValueError(f"Node '{self.id}' polygon exceeds max {MAX_POLY_VERTS} vertices.")
        return self


class SceneGraph(BaseModel):
    meta: SceneMeta = Field(default_factory=SceneMeta)
    palette: list[str] = Field(default_factory=list)
    materials: list[MaterialDef] = Field(default_factory=list)
    lights: list[LightDef] = Field(default_factory=list)
    nodes: list[NodeDef] = Field(default_factory=list)
    camera: Optional[Camera3D] = None

    @model_validator(mode="after")
    def _validate_dag_and_bounds(self) -> "SceneGraph":
        if len(self.nodes) > MAX_NODES:
            raise ValueError(f"Too many nodes: {len(self.nodes)} > {MAX_NODES}")
        if len(self.palette) > MAX_PALETTE:
            raise ValueError(f"Palette too large: {len(self.palette)} > {MAX_PALETTE}")
        if len(self.materials) > MAX_MATERIALS:
            raise ValueError(f"Too many materials: {len(self.materials)} > {MAX_MATERIALS}")
        if len(self.lights) > MAX_LIGHTS:
            raise ValueError(f"Too many lights: {len(self.lights)} > {MAX_LIGHTS}")

        ids: dict[str, NodeDef] = {}
        for n in self.nodes:
            if n.id in ids:
                raise ValueError(f"Duplicate node id '{n.id}'.")
            ids[n.id] = n

        # Parent DAG cycle check
        for n in self.nodes:
            if n.parent:
                if n.parent not in ids:
                    raise ValueError(f"Node '{n.id}' references missing parent '{n.parent}'.")
                seen = {n.id}
                cur: Optional[str] = n.parent
                while cur is not None:
                    if cur in seen:
                        raise ValueError(f"Cycle detected in parent hierarchy at '{cur}'.")
                    seen.add(cur)
                    cur = ids[cur].parent

        # Layout target cycle check
        for n in self.nodes:
            if n.layout and n.layout.target and n.layout.target in ids:
                seen = {n.id}
                cur = n.layout.target
                while cur and cur in ids:
                    if cur in seen:
                        raise ValueError(f"Cycle detected in layout hierarchy at '{cur}'.")
                    seen.add(cur)
                    nxt = ids[cur].layout
                    cur = nxt.target if nxt and nxt.target else ""

        return self

    def to_native_json(self) -> str:
        return self.model_dump_json()
