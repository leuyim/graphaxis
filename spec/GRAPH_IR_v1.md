# GraphAxis Intermediate Representation (`GRAPH_IR_v1`)

`GRAPH_IR_v1` is the declarative, centered Cartesian scene graph format shared by:
- The `graph2img` dual renderer (`rust-wgpu`, `rust-cpu`, `python-numpy`)
- The upcoming `img2graph` decomposer and hybrid editor (Phase 2)
- The deterministic Understanding & Verification module (Phase 2)
- Expert Packs (`.gpack`) and Qdrant Visual Graph-RAG (Phase 3)

## 1. Coordinate System (Normalized Centered Cartesian)

- **Origin `(0, 0)`** sits at the exact center of the canvas.
- **Vertical axis `y`**: `[-1.0, +1.0]` from bottom to top (`y = +1` is top edge, `y = -1` is bottom edge).
- **Horizontal axis `x`**: `[-aspect, +aspect]` where `aspect = width / height`. For square canvases, `x ∈ [-1.0, +1.0]`.
- **Pixel ↔ Cartesian mapping** (identical across `rust-wgpu`, `rust-cpu`, and `python-numpy`):
  - `x = ((px + 0.5) / width * 2.0 - 1.0) * aspect`
  - `y = 1.0 - (py + 0.5) / height * 2.0`
- **Depth axis `z`**: `[0.0, 1.0]`. Higher `z` is closer to the camera (painter's order ascending by `z`, stable tie-break by node declaration order).
- **Polar helper `(r, theta_deg)`**: `x = r * cos(rad(theta_deg))`, `y = r * sin(rad(theta_deg))`.
- **Local Cartesian frames**: each node defines a `transform` (`tx, ty, rot_deg, sx, sy`, optional `polar_r, polar_theta_deg`) producing an affine `Mat3x3`. If `parent` is set, `world = parent_world * local`.

## 2. Indexed Tables

1. **Palette (`P`)**: indexed colors (`hex` `#rrggbb` / `#rrggbbaa`, or OKLCH converted to sRGB).
2. **Materials (`M`)**: 2.5D physical shading parameters:
   - `roughness` (`[0, 1]`, default `0.45`)
   - `metallic` (`[0, 1]`, default `0.0`)
   - `elevation` (`[0, 1]`, default `0.2` — drives SDF normal slope & soft drop shadow)
   - `emissive` (`[0, 4]`, default `0.0` — glow intensity)
   - `opacity` (`[0, 1]`, default `1.0`)
   - `bevel` (`> 0`, default `0.06` — smooth edge rounding radius in Cartesian units)
3. **Lights (`L`)**: 2.5D lights:
   - `x, y, z` (Cartesian position; `z > 0` above canvas)
   - `color` (palette index or hex)
   - `intensity` (`[0, 4]`, default `1.0`)
   - `radius` (`> 0`, soft shadow/falloff spread)
   - `kind`: `point` | `directional`
4. **Nodes (`N`)**: ordered scene nodes with:
   - `id` (unique identifier)
   - `parent` (optional parent node id, acyclic DAG required)
   - `z` (depth `[0, 1]`)
   - `transform` (local affine transform)
   - `primitive` (geometry type + params)
   - `csg` (optional boolean/domain operation against `target` or self: `union`, `smooth_union(k)`, `subtract`, `intersect`, `mirror_x`, `repeat(rx, ry)`)
   - `fill` (palette index or hex)
   - `fill2` (optional secondary color for gradients)
   - `grad_angle_deg` (optional gradient angle)
   - `material` (material index)
   - `layout` (optional relative constraint: `below`, `above`, `left_of`, `right_of`, `center_in`, `target`, `gap`)
   - `softness` (anti-alias/feather width, default `0.008`)
   - `label` (optional semantic tag)

## 3. Supported Primitives

| Primitive | Key Parameters | Analytical / Procedural |
|---|---|---|
| `bg_grad` | `angle_deg`, `fill`, `fill2` | Linear gradient backdrop |
| `sdf_circle` | `r` | Exact circle SDF |
| `sdf_box` | `w, h` (half-extents `w/2, h/2`) | Exact box SDF |
| `sdf_rbox` | `w, h, corner` | Exact rounded box SDF |
| `sdf_capsule` | `ax, ay, bx, by, r` | Exact capsule segment SDF |
| `sdf_ellipse` | `rx, ry` | Approximate symmetric ellipse SDF |
| `sdf_star` | `r, inner, points` | Regular N-point star SDF |
| `sdf_polygon` | `points: [[x, y], ...]` | Arbitrary closed polygon SDF (up to 32 verts) |
| `bezier` | `ax, ay, bx, by, cx, cy, width` | Quadratic Bézier stroke SDF |
| `gaussian2d` | `sx, sy, rot_deg, amplitude` | Anisotropic 2D Gaussian splat |
| `fbm_ridge` | `base_y, amp, freq, octaves, seed, ridge` | Procedural ridge/mountain silhouette |
| `noise_field` | `freq, octaves, seed, threshold, mode` | Seeded fBM / mist / water ripple field |
| `text` | `content, size, font, align, box_w, box_h, auto_fit, bold, color` | Crisp embedded-font typography overlay |

## 4. Compact `.gax` Text Syntax

One directive per line; `#` starts a comment:

```text
META title="Sunset" width=1024 height=1024 style=cinematic_3d seed=42 ambient=0.22
P 0:#0b132b 1:#1c2541 2:#ff6b35 3:#ffd166 4:#f4f1de
M 0:rough=0.8,elev=0.0 1:rough=0.25,metal=0.1,elev=0.35,emissive=0.9
L 0:x=0.0,y=0.25,z=0.9,color=3,intensity=1.4,radius=1.2
N sky z=0.0 type=bg_grad fill=0 fill2=1 angle=90 mat=0
N sun z=0.1 type=sdf_circle r=0.28 tx=0 ty=0.18 fill=3 mat=1
N mtn z=0.3 type=fbm_ridge base_y=-0.12 amp=0.34 freq=2.4 octaves=5 seed=7 fill=0 mat=0
```

## 5. Differential `PATCH` Operations

```text
ADD N id=... type=... ...
SET id key=value ...
MOVE id dx=... dy=... [dz=...]
SCALE id factor=... [sx=... sy=...]
ROTATE id deg=...
DEL id
```

## 6. Multi-Channel Output Contract

Every render produces 4 aligned buffers at `height × width`:
- `rgba`: `uint8[H, W, 4]` — sRGB composited image with 2.5D lighting and style post-processing
- `depth`: `float32[H, W]` — normalized depth `[0.0, 1.0]` (`0` background, `1` nearest)
- `normals`: `uint8[H, W, 3]` — tangent/2.5D surface normals mapped `[-1, 1] → [0, 255]`
- `masks`: `uint32[H, W]` — 1-based node index (`0` = background)

## 7. Security & Robustness Bounds (OWASP)

- 100% declarative: **zero `eval`, `exec`, shell calls, or external URL fetches**.
- `width, height ∈ [16, 4096]`
- `max_nodes = 4096`, `max_palette = 256`, `max_materials = 64`, `max_lights = 16`, `max_polygon_verts = 32`
- All floats must be finite (`NaN` / `±Inf` rejected).
- DAG cycle detection enforced on both `parent` and `layout.target` / `csg.target` references.
- Deterministic RNG seeded strictly by `scene.seed`.
