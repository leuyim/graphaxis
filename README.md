# GraphAxis

**Cartesian, graph-indexed, zero-diffusion graphics engine for LLMs.**

*Developed by [Dim Works](https://www.dimworks.org)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Rust + wgpu](https://img.shields.io/badge/Core-Rust%20%2B%20wgpu%20Vulkan-orange.svg)](crates/graphaxis-core)
[![CI](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml/badge.svg)](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/leuyim/graphaxis)](https://github.com/leuyim/graphaxis/releases)
[![Made by Dim Works](https://img.shields.io/badge/Made%20by-Dim%20Works-0ea5e9.svg)](https://www.dimworks.org)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-leuyim-graphaxis-fb464d5b/badge.svg)](https://www.tensorblock.co/mcp/servers/github-leuyim-graphaxis-fb464d5b)


**[Español](README.es.md)** · [IR Spec](spec/GRAPH_IR_v1.md) · [Expert Pack Spec](spec/EXPERT_PACK_v1.md) · [SVG vs `.gax` Benchmark](docs/BENCHMARK_SVG_VS_GAX.md) · [Security](SECURITY.md) · [HF Spaces](docs/HUGGINGFACE_SPACES.md) · [MCP Directories](docs/MCP_DIRECTORIES.md)

GraphAxis gives **any LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, FastAPI gateways, OpenAI) a deterministic **normalized centered Cartesian canvas** (`x, y ∈ [-1, 1]`, depth `z ∈ [0, 1]`) backed by a fast **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + NumPy fallback** engine. Instead of running heavy 12–24 GB diffusion models, LLMs emit compact mathematical graphs (`.gax`), `MODE 3D` PBR scenes, differential `PATCH` commands, or pure-Rust **2D Gaussian Splatting** atoms that render in **~2–6 ms on GPU (2D)** or **~11–179 ms on CPU (0 MB VRAM)** while outputting **RGB, Depth, Normals, Masks, SVG, and live Timelapse GIFs**.

---

## Visual Showcase

| Atmospheric Sunset (`fbm_ridge` + `noise_field`) | Marketing Poster (`swiss_vector` · WCAG 8.56) |
| :---: | :---: |
| ![Cyber Sunset](docs/assets/cyber_sunset.png) | ![Marketing Poster](docs/assets/marketing_poster.png) |

| Architecture Diagram (multiline + SVG export) | Bilateral Symmetry (`mirror_x` on `x=0`) |
| :---: | :---: |
| ![Tech Diagram](docs/assets/tech_diagram.png) | ![Pixel Sprite](docs/assets/pixel_sprite.png) |

### What a `.gax` Graph Actually Looks Like

Here is the real 11-line scene (`05_sdf_sculpture`) using `smooth_union`, `subtract`, `oklch`/hex palettes, 2D Gaussian aura, and 2.5D Blinn-Phong lighting:

```gax
META title="CSG 2.5D Sculpture" width=1024 height=1024 style=cinematic_3d seed=99 ambient=0.22 vignette=0.25 grain=0.01 bloom=0.4 background=#090d16
P 0:#090d16 1:#1e293b 2:#f97316 3:#ec4899 4:#38bdf8 5:#f8fafc
M 0:rough=0.9,elev=0.0 1:rough=0.16,metal=0.65,elev=0.85,bevel=0.18 2:rough=0.22,metal=0.4,elev=0.65,bevel=0.14 3:rough=0.15,elev=0.2,emissive=0.75
L 0:x=-0.55,y=0.65,z=0.95,color=5,intensity=1.4,radius=1.8,kind=point 1:x=0.65,y=-0.35,z=0.75,color=4,intensity=1.1,radius=1.6,kind=point
N bg z=0.0 type=bg_grad fill=0 fill2=1 angle=-45 mat=0
N aura z=0.08 type=gaussian2d tx=0.0 ty=0.0 sx=0.62 sy=0.62 amplitude=0.38 fill=3 mat=3
N core z=0.3 type=sdf_circle tx=-0.16 ty=0.0 r=0.40 fill=2 fill2=3 angle=35 mat=1
N blend_orb z=0.35 type=sdf_circle tx=0.28 ty=0.12 r=0.28 fill=4 fill2=3 angle=-45 mat=1 csg=smooth_union csg_target=core csg_k=0.26
N carve_base z=0.1 type=sdf_circle tx=0.0 ty=-0.34 r=0.18 fill=0 mat=0 visible=0.0
N pedestal z=0.45 type=sdf_rbox tx=0.0 ty=-0.46 w=1.05 h=0.22 corner=0.08 fill=4 fill2=1 angle=-90 mat=2 csg=subtract csg_target=carve_base
N ring_accent z=0.6 type=sdf_star tx=0.0 ty=0.58 r=0.12 inner=0.48 points=5 fill=5 mat=3
```

And surgical differential edits take **< 7 ms** without regenerating the image:
```text
SET core r=0.45 fill="oklch(0.72 0.19 45)"
MOVE ring_accent dy=-0.05
ROTATE pedestal deg=8
```

#### Rendered 4-Channel Output (Zero Extra Cost: RGB + Depth + Normals + Masks)
![SDF Sculpture 4-Channel Output](docs/assets/sdf_sculpture_channels.png)

### Non-Destructive Hybrid Editing (Zero SAM / Zero GroundingDINO)
![Before and After Non-Destructive OKLCH Edit](docs/assets/edit_before_after.png)

### Live Node-by-Node Streaming Timelapse
<p align="center"><img src="docs/assets/timelapse.gif" alt="GraphAxis Timelapse" width="320"></p>

---

## What's New in `v1.0.1` — Hybrid Mathematical WOW Engine (`0 MB VRAM`)

#### `MODE 3D` PBR Raymarching (Cook-Torrance GGX, IQ Soft Shadows, SDF AO, Reflections & Fresnel Glass)
| Exact Icosahedral Soccer Ball (`149.6 ms` CPU) | Chrome + Torus + Emissive Reflections (`163.5 ms` CPU) |
| :---: | :---: |
| ![3D PBR Soccer Ball](docs/assets/studio_3d_soccer.png) | ![3D PBR Sculpture](docs/assets/studio_3d_sculpture.png) |

#### Zero-Noise Radiance Cascades Global Illumination (`2D` & `3D`)
| 2D Radiance Cascades GI (`28.6 ms` CPU) | 3D Colored Bounce GI (`179.0 ms` CPU) |
| :---: | :---: |
| ![2D Radiance Cascades GI](docs/assets/radiance_gi_2d.png) | ![3D Colored Bounce GI](docs/assets/radiance_gi_3d.png) |

#### Cinema HDR (`diffusion_curve` + ACES + Bokeh DoF + Bloom)
<p align="center"><img src="docs/assets/studio_cinema_hdr.png" alt="Studio Cinema HDR" width="380"></p>

#### Pure-Rust Tile-Based 2D Gaussian Splatting (`fit_image_to_2dgs` / `compose_2dgs_scene` / `recolor_oklch`, `0 PyTorch / 0 CUDA`)
![2D Gaussian Splatting Comparison](docs/assets/splat2d_v100.png)

#### Pure-Rust `.obj` / `.glb` AABB BVH PBR Mesh Raytracer + HDRI (`v1.2.0`, `0 MB VRAM`)
<p align="center"><img src="docs/assets/mesh3d_bvh_pbr.png" alt="Mesh3D BVH PBR Torus Knot" width="420"></p>

```python
from graphaxis import (
    AtomPlacement, MeshCamera, MeshMaterial, VisualAtomStore,
    compose_2dgs_scene, fit_image_to_2dgs, generate_torus_knot_glb, render_2dgs, render_mesh_bytes,
)

# 1. Fit any image into resolution-independent 2D Gaussians on CPU (~477 ms, PSNR 36.5 dB, SSIM 0.977)
atom, _ = fit_image_to_2dgs(rgba, n_gaussians=1500, steps=120, max_dim=256)
recolored = atom.recolor_oklch("#10b981", strength=0.88, source_hex="#f97316", tolerance=0.32)
out_512 = render_2dgs(recolored, width=512, height=512)  # ~11.2 ms on CPU!

# 2. Register & compose reusable 2DGS assets from Qdrant with shadows + OKLCH recolor + lighting
with VisualAtomStore() as store:
    store.register_2dgs_image("catalog/item", rgba, name="product orb", tags=["product"])
    comp = compose_2dgs_scene([AtomPlacement(atom_id="catalog/item", dx=-0.2, scale=0.6, drop_shadow=True)], store=store)

# 3. Raytrace any .obj / .glb mesh with AABB BVH + albedo texture + panoramic HDRI (< 100 ms, 0 VRAM!)
glb = generate_torus_knot_glb(tubular_segments=128, radial_segments=24)
mesh_res = render_mesh_bytes(glb, "glb", width=640, height=640, camera=MeshCamera(), material=MeshMaterial())
```

---

## Modular Photo-Realism Cascade (`D → C → B → A`) & Reality Modules (`v1.4.0`)

GraphAxis stays **100% deterministic and `0 MB VRAM` in its core**, while letting you plug in **any** FLUX / SD-Turbo / Klein / ComfyUI / A1111 / OpenAI-compatible micro-refiner, **LoRA adapters**, **Qdrant 2DGS atoms**, or **parametric `.glb`/`.obj` meshes** through one automatic fallback cascade ([REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md)):

- **Path D** — Parametric 3D BVH PBR (`RGB + Depth + Normals + Masks`) → optional 1–4 step refiner + LoRA → crisp text re-stamp.
- **Path C** — Qdrant `VisualAtomStore` verified 2DGS composition (`0 VRAM`).
- **Path B** — `.gax` Director → optional micro-refiner + LoRA → crisp text re-stamp.
- **Path A** — Guaranteed `0 VRAM` pure-Rust fallback (reusing Stage-D geometry buffers in `0 ms` if a refiner fails), enhanced with wrap-diffuse **Subsurface Scattering (SSS)**, world-space **stone/grain micro-detail**, and **`golden_hour` / `blue_hour`** skies.

#### Official Built-In Landmark Modules (`0 MB VRAM`, Pure-Rust BVH PBR Path A)

| `arcos_queretaro` (Querétaro, Mexico · `185.4 KiB`) | `eiffel_tower` (Paris, France · `682.4 KiB`) |
| :---: | :---: |
| <img src="docs/assets/reality_arcos_queretaro.png" alt="Los Arcos de Querétaro" width="420"> | <img src="docs/assets/reality_eiffel_tower.png" alt="Tour Eiffel Paris" width="260"> |
| `800×520` CPU: **`40.27 ms` (`ultra_fast`)** · **`55.08 ms` (`balanced`)** · **`75.10 ms` (`studio_max`)** | `640×800` CPU: **`40.99 ms` (`ultra_fast`)** · **`54.04 ms` (`balanced`)** · **`77.07 ms` (`studio_max`)** |

```python
from graphaxis import LoraAdapter, PhotoRealismCascade, RefinerConfig, UniversalPhotoRefiner

# 1. Zero-VRAM standalone mode (automatically falls back to Path A pure-Rust BVH PBR)
cascade = PhotoRealismCascade()
res_a = cascade.render(module_id="arcos_queretaro", preset="golden_hour", width=800, height=520)

# 2. Plug in FLUX / SD-Turbo / ComfyUI + LoRA (uses Path D, falls back cleanly to C -> B -> A on error)
refiner = UniversalPhotoRefiner(
    RefinerConfig(
        provider="a1111",
        base_url="http://127.0.0.1:7860",
        steps=4,
        strength=0.40,
        loras=[LoraAdapter(name="arcos_queretaro_cantera_v1", weight=0.78, trigger="pink cantera stone")],
    )
)
res_d = PhotoRealismCascade(refiner=refiner).render(module_id="arcos_queretaro", preset="golden_hour")
```

Want to contribute the **Eiffel Tower**, **Chichén Itzá**, or custom product/portrait modules? See [spec/REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md).

---

## Measured Benchmarks

Measured on **`AMD Radeon 890M Graphics (RADV GFX1150)`** (Vulkan) + 24-thread CPU (`01_cyber_sunset`, `v0.2.3`, steady-state cached pipeline including all 4 output channels `RGB + Depth + Normals + Masks`):

| Resolution | `rust-wgpu` (Vulkan GPU) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **2.08 ms** (~480 FPS) | 19.17 ms | 229.57 ms |
| **1024 × 1024** | **5.99 ms** (~167 FPS) | 72.62 ms | — |

> Zero CUDA, zero PyTorch, zero Docker required. `graphaxis` automatically selects `rust-wgpu` → `rust-cpu` → `python-numpy` and supports `--device auto|gpu|cpu|npu` (`npu` routes auxiliary ONNX ML workloads while rendering stays on GPU/CPU).

### `v1.3.0` Configurable Quality Profiles & Caching Benchmarks (`0 MB VRAM`, `640×640` CPU)

Select speed/quality everywhere via `GRAPHAXIS_QUALITY=ultra_fast|balanced|studio_max`, `META quality=...`, `GraphAxisConfig.from_preset(...)`, FastAPI (`GET /v1/config` + `quality` param), or MCP:

| Workload (`640×640` CPU) | `ultra_fast` (Speedup / SSIM / PSNR) | `balanced` (Speedup / SSIM / PSNR) | `studio_max` |
| :--- | :---: | :---: | :---: |
| **Mesh3D BVH PBR** (`6,144` tris) | **32.99 ms** (`1.85×` · `0.9894` · `39.80 dB`) | **42.29 ms** (`1.44×` · `0.9925` · `40.23 dB`) | 60.86 ms |
| **2D Radiance Cascades GI** (`neon_gi_2d`) | **22.26 ms** (`1.20×` · `0.9980` · `51.33 dB`) | **24.45 ms** (`1.09×` · `0.9982` · `52.94 dB`) | 26.68 ms |
| **3D GI Bounce** (`gi_color_bleed_3d`) | **110.65 ms** (`1.26×` · `0.9792` · `31.89 dB`) | **134.97 ms** (`1.03×` · `0.9993` · `51.41 dB`) | 138.90 ms |
| **3D Glass/Chrome** (`chrome_glass_sculpture`) | **114.56 ms** (`1.15×` · `0.9808` · `32.85 dB`) | **124.81 ms** (`1.05×` · `0.9944` · `39.55 dB`) | 131.20 ms |
| **3D PBR Soccer Ball** (`soccer_ball_3d`) | **91.74 ms** (`1.07×` · `0.9781` · `31.08 dB`) | **95.14 ms** (`1.03×` · `0.9957` · `41.41 dB`) | 98.02 ms |
| **Bounded Engine LRU Cache Hit** | **0.94 – 1.53 ms** (deep-copy isolated) | **0.94 – 1.53 ms** | **0.94 – 1.53 ms** |

```bash
# Env defaults for FastAPI / MCP / CLI / Python
export GRAPHAXIS_QUALITY=ultra_fast        # ultra_fast | balanced | studio_max | custom
export GRAPHAXIS_CACHE_ENTRIES=32          # bounded LRU render cache (0..256)
export GRAPHAXIS_DEVICE=auto               # auto | gpu | cpu | npu | numpy
```

### `v1.0.1` Hybrid WOW Engine Baseline (`0 MB VRAM`, `640×640` / `512×512`)
| Engine Feature | Resolution | Measured CPU Time | Quality |
| :--- | :---: | :---: | :---: |
| **2D Radiance Cascades GI** (`gi_neon_studio/neon_gi_2d`) | 640 × 640 | **28.6 ms** | Zero noise |
| **Cinema HDR + `diffusion_curve` + Bloom** (`studio_cinema`) | 640 × 640 | **35.7 ms** | ACES Filmic |
| **`MODE 3D` PBR Soccer Ball** (`studio_3d/soccer_ball_3d`) | 640 × 640 | **149.6 ms** | Exact icosahedron |
| **`MODE 3D` Chrome/Torus Reflections** (`chrome_glass_sculpture`) | 640 × 640 | **163.5 ms** | 1-bounce PBR |
| **3D Colored Bounce GI** (`gi_neon_studio/gi_color_bleed_3d`) | 640 × 640 | **179.0 ms** | 6-dir hemisphere |
| **Pure-Rust 2DGS Fit** (`1,500` Gaussians, `120` steps) | 256 → 512 | **477.1 ms fit / 11.2 ms render** | **PSNR 36.51 dB · SSIM 0.9768** |

### Token Economy & Fault Tolerance: Raw SVG vs `.gax` IR ([Full Report](docs/BENCHMARK_SVG_VS_GAX.md))
| Metric | Raw SVG | GraphAxis `.gax` IR |
| :--- | :---: | :---: |
| **Average tokens (5 canonical scenes)** | baseline | **32.7% fewer tokens** (up to **54.3%** on diagrams) |
| **Surgical 3-line edit (`PATCH` vs full regen)** | 607 tokens | **26 tokens (95.7% fewer)** |
| **LLM defect recovery (10 adversarial cases)** | 0% (strict XML) | **90%** (Auto-Healer) |
| **Channels per render** | 1 (RGB) | **4 aligned (RGB + Depth + Normals + Masks)** |

Reproduce anytime with `graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md` (or add `--provider ollama --model qwen2.5:14b` for live local LLM head-to-head).

---

## Honest Comparison vs FLUX / GroundingDINO / SAM

| Capability | GraphAxis (Zero-Diffusion Core) | FLUX + GroundingDINO + SAM |
| :--- | :--- | :--- |
| **Marketing posters, Ads, UI, diagrams, pixel art, SVG** | **Winner** — exact text/logos, WCAG verified, 2–7 ms render | Slower, inconsistent small text/logos |
| **Non-destructive local edits** *(OKLCH recolor, bokeh, harmonic fill, warp, overlays)* | **Winner** — ~30–50 ms, untouched pixels **100% bit-identical** | 15s–minutes, risks altering untouched areas |
| **Surgical edits** *(move/recolor node by ID)* | **Winner** — `PATCH` in **< 7 ms** | Full re-diffusion |
| **Deterministic spatial understanding** *(above/below/inside/occlusion/symmetry)* | **Winner** — exact math, zero hallucinations | Requires heavy VLM |
| **Photorealistic human/DSLR synthesis from scratch** | **Modular `D → C → B → A` Cascade ([spec](spec/REALITY_MODULE_v1.md))** — attach a 2–4 step FLUX/SD-Turbo refiner + LoRA + `RealityModule` guided by exact `Depth + Normals + Masks` (falls back cleanly to `0 VRAM` Path A when offline) | **Winner standalone** (at higher VRAM & weaker pose/text control) |
| **Memory footprint** | **~50 MB RAM**, 0 GB diffusion VRAM | 12–24 GB VRAM |

---

## 7 Unified Pillars

1. **Cartesian IR (`.gax`) + Relative Layout + Auto-Healer** — centered `[-1, 1]` + `z`, `Mat3x3` nesting, lossless `.gax` round-trip, polar helpers, OKLCH/hex palette, `below`/`center_in`/`mirror_x`, differential `PATCH`, Markdown-fence stripping, and **15-cycle stability hardening + 5-cycle OWASP Top 10** (`128` pytest + `9` Rust unit tests passing, `0 eval`, `0` unsafe sinks).
2. **Dual `graph2img` Renderer (`rust-wgpu` / `rust-cpu` / `python-numpy`)** — **16 2D primitives** (including `sdf_ring`, `sdf_arc`, `diffusion_curve`), **8 3D PBR raymarching primitives** (`MODE 3D` Cook-Torrance GGX, IQ soft shadows, SDF AO, reflections & Fresnel glass refraction), **zero-noise 2D/3D Radiance Cascades GI**, HDR ACES/Reinhard + Bokeh DoF + Bloom, **6 blend modes**, **7 procedural PBR textures + bump**, embedded DejaVu fonts, XML-safe SVG & GIF timelapse, and **4 aligned channels (`RGB + Depth + Normals + Masks`)**.
3. **Pure-Rust 2DGS + `img2graph` + Non-Destructive Editor** — tile-based `16×16` **2D Gaussian Splatting** rasterizer & differentiable Adam optimizer (`fit_image_to_2dgs` / `render_2dgs` / `composite_2dgs_atom` / `.recolor_oklch`), Lab+XY region segmentation (no SAM/DINO), `SSIM / PSNR / Delta-E` verification, selective OKLCH recolor (`source_color` + `tolerance`), `relight`, `replace_bg`, bokeh, harmonic inpaint, warp, and overlays.
4. **Deterministic Understanding & Dual Verifier** — exact Cartesian bboxes, pairwise spatial relations, bilateral X symmetry, `occluded_by` identification, `summarize_for_llm()`, style-calibrated anti-FP/anti-FN `DualVerifier`, and `RefinementSession` with automatic *Best-So-Far* rollback.
5. **9 Built-In Expert Packs (`.gpack`)** — lightweight (<500 KB), training-free domain packs with stackable weights, injection-safe macros, Style DNA (`marketing_ui`, `tech_diagrams`, `illustration_landscape`, `pixel_art`, `photo_editor`, `vector_icons`, `studio_cinema`, `studio_3d`, `gi_neon_studio`), plus `create-expert` from images or SVGs.
6. **Qdrant Visual Graph-RAG & `VisualAtomStore`** — Named Vectors (`semantic` + `structural`), curated verified `gax_3d`, `gax_2d`, and `gs2d` reusable atoms, automatic cascade **`qdrant-server` (SSRF-guarded) → `qdrant-embedded` → `stateless`**, anti-poisoning gate (`verified=True` only), and hybrid vector + token search.
7. **Universal LLM Adapter, OpenAI Drop-In API, 13-Tool MCP Server & Live Web Studio** — REST routes including `/v1/atoms`, `/v1/graph/fit_2dgs`, `/v1/graph/compose_2dgs`, `/v1/graph/render_mesh3d`, `/v1/graph/refine`, `/v1/graph/select_regions`, `/v1/reality/modules`, and `/v1/reality/render`; **13 MCP tools** (adding `render_reality_module`).
8. **All 3 Next-Gen Pillars + Configurable Speed/Quality (`v1.1.0 – v1.3.0`)** — (1) Optional `HybridDirectorPipeline` (`RGB + Depth + Normals + Masks` → 1–4 step refiner via `comfyui`/`a1111`/`openai-compatible`/`custom` → crisp text re-stamp) + zero-SAM `select_regions_semantic`; (2) Qdrant 2DGS Scene Composer (`register_2dgs_image` + `compose_2dgs_scene` with shadows, OKLCH recolor, lighting); (3) Pure-Rust `.obj`/`.glb` AABB BVH PBR Mesh Raytracer + albedo texture + panoramic HDRI + FNV-1a BVH cache (`32.99 ms` `ultra_fast` / `60.86 ms` `studio_max` for `6,144` tris at `640×640`, `0 VRAM`); (4) Unified `GraphAxisConfig` presets (`ultra_fast`/`balanced`/`studio_max`/`custom`), `META quality=...`, `GRAPHAXIS_QUALITY`, bounded LRU `RenderResult` cache (`~1 ms` hit), and `GET /v1/config`.

---

## 60-Second Quickstart

### Option A — Prebuilt Wheels (No Rust Required — 5 seconds)
Starting with `v0.2.4`, GitHub Releases ship prebuilt `cp310-abi3` wheels (compatible with Python **3.10 – 3.14**) for **Linux `x86_64`**, **Linux `aarch64`**, **macOS `arm64`**, and **Windows `x64`**:
```bash
# Download the wheel matching your OS/arch from:
# https://github.com/leuyim/graphaxis/releases/latest
pip install graphaxis-1.4.1-cp310-abi3-*.whl "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9"
```

### Option B — Docker / Hugging Face Spaces (One Command)
```bash
docker compose up --build
# Open http://127.0.0.1:7860
```
See [docs/HUGGINGFACE_SPACES.md](docs/HUGGINGFACE_SPACES.md) to deploy the free CPU Web Studio on Hugging Face Spaces in 1 minute.

### Option C — Build From Source
```bash
git clone https://github.com/leuyim/graphaxis.git
cd graphaxis
python3 -m venv .venv && source .venv/bin/activate
pip install maturin && pip install -e ".[qdrant,server,dev]"
maturin develop --release
```

### Run Instant Demos & Hardware Check (no LLM required)
```bash
graphaxis devices
graphaxis demo --out-dir demo_out
graphaxis bench --sizes 512,1024
```

### Generate with Any LLM (`Ollama`, `llama.cpp`, `vLLM`, `OpenAI`, `FastAPI`)
```bash
# Ollama local
graphaxis gen "atardecer sobre montañas con reflejo en agua" \
  -o sunset.png --provider ollama --model qwen2.5:14b --expert illustration_landscape:1.0

# Any OpenAI-compatible endpoint (llama.cpp, vLLM, LM Studio, FastAPI gateway, OpenAI)
graphaxis gen "vertical launch banner with CTA" \
  -o banner.png --provider openai-compatible --base-url http://127.0.0.1:8080/v1 \
  --model my-model --expert marketing_ui:1.0 --channels --svg
```

### Edit, Decompose, Import SVG, Understand & Build Expert Packs
```bash
graphaxis svg2gax icon.svg -o icon.gax --preview icon.png
graphaxis create-expert my_icons --name "My Icons" --from-dir ./svgs -o ./experts/my_icons
graphaxis edit photo.png -o edited.png --recolor center:#ec4899 --bokeh foreground
graphaxis img2graph photo.png -o scene.gax --mode hybrid --n-primitives 48 --preview recon.png
graphaxis understand scene.gax
graphaxis experts list
graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md
```

---

## Plug-and-Play Ecosystem Integrations

### MCP Server (`Claude Desktop` / `Cursor` / `Windsurf` / `Smithery`)
Includes ready-to-use [`smithery.yaml`](smithery.yaml), [directory snippets](docs/MCP_DIRECTORIES.md), and MCP directory listings ([Glama MCP Directory](https://glama.ai/mcp/servers) · [Smithery](https://smithery.ai)):
```json
{
  "mcpServers": {
    "graphaxis": {
      "command": "graphaxis",
      "args": ["mcp", "--device", "auto", "--memory-path", ".memory"]
    }
  }
}
```

### Open WebUI (Drop-In OpenAI Image Engine)
1. Start GraphAxis: `graphaxis serve --host 127.0.0.1 --port 8787 --device auto`
2. In **Open WebUI → Admin → Settings → Images**:
   - **Image Generation Engine:** `OpenAI`
   - **API Base URL:** `http://127.0.0.1:8787/v1`
   - **Model:** `graphaxis`

### n8n (HTTP Request Node)
`POST http://127.0.0.1:8787/v1/images/generations`
```json
{
  "demo": "02_marketing_poster",
  "size": "864x1080",
  "n": 1
}
```
Or pass `"gax": "META ..."` or `"llm_provider": "ollama", "llm_model": "qwen2.5:14b", "prompt": "..."`.

### Device Control (`auto | gpu | cpu | npu`)
- `--device auto`: picks `rust-wgpu` Vulkan GPU → `rust-cpu` SIMD → `python-numpy`.
- `--device cpu`: 0 MB VRAM/UMA (ideal alongside large local LLMs).
- `--device gpu --gpu-index 0`: explicit Vulkan/WebGPU device.
- `--device npu`: routes optional auxiliary ONNX workloads to NPU providers while keeping SDF/Bezier rendering on GPU/CPU.

---

## Contributing Expert Packs (`.gpack`)

The easiest way to contribute is adding a single self-contained folder under `python/graphaxis/experts/builtin/<your_pack>/` following [EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md) (`expert.yaml` + `macros/*.gax` + `exemplars/*.gax`). Run `pytest -v` to verify every exemplar passes `DualVerifier`.

## License & Author

MIT — developed by **[Dim Works](https://www.dimworks.org)**. See [LICENSE](LICENSE).
