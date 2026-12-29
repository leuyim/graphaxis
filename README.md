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

**[Español](README.es.md)** · [IR Spec](spec/GRAPH_IR_v1.md) · [Expert Pack Spec](spec/EXPERT_PACK_v1.md) · [Reality Module Spec](spec/REALITY_MODULE_v1.md) · [SVG vs `.gax` Benchmark](docs/BENCHMARK_SVG_VS_GAX.md) · [Security](SECURITY.md) · [HF Spaces](docs/HUGGINGFACE_SPACES.md) · [MCP Directories](docs/MCP_DIRECTORIES.md)

GraphAxis gives **any LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, FastAPI gateways, OpenAI, Claude, Cursor) a deterministic **normalized centered Cartesian canvas** (`x, y ∈ [-1, 1]`, depth `z ∈ [0, 1]`) backed by a fast **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + NumPy fallback** engine. Instead of running heavy 12–24 GB diffusion models for every request, LLMs emit compact mathematical graphs (`.gax`), `MODE 3D` PBR scenes, differential `PATCH` commands, pure-Rust **2D Gaussian Splatting** atoms, **`.obj`/`.glb` BVH PBR meshes**, or composable **Reality Modules** that render in **~2–6 ms on GPU (2D)** or **~22–135 ms on CPU (0 MB VRAM)** while outputting **RGB, Depth, Normals, Masks, SVG, and live Timelapse GIFs**.

And when true DSLR photorealism *is* needed, GraphAxis stays 0 VRAM in its core while orchestrating an automatic **`D → C → B → A` fallback cascade** that seamlessly plugs in **FLUX / SD-Turbo / Klein / ComfyUI / A1111**, **LoRA adapters**, **Qdrant 2DGS visual atoms**, or **parametric 3D meshes** — always falling back cleanly to pure deterministic math if an external GPU/refiner is offline.

---

## Table of Contents

1. [Visual Showcase](#visual-showcase)
2. [Architecture & `D → C → B → A` Photo-Realism Cascade](#architecture--d--c--b--a-photo-realism-cascade)
3. [Modular Reality Modules & Official Landmarks (`v1.4.1`)](#modular-reality-modules--official-landmarks-v141)
4. [Plug-and-Play Recipes (0 VRAM, FLUX + LoRA, Qdrant 2DGS, Zero-SAM)](#plug-and-play-recipes)
5. [Configuration & Speed/Quality Profiles (`v1.3.0+`)](#configuration--speedquality-profiles-v130)
6. [Measured Benchmarks](#measured-benchmarks)
7. [Honest Comparison vs FLUX / GroundingDINO / SAM](#honest-comparison-vs-flux--groundingdino--sam)
8. [60-Second Quickstart & CLI Reference](#60-second-quickstart--cli-reference)
9. [REST API Reference (FastAPI & OpenAI Drop-In)](#rest-api-reference)
10. [MCP Server Reference (13 Tools)](#mcp-server-reference-13-tools)
11. [`.gax` Primitives & 9 Built-In Expert Packs](#gax-primitives--9-built-in-expert-packs)
12. [Security & Hardening Summary](#security--hardening-summary)
13. [Contributing (Expert Packs & Reality Modules)](#contributing)
14. [License & Author](#license--author)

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

### Non-Destructive Hybrid Editing (Zero SAM / Zero GroundingDINO · `v1.7.0` Rust Guided Vision)
![Before and After Non-Destructive Soccer Ball Edit](docs/assets/edit_soccer_before_after.png)
![Before and After Non-Destructive OKLCH Edit](docs/assets/edit_before_after.png)

> **New in `v1.8.0` — Pure-Rust Mathematical Embeddings, 1-Bit Binary Quantization (`POPCNT`) & Rayon Vector Search (`0 MB VRAM`):** New `crates/graphaxis-core/src/embed.rs` adds Unicode diacritic folding (`"balón de fútbol"` == `"balon de futbol"`), ~260+ bilingual EN/ES visual-domain concepts, 2-hash variance-reduced Count-Sketch + Matryoshka projection (`64d` / `256d`), **3D-aware structural descriptors** (`32d` / `64d`), **1-bit Binary Quantization (`32×` RAM compression)**, **exact Rayon f32 cosine (`recall@5 = 1.00`, `3.51 ms` on `5,000×256`)**, optional **2-stage `BQ+POPCNT` prefilter (`1.20 ms` / `2.9×` faster)**, **IDF + RRF hybrid ranking** in `VisualAtomStore` (**`0.29 ms/query`**), and optional SSRF-guarded **`RemoteEmbedder`** (OpenAI/Ollama). Benchmarks: **`21.77 µs/query`** (`64d`), **`52.41 µs/query`** (`256d`), **`696,957 docs/s`** batch throughput (`7.17 ms` for `5,000×256`).
>
> **Also in `v1.7.0` — Pure-Rust Sub-Pixel RGB Color Guided Filter & Full-Res Dijkstra (`0 MB VRAM`):** `crates/graphaxis-core/src/vision.rs` delivers O(N) **RGB Color Guided Filter (He et al.)**, **full-resolution minimax geodesic Dijkstra** with edge-hugging seam snap, **connected-component pruning + trench-bounded specular completion**, and **Shafer dichromatic clearcoat recoloring** (`untouched_preserved_ratio=1.0`, `warnings=[]`).

### Live Node-by-Node Streaming Timelapse
<p align="center"><img src="docs/assets/timelapse.gif" alt="GraphAxis Timelapse" width="320"></p>

### Hybrid Mathematical WOW Engine (`MODE 3D`, Radiance GI, Cinema HDR, 2DGS & BVH PBR — `0 MB VRAM`)

| Exact Icosahedral Soccer Ball (`MODE 3D` PBR) | Chrome + Torus + Emissive Reflections (`MODE 3D`) |
| :---: | :---: |
| ![3D PBR Soccer Ball](docs/assets/studio_3d_soccer.png) | ![3D PBR Sculpture](docs/assets/studio_3d_sculpture.png) |

| 2D Radiance Cascades GI (Zero Noise) | 3D Colored Bounce GI (6-dir Hemisphere) |
| :---: | :---: |
| ![2D Radiance Cascades GI](docs/assets/radiance_gi_2d.png) | ![3D Colored Bounce GI](docs/assets/radiance_gi_3d.png) |

| Cinema HDR (`diffusion_curve` + ACES + DoF + Bloom) | Pure-Rust `.obj`/`.glb` AABB BVH PBR + HDRI |
| :---: | :---: |
| ![Studio Cinema HDR](docs/assets/studio_cinema_hdr.png) | ![Mesh3D BVH PBR Torus Knot](docs/assets/mesh3d_bvh_pbr.png) |

#### Pure-Rust Tile-Based 2D Gaussian Splatting (`fit_image_to_2dgs` / `compose_2dgs_scene` / `recolor_oklch`, `0 PyTorch / 0 CUDA`)
![2D Gaussian Splatting Comparison](docs/assets/splat2d_v100.png)

---

## Architecture & `D → C → B → A` Photo-Realism Cascade

GraphAxis unifies deterministic vector/SDF/PBR math, Qdrant visual memory, and optional neural micro-refiners behind one fault-tolerant pipeline:

```mermaid
flowchart LR
    In["LLM / Agent / REST / MCP<br/>(.gax · RealityModule · .glb/.obj · prompt)"] --> Config["GraphAxisConfig<br/>(ultra_fast · balanced · studio_max · custom)"]
    Config --> D["Path D: Parametric3D BVH PBR<br/>(RGB + Depth + Normals + Masks)<br/>-> Micro-Refiner (FLUX / SD-Turbo + LoRA)<br/>-> Crisp Text Re-Stamp"]
    D -->|"no refiner or error"| C["Path C: Qdrant VisualAtomStore<br/>Verified 2DGS Composition<br/>(0 VRAM)"]
    C -->|"no gs2d atoms"| B["Path B: .gax Director<br/>-> Micro-Refiner + LoRA<br/>-> Crisp Text Re-Stamp"]
    B -->|"no refiner or error"| A["Path A: Pure-Math Rust Fallback<br/>(BVH PBR + SSS + Stone Detail or .gax)<br/>(0 VRAM, Reuses Stage-D Buffers)"]
    A --> Out["Aligned Outputs:<br/>RGB · Depth · Normals · Masks · SVG · GIF"]
    D --> Out
    C --> Out
    B --> Out
```

| Stage | What Runs | External GPU Needed? | Guarantee |
| :---: | :--- | :---: | :--- |
| **Path D** | `ParametricMesh3DPlugin` (`.glb`/`.obj` BVH PBR) → optional 1–4 step refiner (FLUX / SD-Turbo / Klein via ComfyUI, A1111, OpenAI-compatible, or custom) + **LoRA adapters** → crisp text re-stamp | Optional (2–5 GB VRAM for distilled refiners) | Exact geometry, pose, hands, and typography |
| **Path C** | Qdrant `VisualAtomStore` verified `gs2d` (2D Gaussian Splatting) scene composition with OKLCH recolor, soft drop shadows & light tint | **No (`0 VRAM`)** | Instant photorealistic recomposition of real bank assets |
| **Path B** | `HybridDirectorPipeline`: `.gax` scene → optional micro-refiner + LoRA → crisp text re-stamp | Optional | Exact layout + WCAG-sharp text/logos |
| **Path A** | Guaranteed pure-Rust fallback: AABB BVH PBR (with **SSS**, **3D stone/grain detail**, **`golden_hour`/`blue_hour`** skies) or `rust-raymarch3d` / `rust-cpu` / `python-numpy` | **No (`0 VRAM`)** | **100% uptime** — reuses Stage-D 3D buffers in `0 ms` if refiner failed |

---

## Modular Reality Modules & Official Landmarks (`v1.4.1`)

A **Reality Module** ([spec/REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md)) packages any combination of:
- Procedural or asset **`.glb`/`.obj` 3D mesh** (`mesh_builder` or `mesh_path`)
- **`.gax` fallback scene** (`gax_scene`)
- **Qdrant `VisualAtomStore` 2DGS atom IDs** (`qdrant_atom_ids`)
- **Declarative LoRA adapter slots** (`lora_adapters`: `name`, `weight`, `trigger`)
- **Camera & PBR material presets** (`golden_hour`, `blue_hour`, `wide_aerial`)

#### Built-In Official Landmark Modules (`0 MB VRAM`, Pure-Rust BVH PBR Path A)

| `arcos_queretaro` (Querétaro, Mexico · `185.4 KiB`) | `eiffel_tower` (Paris, France · `682.4 KiB`) |
| :---: | :---: |
| <img src="docs/assets/reality_arcos_queretaro.png" alt="Los Arcos de Querétaro" width="420"> | <img src="docs/assets/reality_eiffel_tower.png" alt="Tour Eiffel Paris" width="260"> |
| Stepped plinths, pilasters, imposts, semicircular arches, barrel vaults, protruding voussoirs, cornice & water channel | Stepped foundation piers, 4 curved legs with X-bracing, 4 semicircular arches, 3 observation decks, lantern cupola & antenna |
| `800×520` CPU: **`40.27 ms` (`ultra_fast`)** · **`55.08 ms` (`balanced`)** · **`75.10 ms` (`studio_max`)** | `640×800` CPU: **`40.99 ms` (`ultra_fast`)** · **`54.04 ms` (`balanced`)** · **`77.07 ms` (`studio_max`)** |
| LoRA slot: `arcos_queretaro_cantera_v1` | LoRA slot: `eiffel_tower_paris_v1` |

### Photorealistic Showcase — Path D (`3D Director → Micro-Refiner → Re-Stamp`) & Path C (`0 VRAM` 2DGS)

> **Path D** locks camera, framing, geometry, and typography using GraphAxis's aligned `RGB + Depth + Normals + Masks` channels while delegating photorealistic surface micro-texture to **any** external refiner (`FLUX`, `SD-Turbo`, `ComfyUI`, `A1111`, `OpenAI-compatible`, or custom `PhotoRefinerPlugin`). **Path C** runs **100% on CPU with `0 MB VRAM`** by encoding real photography into pure-Rust 2D Gaussian Splatting atoms inside Qdrant.

#### Path D — `arcos_queretaro` (`99.2 ms` 3D Director → `Depth + Normals` → Geometry-Locked DSLR + Crisp Re-Stamp)
![Path D Arcos de Querétaro Triptych](docs/assets/path_d_arcos_queretaro.png)

#### Path D — `eiffel_tower` (`95.9 ms` 3D Director → `Depth + Normals` → Geometry-Locked DSLR + Crisp Re-Stamp)
![Path D Tour Eiffel Triptych](docs/assets/path_d_eiffel_tower.png)

#### Path C — Pure-Rust `0 VRAM` 2DGS Photographic Composition (`328.0 ms` fit · `8.5 ms` render · `PSNR 32.81 dB` · `SSIM 0.9263`)
![Path C 2DGS Photographic Composition](docs/assets/path_c_2dgs_photo_compose.png)

---

## Plug-and-Play Recipes

### 1. Zero-VRAM Standalone Landmark Render (Path A)
```python
from graphaxis import PhotoRealismCascade

cascade = PhotoRealismCascade()
arcos = cascade.render(module_id="arcos_queretaro", preset="golden_hour", width=800, height=520, quality="balanced")
eiffel = cascade.render(module_id="eiffel_tower", preset="blue_hour", width=640, height=800, quality="studio_max")
print(arcos.path_used, arcos.total_ms, arcos.fallback_chain)
```

### 2. Attach FLUX / SD-Turbo / ComfyUI / A1111 + LoRA (Path D → Automatic Fallback `C → B → A`)
```python
from graphaxis import LoraAdapter, PhotoRealismCascade, RefinerConfig, UniversalPhotoRefiner

refiner = UniversalPhotoRefiner(
    RefinerConfig(
        provider="a1111",  # "comfyui" | "a1111" | "openai-compatible" | "custom"
        base_url="http://127.0.0.1:7860",
        steps=4,
        strength=0.40,
        use_depth_guide=True,
        use_normals_guide=True,
        loras=[
            LoraAdapter(
                name="arcos_queretaro_cantera_v1",
                weight=0.78,
                trigger="arcos de queretaro pink cantera stone aqueduct mexico",
            )
        ],
    )
)

res = PhotoRealismCascade(refiner=refiner).render(
    module_id="arcos_queretaro",
    preset="golden_hour",
    width=800,
    height=520,
    quality="balanced",
    overlay_title="Querétaro, México",  # re-stamped razor-sharp AFTER refinement
)
# If the refiner is offline or hits OOM, GraphAxis automatically reuses Stage-D's 3D render as Path A!
```

For **ComfyUI** custom workflows, `UniversalPhotoRefiner` substitutes `{{prompt}}`, `{{init_image}}`, `{{depth_image}}`, `{{normals_image}}`, `{{denoise}}`, `{{steps}}`, `{{cfg}}`, `{{seed}}`, `{{LORAS_JSON}}`, `{{LORA_NAME}}`, and `{{LORA_WEIGHT}}`. For **A1111/Forge**, it appends `<lora:name:weight>` and deduplicated trigger phrases automatically.

### 3. Qdrant 2DGS Photographic Composition (Path C, `0 VRAM`)
```python
from graphaxis import (
    AtomPlacement, VisualAtomStore, compose_2dgs_scene, fit_image_to_2dgs, render_2dgs,
)

# Fit any image into resolution-independent 2D Gaussians on CPU (~477 ms, PSNR 36.5 dB, SSIM 0.977)
atom, _ = fit_image_to_2dgs(rgba, n_gaussians=1500, steps=120, max_dim=256)
recolored = atom.recolor_oklch("#10b981", strength=0.88, source_hex="#f97316", tolerance=0.32)
out_512 = render_2dgs(recolored, width=512, height=512)  # ~11.2 ms CPU

# Register & compose reusable 2DGS atoms from Qdrant with shadows + OKLCH recolor + lighting
with VisualAtomStore() as store:
    store.register_2dgs_image("catalog/item", rgba, name="product orb", tags=["product"])
    comp = compose_2dgs_scene(
        [AtomPlacement(atom_id="catalog/item", dx=-0.2, scale=0.6, drop_shadow=True)],
        store=store,
    )
```

### 4. Zero-SAM Semantic Photo Editing (`select_regions_semantic` + OKLCH)
```python
from graphaxis import EditOp, HybridImageEditor

editor = HybridImageEditor(photo_rgba, n_regions=16)
result = editor.apply([
    EditOp.from_dict({"op": "recolor", "query": "green grass", "color": "#2563eb", "feather_px": 2}),
    EditOp.from_dict({"op": "bokeh", "position": "background", "radius": 8}),
])
# Untouched pixels outside the selected mask remain 100% bit-identical (PSNR ∞ / 100 dB)
```

### 5. Create & Load Your Own Reality Module (`module.yaml`)
Drop a folder inside `./my_modules/chichen_itza/` containing `module.yaml`:

```yaml
module_id: chichen_itza
name: El Castillo (Chichén Itzá)
version: 1.0.0
category: landmark_architecture
description: Mayan step pyramid of Yucatán, Mexico with golden-hour lighting presets.
tags: [mexico, yucatan, maya, pyramid, landmark]
verified: true
mesh_path: model.glb       # stays strictly inside the module folder
mesh_format: glb
gax_path: fallback.gax
qdrant_atom_ids: []
lora_adapters:
  - name: chichen_itza_stone_v1
    weight: 0.75
    trigger: el castillo pyramid chichen itza limestone mexico
prompt_template: "Editorial DSLR photograph of El Castillo pyramid at {preset}, sharp limestone steps, 35mm lens"
```

```python
from graphaxis import PhotoRealismCascade, RealityModuleRegistry

registry = RealityModuleRegistry(extra_dirs=["./my_modules"])
res = PhotoRealismCascade(registry=registry).render(module_id="chichen_itza", preset="golden_hour")
```

---

## Configuration & Speed/Quality Profiles (`v1.3.0+`)

Configure speed vs. quality globally via environment variables, per-scene via `META quality=ultra_fast|balanced|studio_max`, in Python via `GraphAxisConfig`, or per-request in FastAPI/MCP:

| Parameter | `ultra_fast` | `balanced` (default) | `studio_max` |
| :--- | :---: | :---: | :---: |
| `raymarch_steps` (3D SDF) | `72` | `108` | `160` |
| `ao_samples` (3D SDF AO) | `3` | `4` | `5` |
| `reflection_steps` | `16` | `24` | `36` |
| `gi_rays` (3D hemisphere) | `4` | `6` | `6` |
| `radiance_max_grid` (2D GI) | `96` | `144` | `192` |
| `mesh_shadow_samples` (BVH) | `1` | `2` | `4` |
| `splat_gaussians` (2DGS fit) | `512` | `1024` | `2048` |
| `splat_steps` (2DGS Adam) | `55` | `80` | `130` |
| `splat_max_dim` | `192` | `256` | `320` |
| `refiner_steps` / `strength` | `2` / `0.36` | `4` / `0.42` | `6` / `0.45` |

### Environment Variables

| Variable | Default | Purpose |
| :--- | :---: | :--- |
| `GRAPHAXIS_QUALITY` | `balanced` | `ultra_fast` \| `balanced` \| `studio_max` \| `custom` |
| `GRAPHAXIS_DEVICE` | `auto` | `auto` \| `gpu` \| `cpu` \| `npu` \| `numpy` |
| `GRAPHAXIS_THREADS` | auto | Cap Rayon CPU worker threads (`1..128`) |
| `GRAPHAXIS_CACHE_ENTRIES` | `32` | Bounded LRU `RenderResult` cache entries (`0..256`, deep-copy isolated) |
| `GRAPHAXIS_API_KEY` | unset | Require `Authorization: Bearer <key>` on `/v1/*`, `/docs`, `/openapi.json` |
| `GRAPHAXIS_REFINER_PROVIDER` | `none` | `none` \| `comfyui` \| `a1111` \| `openai-compatible` |
| `GRAPHAXIS_REFINER_URL` | `""` | Base URL for optional external micro-refiner (SSRF-validated) |
| `GRAPHAXIS_REFINER_MODEL` | `""` | Model / checkpoint identifier |
| `GRAPHAXIS_REFINER_STEPS` | `4` | Default micro-refiner sampling steps (`1..20`) |
| `GRAPHAXIS_REFINER_STRENGTH` | `0.42` | Default img2img denoise strength (`0.05..0.95`) |
| `GRAPHAXIS_BLOCK_PRIVATE_URLS` | unset | Set truthy to block private/loopback URLs for refiner/Qdrant in hardened multi-tenant deployments |

---

## Measured Benchmarks

### 2D Dual Backend (`rust-wgpu` Vulkan GPU vs `rust-cpu` Rayon vs `python-numpy`)
Measured on **`AMD Radeon 890M Graphics (RADV GFX1150)`** + 24-thread CPU (`01_cyber_sunset`, steady-state including all 4 aligned channels `RGB + Depth + Normals + Masks`):

| Resolution | `rust-wgpu` (Vulkan GPU) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **2.08 ms** (~480 FPS) | 19.17 ms | 229.57 ms |
| **1024 × 1024** | **5.99 ms** (~167 FPS) | 72.62 ms | — |

### Configurable Quality Profiles & Caches (`v1.3.0+`, `640×640` CPU, `0 MB VRAM`)

| Workload (`640×640` CPU) | `ultra_fast` (Speedup / SSIM / PSNR) | `balanced` (Speedup / SSIM / PSNR) | `studio_max` |
| :--- | :---: | :---: | :---: |
| **Mesh3D BVH PBR** (`6,144` tris) | **32.99 ms** (`1.85×` · `0.9894` · `39.80 dB`) | **42.29 ms** (`1.44×` · `0.9925` · `40.23 dB`) | 60.86 ms |
| **2D Radiance Cascades GI** (`neon_gi_2d`) | **22.26 ms** (`1.20×` · `0.9980` · `51.33 dB`) | **24.45 ms** (`1.09×` · `0.9982` · `52.94 dB`) | 26.68 ms |
| **3D GI Bounce** (`gi_color_bleed_3d`) | **110.65 ms** (`1.26×` · `0.9792` · `31.89 dB`) | **134.97 ms** (`1.03×` · `0.9993` · `51.41 dB`) | 138.90 ms |
| **3D Glass/Chrome** (`chrome_glass_sculpture`) | **114.56 ms** (`1.15×` · `0.9808` · `32.85 dB`) | **124.81 ms** (`1.05×` · `0.9944` · `39.55 dB`) | 131.20 ms |
| **3D PBR Soccer Ball** (`soccer_ball_3d`) | **91.74 ms** (`1.07×` · `0.9781` · `31.08 dB`) | **95.14 ms** (`1.03×` · `0.9957` · `41.41 dB`) | 98.02 ms |
| **Pure-Rust 2DGS Fit** (`1,500`g, `120` steps) | — | **477.1 ms fit / 11.2 ms render** (`36.51 dB` · `0.9768`) | — |
| **Bounded Engine LRU Cache Hit** | **0.94 – 1.53 ms** (deep-copy isolated) | **0.94 – 1.53 ms** | **0.94 – 1.53 ms** |

### Landmark Reality Modules (`v1.4.1`, CPU, `0 MB VRAM`, Path A)

| Module | Resolution | `.glb` Size | `ultra_fast` | `balanced` | `studio_max` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`arcos_queretaro`** | `800 × 520` | `185.4 KiB` | **40.27 ms** | **55.08 ms** | **75.10 ms** |
| **`eiffel_tower`** | `640 × 800` | `682.4 KiB` | **40.99 ms** | **54.04 ms** | **77.07 ms** |

### Token Economy & Fault Tolerance: Raw SVG vs `.gax` IR ([Full Report](docs/BENCHMARK_SVG_VS_GAX.md))

| Metric | Raw SVG | GraphAxis `.gax` IR |
| :--- | :---: | :---: |
| **Average tokens (5 canonical scenes)** | baseline | **32.7% fewer tokens** (up to **54.3%** on diagrams) |
| **Surgical 3-line edit (`PATCH` vs full regen)** | 607 tokens | **26 tokens (95.7% fewer)** |
| **LLM defect recovery (10 adversarial cases)** | 0% (strict XML) | **90%** (Auto-Healer) |
| **Channels per render** | 1 (RGB) | **4 aligned (RGB + Depth + Normals + Masks)** |

---

## Honest Comparison vs FLUX / GroundingDINO / SAM

| Capability | GraphAxis (Zero-Diffusion Core) | FLUX + GroundingDINO + SAM |
| :--- | :--- | :--- |
| **Marketing posters, Ads, UI, diagrams, pixel art, SVG** | **Winner** — exact text/logos, WCAG verified, 2–7 ms render | Slower, inconsistent small text/logos |
| **Non-destructive local edits** *(OKLCH recolor, bokeh, harmonic fill, warp, overlays)* | **Winner** — ~30–50 ms, untouched pixels **100% bit-identical** | 15s–minutes, risks altering untouched areas |
| **Surgical edits** *(move/recolor node by ID)* | **Winner** — `PATCH` in **< 7 ms** | Full re-diffusion |
| **Deterministic spatial understanding** *(above/below/inside/occlusion/symmetry)* | **Winner** — exact math, zero hallucinations | Requires heavy VLM |
| **3D landmarks & product turntables** *(e.g. `arcos_queretaro`, `eiffel_tower`, `.glb`/`.obj`)* | **Winner for exact geometry & speed** — `40–77 ms` CPU (`0 VRAM`), attach Path D for DSLR texture | Slow, drifts geometry across angles |
| **Photorealistic human/DSLR synthesis from scratch** | **Modular `D → C → B → A` Cascade** — attach a 2–4 step FLUX/SD-Turbo refiner + LoRA guided by exact `Depth + Normals + Masks` (falls back cleanly to `0 VRAM` Path A when offline) | **Winner standalone** (at higher VRAM & weaker pose/text control) |
| **Memory footprint** | **~50 MB RAM**, 0 GB diffusion VRAM | 12–24 GB VRAM |

---

## 60-Second Quickstart & CLI Reference

### Option A — Prebuilt Wheels (No Rust Required — 5 seconds)
GitHub Releases ship prebuilt `cp310-abi3` wheels (Python **3.10 – 3.14**) for **Linux `x86_64`**, **Linux `aarch64`**, **Windows `x64`**, and **macOS `arm64`** (when runner capacity permits):

```bash
# Download the wheel matching your OS/arch from:
# https://github.com/leuyim/graphaxis/releases/latest
pip install graphaxis-1.4.3-cp310-abi3-*.whl "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9"
```

### Option B — Docker / Hugging Face Spaces (One Command)
```bash
docker compose up --build
# Open http://127.0.0.1:7860
```
See [docs/HUGGINGFACE_SPACES.md](docs/HUGGINGFACE_SPACES.md) to deploy the CPU Web Studio on Hugging Face Spaces in 1 minute.

### Option C — Build From Source
```bash
git clone https://github.com/leuyim/graphaxis.git
cd graphaxis
python3 -m venv .venv && source .venv/bin/activate
pip install maturin && pip install -e ".[qdrant,server,dev]"
maturin develop --release
```

### CLI Commands
```bash
graphaxis devices                                           # Probe Vulkan GPUs, CPU cores & ONNX NPU providers
graphaxis demo --out-dir demo_out                           # Render built-in showcase scenes (no LLM required)
graphaxis serve --host 127.0.0.1 --port 8787 --device auto  # Launch FastAPI + OpenAI Drop-In API + Web Studio
graphaxis mcp --device auto --memory-path .memory           # Start 13-tool stdio JSON-RPC MCP server
graphaxis gen "atardecer sobre montañas" -o sunset.png \
  --provider ollama --model qwen2.5:14b --expert illustration_landscape:1.0
graphaxis svg2gax icon.svg -o icon.gax --preview icon.png   # XXE-safe SVG -> .gax importer
graphaxis create-expert my_icons --name "My Icons" --from-dir ./svgs -o ./experts/my_icons
graphaxis edit photo.png -o edited.png --recolor center:#ec4899 --bokeh foreground
graphaxis img2graph photo.png -o scene.gax --mode hybrid --n-primitives 48 --preview recon.png
graphaxis understand scene.gax                              # Exact bboxes, symmetry, occlusion & WCAG report
graphaxis experts list                                      # List 9 built-in .gpack Expert Packs
graphaxis bench --sizes 512,1024                            # Benchmark GPU/CPU/NumPy backends
graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md       # Reproduce SVG vs .gax token benchmark
```

---

## REST API Reference

Start with `graphaxis serve --host 127.0.0.1 --port 8787`. All `/v1/*` routes enforce OWASP security headers (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Cache-Control: no-store`) and Bearer auth when `GRAPHAXIS_API_KEY` is set:

| Method & Route | Auth | Description |
| :--- | :---: | :--- |
| `GET /` | Public | Interactive Web Studio UI |
| `GET /health` | Public | Version, memory backend, atom & expert counts |
| `GET /v1/config` | Bearer* | Active `GraphAxisConfig` and all quality preset definitions |
| `GET /v1/devices` | Bearer* | Hardware probe (Vulkan GPUs, CPU cores, ONNX providers) |
| `GET /v1/experts` | Bearer* | List Expert Packs (`.gpack`), macros, exemplars & Style DNA |
| `GET /v1/demos` | Bearer* | Built-in demo `.gax` scenes |
| `POST /v1/graph/render` | Bearer* | Render `.gax`/JSON (`quality`, `device`, `include_channels`, `include_svg`) |
| `POST /v1/graph/stream` | Bearer* | Progressive SSE node-by-node live rendering |
| `POST /v1/graph/patch` | Bearer* | Apply differential `PATCH` commands and re-render |
| `POST /v1/graph/understand` | Bearer* | Deterministic spatial/symmetry/contrast analysis (`.gax` or image) |
| `POST /v1/graph/img2graph` | Bearer* | Decompose image upload into editable `.gax` + SSIM/PSNR/ΔE |
| `POST /v1/graph/svg2gax` | Bearer* | XXE-safe SVG import into `.gax` + optional preview |
| `POST /v1/graph/fit_2dgs` | Bearer* | Fit image upload into pure-Rust 2DGS atom (`.gs2d.json`) |
| `POST /v1/graph/compose_2dgs` | Bearer* | Compose verified 2DGS atoms from Qdrant with shadows & OKLCH recolor |
| `POST /v1/graph/render_mesh3d` | Bearer* | Raytrace `.obj`/`.glb` (or `torus_knot`) with BVH PBR, texture & HDRI |
| `POST /v1/graph/refine` | Bearer* | `HybridDirectorPipeline` (`Director → Refiner → Crisp Text Re-Stamp`) |
| `POST /v1/graph/select_regions` | Bearer* | Zero-SAM semantic region selector (EN/ES + optional any-LLM) |
| `POST /v1/images/generations` | Bearer* | **OpenAI Drop-In** image generation API (Open WebUI & n8n ready) |
| `POST /v1/images/edits` | Bearer* | **OpenAI Drop-In** non-destructive local edits |
| `GET /v1/memory/search` | Bearer* | Hybrid Qdrant Graph-RAG search |
| `GET /v1/atoms` | Bearer* | List/search verified `gax_3d`, `gax_2d`, and `gs2d` visual atoms |
| `GET /v1/atoms/{atom_id}` | Bearer* | Fetch a specific verified visual atom |
| `GET /v1/reality/modules` | Bearer* | List/search built-in & custom **Reality Modules** (`arcos_queretaro`, `eiffel_tower`) |
| `POST /v1/reality/render` | Bearer* | Execute the **`D → C → B → A` photo-realism cascade** (with optional refiner + LoRAs) |

*\*Bearer required only when `GRAPHAXIS_API_KEY` is configured.*

### Open WebUI & n8n Quick Config
- **Open WebUI:** *Admin → Settings → Images → OpenAI*, Base URL `http://127.0.0.1:8787/v1`, Model `graphaxis`.
- **n8n (HTTP Request Node):** `POST http://127.0.0.1:8787/v1/images/generations` with `{"demo":"02_marketing_poster","size":"864x1080","n":1}`.

---

## MCP Server Reference (13 Tools)

Add GraphAxis to **Fermion Collider** ([docs/FERMION_COLLIDER.md](docs/FERMION_COLLIDER.md), [`examples/collider/mcp_graphaxis.json`](examples/collider/mcp_graphaxis.json)), **Claude Desktop**, **Cursor**, **Windsurf**, or **Smithery** ([`smithery.yaml`](smithery.yaml), [docs/MCP_DIRECTORIES.md](docs/MCP_DIRECTORIES.md)):

```bash
# Fermion Collider + Neutrino-2 (4.8 GB LLM + 0 MB VRAM GraphAxis)
collider --mcp-config examples/collider/mcp_graphaxis.json
```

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

| # | MCP Tool | Purpose |
| :---: | :--- | :--- |
| 1 | `render_graph` | Render `.gax` scene graph (`width`, `height`, `device`, `quality`, `include_svg`) |
| 2 | `patch_graph` | Apply differential `PATCH` commands and re-render |
| 3 | `understand_image` | Spatial topology, symmetry, contrast & region analysis (`.gax` or base64 image) |
| 4 | `img2graph` | Decompose base64 image into `.gax` with SSIM/PSNR/ΔE |
| 5 | `edit_image` | Non-destructive OKLCH recolor, `relight`, `replace_bg`, bokeh, inpaint, warp, overlay |
| 6 | `list_and_stack_experts` | List or stack weighted `.gpack` Expert Packs with RAG context |
| 7 | `svg_to_gax` | XXE-safe SVG → `.gax` import with optional preview |
| 8 | `fit_2dgs` | Fit base64 image into pure-Rust 2D Gaussian Splatting atom (`0 VRAM`) |
| 9 | `search_visual_atoms` | Search/list/fetch verified `gax_3d`, `gax_2d`, and `gs2d` atoms from Qdrant |
| 10 | `refine_scene` | `HybridDirectorPipeline` (`Director → Refiner → Crisp Text Re-Stamp`) |
| 11 | `render_mesh3d` | Raytrace `.obj`/`.glb` (or `torus_knot`) with pure-Rust BVH PBR (`0 VRAM`) |
| 12 | `compose_2dgs` | Compose verified 2DGS atoms with shadows, OKLCH recolor & backdrop |
| 13 | `render_reality_module` | List or render **Reality Modules** (`arcos_queretaro`, `eiffel_tower`) via **`D → C → B → A`** cascade |

---

## `.gax` Primitives & 9 Built-In Expert Packs

- **16 2D Primitives:** `bg_grad`, `sdf_circle`, `sdf_ring`, `sdf_arc`, `sdf_box`, `sdf_rbox`, `sdf_capsule`, `sdf_ellipse`, `sdf_star`, `sdf_polygon`, `diffusion_curve`, `bezier`, `gaussian2d`, `fbm_ridge`, `noise_field`, `text`.
- **8 3D Raymarching Primitives (`META mode=3d`):** `sdf3d_sphere`, `sdf3d_box`, `sdf3d_rbox`, `sdf3d_torus`, `sdf3d_cylinder`, `sdf3d_capsule`, `sdf3d_cone`, `sdf3d_plane`.
- **7 Procedural PBR Textures + Bump:** `none`, `leather`, `metal`, `marble`, `carbon`, `water`, `wood`, `fabric`.
- **6 Blend Modes:** `normal`, `multiply`, `screen`, `overlay`, `add`, `soft_light`.
- **7 Analytic Skies / IBL:** `studio`, `white_studio`, `sunset`, `cyber`, `night`, `golden_hour`, `blue_hour`.
- **9 Built-In Expert Packs (`.gpack`):** `marketing_ui`, `tech_diagrams`, `illustration_landscape`, `pixel_art`, `photo_editor`, `vector_icons`, `studio_cinema`, `studio_3d`, `gi_neon_studio`.

---

## Security & Hardening Summary

GraphAxis underwent **15 stability/legacy hardening cycles** and **5 OWASP Top 10 (A01–A10) audit cycles**, verified by **`128` pytest tests** and **`9` Rust unit tests** (`0` compiler warnings):

- **Zero `eval` / `exec` / shell sinks**; strict Pydantic + Rust `SceneGraph::validate()` bounds (`MAX_DIM`, `MAX_NODES`, `MAX_3D_NODES`, finite-float checks, DAG cycle detection, CR/LF/NUL rejection).
- **SSRF & Redirect Protection:** `validate_service_url` + `follow_redirects=False` on Qdrant and external refiners; optional `GRAPHAXIS_BLOCK_PRIVATE_URLS`.
- **XXE & Zip/Decompression Bomb Protection:** DTD/ENTITY rejection + max XML depth on SVG import; `Image.MAX_IMAGE_PIXELS` and bounded upload/mesh sizes (`16–20 MiB`).
- **Path Traversal & Injection Guards:** `RealityModuleRegistry` confines manifests/assets strictly inside each module directory and strips Python callables; `LoraAdapter` blocks `<`, `>`, `..`, `/`, `\`, CR/LF/NUL and clamps weights.
- **Anti-Poisoning Qdrant Gate:** only `verified=True` records are persisted or served.
- **OWASP HTTP Headers** (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `COOP`, `CORP`, `no-store`) applied to every FastAPI response including `401`/`413`.

---

## Contributing

- **Expert Packs (`.gpack`):** add a folder under `python/graphaxis/experts/builtin/<your_pack>/` following [spec/EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md).
- **Reality Modules:** add a landmark/product/architecture module following [spec/REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md) (just like `arcos_queretaro` and `eiffel_tower`).
- Run `pytest -q && cargo test --workspace` before opening a Pull Request.

## License & Author

MIT — developed by **[Dim Works](https://www.dimworks.org)**. See [LICENSE](LICENSE).
