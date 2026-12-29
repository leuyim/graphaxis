# GraphAxis

**Motor gráfico cartesiano, indexado por grafos y libre de difusión para LLMs.**

*Desarrollado por [Dim Works](https://www.dimworks.org)*

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Rust + wgpu](https://img.shields.io/badge/Core-Rust%20%2B%20wgpu%20Vulkan-orange.svg)](crates/graphaxis-core)
[![CI](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml/badge.svg)](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/leuyim/graphaxis)](https://github.com/leuyim/graphaxis/releases)
[![Made by Dim Works](https://img.shields.io/badge/Made%20by-Dim%20Works-0ea5e9.svg)](https://www.dimworks.org)
[![Indexed on TensorBlock MCP Index](https://mcp-index.tensorblock.co/v1/servers/github-leuyim-graphaxis-fb464d5b/badge.svg)](https://www.tensorblock.co/mcp/servers/github-leuyim-graphaxis-fb464d5b)

**[English](README.md)** · [Especificación IR](spec/GRAPH_IR_v1.md) · [Expert Packs](spec/EXPERT_PACK_v1.md) · [Reality Modules](spec/REALITY_MODULE_v1.md) · [Benchmark SVG vs `.gax`](docs/BENCHMARK_SVG_VS_GAX.md) · [Seguridad](SECURITY.md) · [HF Spaces](docs/HUGGINGFACE_SPACES.md) · [Directorios MCP](docs/MCP_DIRECTORIES.md)

GraphAxis le da a **cualquier LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, gateways FastAPI, OpenAI, Claude, Cursor) un **lienzo cartesiano centrado y determinista** (`x, y ∈ [-1, 1]`, profundidad `z ∈ [0, 1]`) respaldado por un motor ultrarrápido en **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) con fallback a NumPy**. En vez de gastar 12–24 GB de VRAM en difusión para cada imagen, el LLM emite grafos matemáticos compactos (`.gax`), escenas `MODE 3D` PBR, comandos `PATCH`, átomos **2D Gaussian Splatting** en Rust puro, **mallas `.obj`/`.glb` con BVH PBR** o **Reality Modules** que se renderizan en **~2–6 ms en GPU (2D)** o **~22–135 ms en CPU (`0 MB VRAM`)** generando **RGB, Depth, Normals, Masks, SVG y Timelapse GIFs**.

Y cuando necesitas fotorrealismo DSLR real, el núcleo sigue ocupando `0 VRAM` mientras orquesta una **cascada automática con fallback `D → C → B → A`** que permite conectar **FLUX / SD-Turbo / Klein / ComfyUI / A1111**, **adaptadores LoRA**, **átomos 2DGS en Qdrant** o **mallas 3D paramétricas** — cayendo limpiamente a matemática determinista si la GPU externa está ocupada o apagada.

---

## Tabla de Contenidos

1. [Galería Visual](#galería-visual)
2. [Arquitectura y Cascada de Fotorrealismo (`D → C → B → A`)](#arquitectura-y-cascada-de-fotorrealismo-d--c--b--a)
3. [Reality Modules y Monumentos Oficiales (`v1.4.1`)](#reality-modules-y-monumentos-oficiales-v141)
4. [Recetas Listas para Usar (0 VRAM, FLUX + LoRA, Qdrant 2DGS, sin SAM)](#recetas-listas-para-usar)
5. [Perfiles de Configuración Velocidad/Calidad (`v1.3.0+`)](#perfiles-de-configuración-velocidadcalidad-v130)
6. [Benchmarks Reales](#benchmarks-reales)
7. [Comparativa Honesta vs FLUX / GroundingDINO / SAM](#comparativa-honesta-vs-flux--groundingdino--sam)
8. [Inicio Rápido en 60 Segundos y CLI](#inicio-rápido-en-60-segundos-y-cli)
9. [Referencia de API REST (FastAPI y Drop-In OpenAI)](#referencia-de-api-rest)
10. [Referencia del Servidor MCP (13 Herramientas)](#referencia-del-servidor-mcp-13-herramientas)
11. [Primitivas `.gax` y 9 Expert Packs Integrados](#primitivas-gax-y-9-expert-packs-integrados)
12. [Seguridad y Endurecimiento OWASP](#seguridad-y-endurecimiento-owasp)
13. [Contribuir (Expert Packs y Reality Modules)](#contribuir)
14. [Licencia y Autoría](#licencia-y-autoría)

---

## Galería Visual

| Atardecer Atmosférico (`fbm_ridge` + `noise_field`) | Póster de Marketing (`swiss_vector` · WCAG 8.56) |
| :---: | :---: |
| ![Cyber Sunset](docs/assets/cyber_sunset.png) | ![Marketing Poster](docs/assets/marketing_poster.png) |

| Diagrama de Arquitectura (multilínea + export SVG) | Simetría Bilateral (`mirror_x` sobre `x=0`) |
| :---: | :---: |
| ![Tech Diagram](docs/assets/tech_diagram.png) | ![Pixel Sprite](docs/assets/pixel_sprite.png) |

### Así se ve un grafo `.gax` real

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

Y las ediciones quirúrgicas toman **< 7 ms** sin regenerar la imagen:

```text
SET core r=0.45 fill="oklch(0.72 0.19 45)"
MOVE ring_accent dy=-0.05
ROTATE pedestal deg=8
```

#### Salida de 4 Canales sin Costo Extra (RGB + Depth + Normals + Masks)
![SDF Sculpture 4-Channel Output](docs/assets/sdf_sculpture_channels.png)

### Edición Híbrida No Destructiva (Sin SAM / Sin GroundingDINO · Visión Guiada en Rust `v1.7.0`)
![Antes y Después Edición No Destructiva de Balón](docs/assets/edit_soccer_before_after.png)
![Before and After Non-Destructive OKLCH Edit](docs/assets/edit_before_after.png)

> **Nuevo en `v1.8.0` — Embeddings Matemáticos en Rust Puro, Cuantización Binaria 1-Bit (`POPCNT`) y Búsqueda Rayon (`0 MB VRAM`):** Nuevo `crates/graphaxis-core/src/embed.rs` con normalización de acentos (`"balón de fútbol"` == `"balon de futbol"`), ~260+ conceptos visuales bilingües EN/ES, Count-Sketch con 2 hashes y proyección Matryoshka (`64d` / `256d`), **descriptores estructurales 3D** (`32d` / `64d`), **cuantización binaria 1-bit (`32×` menos RAM)**, **coseno exacto Rayon f32 (`recall@5 = 1.00`, `3.51 ms` en `5,000×256`)**, prefiltro opcional **`BQ+POPCNT` (`1.20 ms`, `2.9×` más rápido)**, ranking híbrido **IDF + RRF** en `VisualAtomStore` (**`0.29 ms/consulta`**) y **`RemoteEmbedder`** opcional con guardia SSRF (OpenAI/Ollama). Benchmarks reales: **`21.77 µs/consulta`** (`64d`), **`52.41 µs/consulta`** (`256d`), **`696,957 docs/s`** por lotes (`7.17 ms` para `5,000×256`).
>
> **También en `v1.7.0` — Filtro Guiado RGB Sub-Píxel en Rust y Dijkstra a Resolución Nativa (`0 MB VRAM`):** `crates/graphaxis-core/src/vision.rs` con **RGB Color Guided Filter O(N) (He et al.)**, **Dijkstra geodésico minimax a resolución completa**, **poda de componentes + completado especular por zanja** y **recoloración dicromática clearcoat (Shafer)** (`untouched_preserved_ratio=1.0`, `warnings=[]`).

### Timelapse en Vivo Nodo por Nodo
<p align="center"><img src="docs/assets/timelapse.gif" alt="GraphAxis Timelapse" width="320"></p>

### Motor Híbrido Matemático (`MODE 3D`, Radiance GI, Cinema HDR, 2DGS y BVH PBR — `0 MB VRAM`)

| Balón 3D PBR (Icosaedro exacto) | Cromo + Torus + Reflejos (`MODE 3D`) |
| :---: | :---: |
| ![3D PBR Soccer Ball](docs/assets/studio_3d_soccer.png) | ![3D PBR Sculpture](docs/assets/studio_3d_sculpture.png) |

| Radiance Cascades GI 2D (Cero ruido) | Rebote de Color GI 3D (Hemisferio 6 dirs) |
| :---: | :---: |
| ![2D Radiance Cascades GI](docs/assets/radiance_gi_2d.png) | ![3D Colored Bounce GI](docs/assets/radiance_gi_3d.png) |

| Cinema HDR (`diffusion_curve` + ACES + DoF + Bloom) | Raytracer BVH PBR `.obj`/`.glb` + HDRI en Rust puro |
| :---: | :---: |
| ![Studio Cinema HDR](docs/assets/studio_cinema_hdr.png) | ![Mesh3D BVH PBR Torus Knot](docs/assets/mesh3d_bvh_pbr.png) |

#### 2D Gaussian Splatting en Rust puro (`fit_image_to_2dgs` / `compose_2dgs_scene` / `recolor_oklch`)
![Comparativa 2D Gaussian Splatting](docs/assets/splat2d_v100.png)

---

## Arquitectura y Cascada de Fotorrealismo (`D → C → B → A`)

GraphAxis unifica matemática determinista (2D/3D/BVH/2DGS), memoria visual en Qdrant y refinadores neuronales opcionales en una sola tubería tolerante a fallos:

```mermaid
flowchart LR
    In["LLM / Agente / REST / MCP<br/>(.gax · RealityModule · .glb/.obj · prompt)"] --> Config["GraphAxisConfig<br/>(ultra_fast · balanced · studio_max · custom)"]
    Config --> D["Camino D: 3D Paramétrico BVH PBR<br/>(RGB + Depth + Normals + Masks)<br/>-> Micro-Refinador (FLUX / SD-Turbo + LoRA)<br/>-> Re-Stamp de texto nítido"]
    D -->|"sin refinador o error"| C["Camino C: Qdrant VisualAtomStore<br/>Composición 2DGS verificada<br/>(0 VRAM)"]
    C -->|"sin átomos gs2d"| B["Camino B: Director .gax<br/>-> Micro-Refinador + LoRA<br/>-> Re-Stamp de texto nítido"]
    B -->|"sin refinador o error"| A["Camino A: Fallback Rust puro<br/>(BVH PBR + SSS + Detalle de piedra o .gax)<br/>(0 VRAM, reutiliza buffers de D)"]
    A --> Out["Salidas Alineadas:<br/>RGB · Depth · Normals · Masks · SVG · GIF"]
    D --> Out
    C --> Out
    B --> Out
```

| Camino | Qué ejecuta | ¿Requiere GPU externa? | Garantía |
| :---: | :--- | :---: | :--- |
| **Camino D** | `ParametricMesh3DPlugin` (`.glb`/`.obj` BVH PBR) → micro-refinador opcional de 1–4 pasos (FLUX / SD-Turbo / Klein vía ComfyUI, A1111, OpenAI-compatible o custom) + **LoRAs** → re-estampado de texto nítido | Opcional (2–5 GB VRAM destilados) | Geometría, pose, manos y tipografía exactas |
| **Camino C** | Composición con átomos `gs2d` verificados en **Qdrant `VisualAtomStore`** (recolor OKLCH, sombras e iluminación) | **No (`0 VRAM`)** | Recomposición fotográfica instantánea de activos reales |
| **Camino B** | `HybridDirectorPipeline`: escena `.gax` → micro-refinador opcional + LoRA → texto nítido | Opcional | Composición exacta + texto/logos WCAG |
| **Camino A** | Fallback garantizado en Rust puro: BVH PBR (con **SSS**, **micro-detalle 3D de piedra/grano** y cielos **`golden_hour`/`blue_hour`**) o `rust-raymarch3d` / `rust-cpu` / `python-numpy` | **No (`0 VRAM`)** | **100% uptime** — reutiliza los buffers 3D de D en `0 ms` si falla el refinador |

---

## Reality Modules y Monumentos Oficiales (`v1.4.1`)

Un **Reality Module** ([spec/REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md)) empaqueta de forma modular cualquier combinación de:
- **Malla 3D `.glb`/`.obj`** procedural o en archivo (`mesh_builder` / `mesh_path`)
- **Escena `.gax` de respaldo** (`gax_scene`)
- **Átomos 2DGS en Qdrant** (`qdrant_atom_ids`)
- **Slots declarativos LoRA** (`lora_adapters`: `name`, `weight`, `trigger`)
- **Presets de cámara y material PBR** (`golden_hour`, `blue_hour`, `wide_aerial`)

#### Monumentos Oficiales Integrados (`0 MB VRAM`, Camino A BVH PBR en Rust puro)

| `arcos_queretaro` (Querétaro, México · `185.4 KiB`) | `eiffel_tower` (París, Francia · `682.4 KiB`) |
| :---: | :---: |
| <img src="docs/assets/reality_arcos_queretaro.png" alt="Los Arcos de Querétaro" width="420"> | <img src="docs/assets/reality_eiffel_tower.png" alt="Tour Eiffel Paris" width="260"> |
| Basamentos escalonados, pilastras, impostas, arcos de medio punto, bóvedas de cañón, dovelas, cornisa y canal de agua | Basamentos centrados, 4 patas curvas con celosía **X-bracing**, 4 arcos, 3 miradores, cúpula de linterna y antena |
| `800×520` CPU: **`40.27 ms` (`ultra_fast`)** · **`55.08 ms` (`balanced`)** · **`75.10 ms` (`studio_max`)** | `640×800` CPU: **`40.99 ms` (`ultra_fast`)** · **`54.04 ms` (`balanced`)** · **`77.07 ms` (`studio_max`)** |
| Slot LoRA: `arcos_queretaro_cantera_v1` | Slot LoRA: `eiffel_tower_paris_v1` |

### Muestra Fotorrealista — Camino D (`Director 3D → Micro-Refinador → Re-Stamp`) y Camino C (`0 VRAM` 2DGS)

> El **Camino D** bloquea cámara, encuadre, geometría y tipografía usando los canales alineados `RGB + Depth + Normals + Masks` de GraphAxis y delega la micro-textura fotográfica a **cualquier** refinador externo (`FLUX`, `SD-Turbo`, `ComfyUI`, `A1111`, `OpenAI-compatible` o un `PhotoRefinerPlugin` propio). El **Camino C** corre **100% en CPU con `0 MB VRAM`** codificando fotografía real a átomos 2D Gaussian Splatting en Rust puro dentro de Qdrant.

#### Camino D — `arcos_queretaro` (`99.2 ms` Director 3D → `Depth + Normals` → DSLR Fiel + Texto Nítido)
![Tríptico Camino D Arcos de Querétaro](docs/assets/path_d_arcos_queretaro.png)

#### Camino D — `eiffel_tower` (`95.9 ms` Director 3D → `Depth + Normals` → DSLR Fiel + Texto Nítido)
![Tríptico Camino D Tour Eiffel](docs/assets/path_d_eiffel_tower.png)

#### Camino C — Composición Fotográfica 2DGS `0 VRAM` (`328.0 ms` fit · `8.5 ms` render · `PSNR 32.81 dB` · `SSIM 0.9263`)
![Composición Fotográfica 2DGS Camino C](docs/assets/path_c_2dgs_photo_compose.png)

---

## Recetas Listas para Usar

### 1. Renderizar Monumentos sin GPU (`0 MB VRAM`, Camino A)
```python
from graphaxis import PhotoRealismCascade

cascade = PhotoRealismCascade()
arcos = cascade.render(module_id="arcos_queretaro", preset="golden_hour", width=800, height=520, quality="balanced")
eiffel = cascade.render(module_id="eiffel_tower", preset="blue_hour", width=640, height=800, quality="studio_max")
print(arcos.path_used, arcos.total_ms, arcos.fallback_chain)
```

### 2. Conectar FLUX / SD-Turbo / ComfyUI / A1111 + LoRA (Camino D → Fallback automático `C → B → A`)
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
    overlay_title="Querétaro, México",  # se re-estampa nítido DESPUÉS del refinado
)
# Si el refinador externo falla o está apagado, GraphAxis reutiliza automáticamente el render 3D en Camino A.
```

En **ComfyUI**, `UniversalPhotoRefiner` sustituye `{{prompt}}`, `{{init_image}}`, `{{depth_image}}`, `{{normals_image}}`, `{{denoise}}`, `{{steps}}`, `{{cfg}}`, `{{seed}}`, `{{LORAS_JSON}}`, `{{LORA_NAME}}` y `{{LORA_WEIGHT}}`. En **A1111/Forge**, añade `<lora:nombre:peso>` y triggers deduplicados automáticamente.

### 3. Composición Fotográfica 2DGS sobre Qdrant (Camino C, `0 VRAM`)
```python
from graphaxis import (
    AtomPlacement, VisualAtomStore, compose_2dgs_scene, fit_image_to_2dgs, render_2dgs,
)

# Ajusta cualquier imagen a Gaussianas 2D independientes de resolución (~477 ms, PSNR 36.5 dB, SSIM 0.977)
atom, _ = fit_image_to_2dgs(rgba, n_gaussians=1500, steps=120, max_dim=256)
recolored = atom.recolor_oklch("#10b981", strength=0.88, source_hex="#f97316", tolerance=0.32)
out_512 = render_2dgs(recolored, width=512, height=512)  # ~11.2 ms CPU

# Registra y compone activos 2DGS desde Qdrant con sombras + recolor OKLCH + iluminación
with VisualAtomStore() as store:
    store.register_2dgs_image("catalog/item", rgba, name="product orb", tags=["product"])
    comp = compose_2dgs_scene(
        [AtomPlacement(atom_id="catalog/item", dx=-0.2, scale=0.6, drop_shadow=True)],
        store=store,
    )
```

### 4. Edición Semántica sin SAM ni GroundingDINO (`select_regions_semantic`)
```python
from graphaxis import EditOp, HybridImageEditor

editor = HybridImageEditor(photo_rgba, n_regions=16)
result = editor.apply([
    EditOp.from_dict({"op": "recolor", "query": "césped verde", "color": "#2563eb", "feather_px": 2}),
    EditOp.from_dict({"op": "bokeh", "position": "background", "radius": 8}),
])
# Los píxeles fuera de la máscara permanecen 100% bit-idénticos.
```

### 5. Crear y Cargar un Reality Module Propio (`module.yaml`)
Crea una carpeta `./mis_modulos/chichen_itza/module.yaml`:

```yaml
module_id: chichen_itza
name: El Castillo (Chichén Itzá)
version: 1.0.0
category: landmark_architecture
description: Pirámide maya escalonada en Yucatán, México con presets de iluminación.
tags: [mexico, yucatan, maya, pyramid, landmark]
verified: true
mesh_path: model.glb       # debe permanecer dentro de la carpeta del módulo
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

registry = RealityModuleRegistry(extra_dirs=["./mis_modulos"])
res = PhotoRealismCascade(registry=registry).render(module_id="chichen_itza", preset="golden_hour")
```

---

## Perfiles de Configuración Velocidad/Calidad (`v1.3.0+`)

Ajusta velocidad vs. calidad desde variables de entorno, por escena con `META quality=ultra_fast|balanced|studio_max`, desde Python (`GraphAxisConfig`), FastAPI o MCP:

| Parámetro | `ultra_fast` | `balanced` (por defecto) | `studio_max` |
| :--- | :---: | :---: | :---: |
| `raymarch_steps` (SDF 3D) | `72` | `108` | `160` |
| `ao_samples` (AO 3D) | `3` | `4` | `5` |
| `reflection_steps` | `16` | `24` | `36` |
| `gi_rays` (hemisferio 3D) | `4` | `6` | `6` |
| `radiance_max_grid` (GI 2D) | `96` | `144` | `192` |
| `mesh_shadow_samples` (BVH) | `1` | `2` | `4` |
| `splat_gaussians` (fit 2DGS) | `512` | `1024` | `2048` |
| `splat_steps` (Adam 2DGS) | `55` | `80` | `130` |
| `splat_max_dim` | `192` | `256` | `320` |
| `refiner_steps` / `strength` | `2` / `0.36` | `4` / `0.42` | `6` / `0.45` |

### Variables de Entorno

| Variable | Por defecto | Uso |
| :--- | :---: | :--- |
| `GRAPHAXIS_QUALITY` | `balanced` | `ultra_fast` \| `balanced` \| `studio_max` \| `custom` |
| `GRAPHAXIS_DEVICE` | `auto` | `auto` \| `gpu` \| `cpu` \| `npu` \| `numpy` |
| `GRAPHAXIS_THREADS` | auto | Límite de hilos Rayon CPU (`1..128`) |
| `GRAPHAXIS_CACHE_ENTRIES` | `32` | Entradas máximas de caché LRU (`0..256`, copia aislada) |
| `GRAPHAXIS_API_KEY` | sin clave | Exige `Authorization: Bearer <key>` en `/v1/*`, `/docs`, `/openapi.json` |
| `GRAPHAXIS_REFINER_PROVIDER` | `none` | `none` \| `comfyui` \| `a1111` \| `openai-compatible` |
| `GRAPHAXIS_REFINER_URL` | `""` | URL base del micro-refinador externo (con protección SSRF) |
| `GRAPHAXIS_REFINER_MODEL` | `""` | Nombre de modelo / checkpoint |
| `GRAPHAXIS_REFINER_STEPS` | `4` | Pasos por defecto del micro-refinador (`1..20`) |
| `GRAPHAXIS_REFINER_STRENGTH` | `0.42` | Fuerza `denoise` img2img (`0.05..0.95`) |
| `GRAPHAXIS_BLOCK_PRIVATE_URLS` | desactivado | Activar para bloquear URLs privadas/loopback en despliegues multi-tenant |

---

## Benchmarks Reales

### Backend Dual 2D (`rust-wgpu` Vulkan GPU vs `rust-cpu` Rayon vs `python-numpy`)
Medidos en **`AMD Radeon 890M Graphics (RADV GFX1150)`** + CPU de 24 hilos (`01_cyber_sunset`, incluyendo los 4 canales `RGB + Depth + Normals + Masks`):

| Resolución | `rust-wgpu` (GPU Vulkan) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **2.08 ms** (~480 FPS) | 19.17 ms | 229.57 ms |
| **1024 × 1024** | **5.99 ms** (~167 FPS) | 72.62 ms | — |

### Perfiles Configurables y Caché (`v1.3.0+`, `640×640` CPU, `0 MB VRAM`)

| Carga (`640×640` CPU) | `ultra_fast` (Aceleración / SSIM / PSNR) | `balanced` (Aceleración / SSIM / PSNR) | `studio_max` |
| :--- | :---: | :---: | :---: |
| **Mesh3D BVH PBR** (`6,144` triángulos) | **32.99 ms** (`1.85×` · `0.9894` · `39.80 dB`) | **42.29 ms** (`1.44×` · `0.9925` · `40.23 dB`) | 60.86 ms |
| **Radiance Cascades GI 2D** (`neon_gi_2d`) | **22.26 ms** (`1.20×` · `0.9980` · `51.33 dB`) | **24.45 ms** (`1.09×` · `0.9982` · `52.94 dB`) | 26.68 ms |
| **Rebote de Color GI 3D** (`gi_color_bleed_3d`) | **110.65 ms** (`1.26×` · `0.9792` · `31.89 dB`) | **134.97 ms** (`1.03×` · `0.9993` · `51.41 dB`) | 138.90 ms |
| **Vidrio/Cromo 3D** (`chrome_glass_sculpture`) | **114.56 ms** (`1.15×` · `0.9808` · `32.85 dB`) | **124.81 ms** (`1.05×` · `0.9944` · `39.55 dB`) | 131.20 ms |
| **Balón 3D PBR** (`soccer_ball_3d`) | **91.74 ms** (`1.07×` · `0.9781` · `31.08 dB`) | **95.14 ms** (`1.03×` · `0.9957` · `41.41 dB`) | 98.02 ms |
| **2DGS en Rust puro** (`1,500`g, `120` pasos) | — | **477.1 ms fit / 11.2 ms render** (`36.51 dB` · `0.9768`) | — |
| **Caché LRU acotada (`GraphAxisEngine`)** | **0.94 – 1.53 ms** (copia aislada) | **0.94 – 1.53 ms** | **0.94 – 1.53 ms** |

### Reality Modules de Monumentos (`v1.4.1`, CPU, `0 MB VRAM`, Camino A)

| Módulo | Resolución | Tamaño `.glb` | `ultra_fast` | `balanced` | `studio_max` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`arcos_queretaro`** | `800 × 520` | `185.4 KiB` | **40.27 ms** | **55.08 ms** | **75.10 ms** |
| **`eiffel_tower`** | `640 × 800` | `682.4 KiB` | **40.99 ms** | **54.04 ms** | **77.07 ms** |

### Economía de Tokens y Tolerancia a Fallos: SVG crudo vs `.gax` ([Reporte completo](docs/BENCHMARK_SVG_VS_GAX.md))

| Métrica | SVG crudo | GraphAxis `.gax` IR |
| :--- | :---: | :---: |
| **Tokens promedio (5 escenas)** | base | **32.7% menos tokens** (hasta **54.3%** en diagramas) |
| **Edición quirúrgica (`PATCH` vs regenerar SVG)** | 607 tokens | **26 tokens (95.7% menos)** |
| **Recuperación ante fallos de LLM (10 casos)** | 0% (XML estricto) | **90%** (Auto-Healer) |
| **Canales por render** | 1 (RGB) | **4 alineados (RGB + Depth + Normals + Masks)** |

---

## Comparativa Honesta vs FLUX / GroundingDINO / SAM

| Capacidad | GraphAxis (Core Zero-Diffusion) | FLUX + GroundingDINO + SAM |
| :--- | :--- | :--- |
| **Pósters, Ads, UI, diagramas, pixel art, SVG** | **Gana** — texto y logos exactos, WCAG verificado, 2–7 ms | Más lento, deforma texto chico y logos |
| **Edición local no destructiva** *(recolor OKLCH, bokeh, inpaint armónico, warp, overlays)* | **Gana** — ~30–50 ms, píxeles intactos **100% bit-idénticos** | 15s–minutos, riesgo de alterar el resto |
| **Ediciones quirúrgicas por `node_id`** | **Gana** — `PATCH` en **< 7 ms** | Re-difusión completa |
| **Comprensión espacial determinista** | **Gana** — matemática exacta sin alucinaciones | Requiere VLM pesado |
| **Monumentos 3D y productos** *(`arcos_queretaro`, `eiffel_tower`, `.glb`/`.obj`)* | **Gana en exactitud geométrica y velocidad** — `40–77 ms` CPU (`0 VRAM`), conecta Camino D para textura DSLR | Más lento, altera geometría entre ángulos |
| **Fotorrealismo humano/DSLR desde cero** | **Cascada modular `D → C → B → A`** — conecta refinador 2–4 pasos (FLUX/SD-Turbo) + LoRA guiado por `Depth + Normals + Masks` (fallback limpio a Camino A `0 VRAM` si no hay GPU) | **Gana solo** (con más VRAM y menor control de pose/texto) |
| **Consumo de memoria** | **~50 MB RAM**, 0 GB VRAM de difusión | 12–24 GB VRAM |

---

## Inicio Rápido en 60 Segundos y CLI

### Opción A — Ruedas precompiladas (`cp310-abi3`, 5 segundos, sin Rust)
```bash
# Descarga el wheel de tu SO/arquitectura desde:
# https://github.com/leuyim/graphaxis/releases/latest
pip install graphaxis-1.4.3-cp310-abi3-*.whl "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9"
```

### Opción B — Docker / Hugging Face Spaces
```bash
docker compose up --build
# Abre http://127.0.0.1:7860
```
Consulta [docs/HUGGINGFACE_SPACES.md](docs/HUGGINGFACE_SPACES.md) para desplegar la demo gratuita en CPU en Hugging Face Spaces.

### Opción C — Desde código fuente
```bash
git clone https://github.com/leuyim/graphaxis.git
cd graphaxis
python3 -m venv .venv && source .venv/bin/activate
pip install maturin && pip install -e ".[qdrant,server,dev]"
maturin develop --release
```

### Comandos CLI
```bash
graphaxis devices                                           # Detectar GPUs Vulkan, cores CPU y proveedores ONNX/NPU
graphaxis demo --out-dir demo_out                           # Renderizar escenas de muestra sin LLM
graphaxis serve --host 127.0.0.1 --port 8787 --device auto  # Iniciar API FastAPI + OpenAI Drop-In + Web Studio
graphaxis mcp --device auto --memory-path .memory           # Iniciar servidor MCP stdio de 13 herramientas
graphaxis gen "atardecer sobre montañas" -o sunset.png \
  --provider ollama --model qwen2.5:14b --expert illustration_landscape:1.0
graphaxis svg2gax icono.svg -o icono.gax --preview icono.png
graphaxis create-expert mis_iconos --name "Mis Iconos" --from-dir ./svgs -o ./experts/mis_iconos
graphaxis edit photo.png -o edited.png --recolor center:#ec4899 --bokeh foreground
graphaxis img2graph photo.png -o scene.gax --mode hybrid --n-primitives 48 --preview recon.png
graphaxis understand scene.gax
graphaxis experts list
graphaxis bench --sizes 512,1024
graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md
```

---

## Referencia de API REST

Inicia con `graphaxis serve --host 127.0.0.1 --port 8787`. Todas las rutas `/v1/*` incluyen headers OWASP (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `Cache-Control: no-store`) y autenticación Bearer cuando `GRAPHAXIS_API_KEY` está definido:

| Método y Ruta | Auth | Descripción |
| :--- | :---: | :--- |
| `GET /` | Pública | Interfaz Web Studio interactiva |
| `GET /health` | Pública | Versión, backend de memoria y conteos |
| `GET /v1/config` | Bearer* | Configuración activa `GraphAxisConfig` y presets |
| `GET /v1/devices` | Bearer* | Detección de hardware (GPU Vulkan, CPU, NPU/ONNX) |
| `GET /v1/experts` | Bearer* | Lista de Expert Packs (`.gpack`), macros y Style DNA |
| `GET /v1/demos` | Bearer* | Escenas `.gax` de demostración |
| `POST /v1/graph/render` | Bearer* | Renderizar `.gax`/JSON (`quality`, `device`, `include_channels`, `include_svg`) |
| `POST /v1/graph/stream` | Bearer* | Streaming SSE progresivo nodo por nodo |
| `POST /v1/graph/patch` | Bearer* | Aplicar comandos diferenciales `PATCH` |
| `POST /v1/graph/understand` | Bearer* | Análisis espacial, simetría y contraste (`.gax` o imagen) |
| `POST /v1/graph/img2graph` | Bearer* | Descomponer imagen a `.gax` editable con SSIM/PSNR/ΔE |
| `POST /v1/graph/svg2gax` | Bearer* | Importación segura XXE de SVG a `.gax` |
| `POST /v1/graph/fit_2dgs` | Bearer* | Ajustar imagen a átomo 2DGS en Rust puro (`.gs2d.json`) |
| `POST /v1/graph/compose_2dgs` | Bearer* | Componer átomos 2DGS verificados desde Qdrant |
| `POST /v1/graph/render_mesh3d` | Bearer* | Raytracer `.obj`/`.glb` (o `torus_knot`) con BVH PBR, textura y HDRI |
| `POST /v1/graph/refine` | Bearer* | `HybridDirectorPipeline` (`Director → Refiner → Re-Stamp`) |
| `POST /v1/graph/select_regions` | Bearer* | Selector semántico de regiones sin SAM (EN/ES + LLM opcional) |
| `POST /v1/images/generations` | Bearer* | **OpenAI Drop-In** (compatible con Open WebUI y n8n) |
| `POST /v1/images/edits` | Bearer* | **OpenAI Drop-In** de edición local no destructiva |
| `GET /v1/memory/search` | Bearer* | Búsqueda híbrida Graph-RAG en Qdrant |
| `GET /v1/atoms` | Bearer* | Listar/buscar átomos verificados `gax_3d`, `gax_2d` y `gs2d` |
| `GET /v1/atoms/{atom_id}` | Bearer* | Obtener un átomo visual verificado |
| `GET /v1/reality/modules` | Bearer* | Listar/buscar **Reality Modules** (`arcos_queretaro`, `eiffel_tower`) |
| `POST /v1/reality/render` | Bearer* | Ejecutar la **cascada `D → C → B → A`** (con refinador y LoRAs opcionales) |

*\*Bearer solo cuando `GRAPHAXIS_API_KEY` está configurado.*

### Open WebUI y n8n
- **Open WebUI:** *Admin → Settings → Images → OpenAI*, URL `http://127.0.0.1:8787/v1`, Modelo `graphaxis`.
- **n8n:** nodo HTTP Request `POST http://127.0.0.1:8787/v1/images/generations` con `{"demo":"02_marketing_poster","size":"864x1080","n":1}`.

---

## Referencia del Servidor MCP (13 Herramientas)

Compatible con **Fermion Collider** ([docs/FERMION_COLLIDER.md](docs/FERMION_COLLIDER.md), [`examples/collider/mcp_graphaxis.json`](examples/collider/mcp_graphaxis.json)), **Claude Desktop**, **Cursor**, **Windsurf** y **Smithery** ([`smithery.yaml`](smithery.yaml), [docs/MCP_DIRECTORIES.md](docs/MCP_DIRECTORIES.md)):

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

| # | Herramienta MCP | Función |
| :---: | :--- | :--- |
| 1 | `render_graph` | Renderiza escenas `.gax` (`width`, `height`, `device`, `quality`, `include_svg`) |
| 2 | `patch_graph` | Aplica `PATCH` diferencial y re-renderiza |
| 3 | `understand_image` | Topología espacial, simetría, contraste y regiones |
| 4 | `img2graph` | Descompone imagen base64 en `.gax` con SSIM/PSNR/ΔE |
| 5 | `edit_image` | Recolor OKLCH, `relight`, `replace_bg`, bokeh, inpaint, warp y overlay |
| 6 | `list_and_stack_experts` | Lista o apila Expert Packs `.gpack` con contexto RAG |
| 7 | `svg_to_gax` | Importa SVG (protegido contra XXE) a `.gax` |
| 8 | `fit_2dgs` | Ajusta imagen base64 a átomo 2DGS en Rust puro (`0 VRAM`) |
| 9 | `search_visual_atoms` | Busca/obtiene átomos verificados `gax_3d`, `gax_2d` y `gs2d` en Qdrant |
| 10 | `refine_scene` | `HybridDirectorPipeline` (`Director → Refiner → Re-Stamp`) |
| 11 | `render_mesh3d` | Raytracer `.obj`/`.glb` (o `torus_knot`) BVH PBR (`0 VRAM`) |
| 12 | `compose_2dgs` | Compone átomos 2DGS verificados con sombras y recolor OKLCH |
| 13 | `render_reality_module` | Lista o renderiza **Reality Modules** (`arcos_queretaro`, `eiffel_tower`) vía **`D → C → B → A`** |

---

## Primitivas `.gax` y 9 Expert Packs Integrados

- **16 primitivas 2D:** `bg_grad`, `sdf_circle`, `sdf_ring`, `sdf_arc`, `sdf_box`, `sdf_rbox`, `sdf_capsule`, `sdf_ellipse`, `sdf_star`, `sdf_polygon`, `diffusion_curve`, `bezier`, `gaussian2d`, `fbm_ridge`, `noise_field`, `text`.
- **8 primitivas 3D (`META mode=3d`):** `sdf3d_sphere`, `sdf3d_box`, `sdf3d_rbox`, `sdf3d_torus`, `sdf3d_cylinder`, `sdf3d_capsule`, `sdf3d_cone`, `sdf3d_plane`.
- **7 texturas PBR procedurales + bump:** `none`, `leather`, `metal`, `marble`, `carbon`, `water`, `wood`, `fabric`.
- **6 modos de mezcla:** `normal`, `multiply`, `screen`, `overlay`, `add`, `soft_light`.
- **7 cielos analíticos / IBL:** `studio`, `white_studio`, `sunset`, `cyber`, `night`, `golden_hour`, `blue_hour`.
- **9 Expert Packs integrados (`.gpack`):** `marketing_ui`, `tech_diagrams`, `illustration_landscape`, `pixel_art`, `photo_editor`, `vector_icons`, `studio_cinema`, `studio_3d`, `gi_neon_studio`.

---

## Seguridad y Endurecimiento OWASP

GraphAxis pasó **15 ciclos de estabilidad y limpieza** y **5 ciclos de auditoría OWASP Top 10 (A01–A10)**, verificados con **`128` pruebas `pytest`** y **`9` unit tests en Rust** (`0` warnings):

- **Cero `eval` / `exec` / shell sinks**; validación estricta en Pydantic y Rust (`MAX_DIM`, `MAX_NODES`, `MAX_3D_NODES`, flotantes finitos, detección de ciclos DAG y rechazo de CR/LF/NUL).
- **Protección SSRF y redirecciones:** `validate_service_url` + `follow_redirects=False` en Qdrant y refinadores externos; `GRAPHAXIS_BLOCK_PRIVATE_URLS` opcional.
- **Protección XXE y decompression bombs:** bloqueo DTD/ENTITY y límite de profundidad XML en SVG; `Image.MAX_IMAGE_PIXELS` y límites de tamaño en subidas/mallas (`16–20 MiB`).
- **Defensa contra path traversal e inyección:** `RealityModuleRegistry` confina manifiestos/activos dentro de cada carpeta de módulo y elimina callables; `LoraAdapter` bloquea `<`, `>`, `..`, `/`, `\`, CR/LF/NUL y acota pesos.
- **Anti-envenenamiento en Qdrant:** solo se persisten y consultan registros con `verified=True`.
- **Headers OWASP** (`CSP`, `X-Content-Type-Options`, `X-Frame-Options`, `COOP`, `CORP`, `no-store`) en todas las respuestas FastAPI incluyendo `401`/`413`.

---

## Contribuir

- **Expert Packs (`.gpack`):** añade una carpeta en `python/graphaxis/experts/builtin/<tu_experto>/` siguiendo [spec/EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md).
- **Reality Modules:** añade un monumento, producto o escena arquitectónica siguiendo [spec/REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md) (como `arcos_queretaro` y `eiffel_tower`).
- Ejecuta `pytest -q && cargo test --workspace` antes de abrir un Pull Request.

## Licencia y Autoría

MIT — desarrollado por **[Dim Works](https://www.dimworks.org)**. Ver [LICENSE](LICENSE).
