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


**[English](README.md)** · [Especificación IR](spec/GRAPH_IR_v1.md) · [Especificación Expert Packs](spec/EXPERT_PACK_v1.md) · [Benchmark SVG vs `.gax`](docs/BENCHMARK_SVG_VS_GAX.md) · [Seguridad](SECURITY.md) · [HF Spaces](docs/HUGGINGFACE_SPACES.md) · [Directorios MCP](docs/MCP_DIRECTORIES.md)

GraphAxis le da a **cualquier LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, gateways FastAPI, OpenAI) un **lienzo cartesiano normalizado y centrado** (`x, y ∈ [-1, 1]`, profundidad `z ∈ [0, 1]`) respaldado por **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + fallback NumPy**. En lugar de modelos de difusión de 12–24 GB, el LLM emite grafos matemáticos compactos (`.gax`), escenas **`MODE 3D` PBR**, parches diferenciales (`PATCH`) o átomos **2D Gaussian Splatting** en Rust puro que renderizan en **~2–6 ms en GPU (2D)** o **~11–179 ms en CPU (0 MB VRAM)** produciendo **RGB, Depth, Normals, Masks, SVG y GIF Timelapse**.

---

## Galería Visual

| Atardecer Atmosférico (`fbm_ridge` + `noise_field`) | Poster Marketing (`swiss_vector` · WCAG 8.56) |
| :---: | :---: |
| ![Cyber Sunset](docs/assets/cyber_sunset.png) | ![Marketing Poster](docs/assets/marketing_poster.png) |

| Diagrama Técnico (multilínea + export SVG) | Simetría Bilateral (`mirror_x` en `x=0`) |
| :---: | :---: |
| ![Tech Diagram](docs/assets/tech_diagram.png) | ![Pixel Sprite](docs/assets/pixel_sprite.png) |

### Así se ve un grafo `.gax` real por dentro

Escena real de 11 líneas (`05_sdf_sculpture`) usando `smooth_union`, `subtract`, aura Gaussiana 2D e iluminación 2.5D Blinn-Phong:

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

#### Salida Nativa 4 Canales (Costo Extra Cero: RGB + Depth + Normals + Masks)
![Salida 4 Canales](docs/assets/sdf_sculpture_channels.png)

### Edición Híbrida No Destructiva (Sin SAM ni GroundingDINO)
![Antes y Después Edición OKLCH](docs/assets/edit_before_after.png)

### Timelapse en Streaming Nodo por Nodo
<p align="center"><img src="docs/assets/timelapse.gif" alt="GraphAxis Timelapse" width="320"></p>

---

## Novedades `v1.0.1` — Motor Matemático Híbrido (`0 MB VRAM`)

#### Raymarching 3D PBR (`MODE 3D`, Cook-Torrance GGX, sombras suaves IQ, AO SDF, reflejos y vidrio Fresnel)
| Balón 3D Icosaédrico Exacto (`149.6 ms` CPU) | Cromo + Torus + Reflejos Emisivos (`163.5 ms` CPU) |
| :---: | :---: |
| ![Balón 3D PBR](docs/assets/studio_3d_soccer.png) | ![Escultura 3D PBR](docs/assets/studio_3d_sculpture.png) |

#### Iluminación Global Radiance Cascades sin ruido (`2D` y `3D`)
| Radiance Cascades GI 2D (`28.6 ms` CPU) | Rebote de Color GI 3D (`179.0 ms` CPU) |
| :---: | :---: |
| ![Radiance Cascades GI 2D](docs/assets/radiance_gi_2d.png) | ![Radiance Cascades GI 3D](docs/assets/radiance_gi_3d.png) |

#### Cinema HDR (`diffusion_curve` + ACES + Bokeh DoF + Bloom)
<p align="center"><img src="docs/assets/studio_cinema_hdr.png" alt="Studio Cinema HDR" width="380"></p>

#### 2D Gaussian Splatting en Rust puro (`fit_image_to_2dgs` / `compose_2dgs_scene` / `recolor_oklch`)
![Comparativa 2D Gaussian Splatting](docs/assets/splat2d_v100.png)

#### Trazador 3D de Mallas `.obj` / `.glb` con BVH PBR + HDRI en Rust puro (`v1.2.0`, `0 MB VRAM`)
<p align="center"><img src="docs/assets/mesh3d_bvh_pbr.png" alt="Mesh3D BVH PBR Torus Knot" width="420"></p>

```python
from graphaxis import VisualAtomStore, fit_image_to_2dgs, render_2dgs

# Ajusta cualquier imagen a Gaussianas 2D independientes de resolución (~477 ms, PSNR 36.5 dB, SSIM 0.977)
atom, _ = fit_image_to_2dgs(rgba, n_gaussians=1500, steps=120, max_dim=256)
recolored = atom.recolor_oklch("#10b981", strength=0.88, source_hex="#f97316", tolerance=0.32)
out_512 = render_2dgs(recolored, width=512, height=512)  # ~11.2 ms en CPU!

# Busca átomos visuales verificados 3D/2D/2DGS (Qdrant Server -> Embebido -> NumPy coseno)
with VisualAtomStore() as store:
    hits = store.search("3d soccer ball", kind="gax_3d", limit=3)
```

---

## Cascada Modular de Fotorrealismo (`D → C → B → A`) y `Reality Modules` (`v1.4.0`)

GraphAxis mantiene el núcleo **100% determinista y `0 MB VRAM`**, permitiendo conectar **cualquier** micro-refinador (FLUX, SD-Turbo, Klein, ComfyUI, A1111, OpenAI-compatible), **adaptadores LoRA**, **átomos 2DGS en Qdrant** o **mallas paramétricas `.glb`/`.obj`** mediante una cascada con fallback automático ([REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md)):

- **Camino D** — 3D paramétrico BVH PBR (`RGB + Depth + Normals + Masks`) → refinador opcional 1–4 pasos + LoRA → re-estampado de texto nítido.
- **Camino C** — Composición con átomos 2DGS verificados en **Qdrant `VisualAtomStore`** (`0 VRAM`).
- **Camino B** — Director `.gax` → refinador opcional + LoRA → re-estampado de texto nítido.
- **Camino A** — Fallback garantizado **`0 VRAM`** en Rust puro (reutiliza los buffers 3D de D en `0 ms` si falla el refinador), ahora con **Subsurface Scattering (SSS)**, **micro-detalle de piedra/grano 3D** y cielos **`golden_hour` / `blue_hour`**.

#### Módulos Oficiales Integrados (`0 MB VRAM`, Camino A BVH PBR en Rust puro)

| `arcos_queretaro` (Querétaro, México · `185.4 KiB`) | `eiffel_tower` (París, Francia · `682.4 KiB`) |
| :---: | :---: |
| <img src="docs/assets/reality_arcos_queretaro.png" alt="Los Arcos de Querétaro" width="420"> | <img src="docs/assets/reality_eiffel_tower.png" alt="Tour Eiffel Paris" width="260"> |
| `800×520` CPU: **`40.27 ms` (`ultra_fast`)** · **`55.08 ms` (`balanced`)** · **`75.10 ms` (`studio_max`)** | `640×800` CPU: **`40.99 ms` (`ultra_fast`)** · **`54.04 ms` (`balanced`)** · **`77.07 ms` (`studio_max`)** |

```python
from graphaxis import LoraAdapter, PhotoRealismCascade, RefinerConfig, UniversalPhotoRefiner

# 1. Modo independiente 0 VRAM (cae automáticamente a Camino A: BVH PBR en Rust puro)
cascade = PhotoRealismCascade()
res_a = cascade.render(module_id="arcos_queretaro", preset="golden_hour", width=800, height=520)

# 2. Conectar FLUX / SD-Turbo / ComfyUI + LoRA (Camino D, con fallback automático C -> B -> A)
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

Para aportar módulos nuevos como la **Torre Eiffel**, **Chichén Itzá** o productos, revisa [spec/REALITY_MODULE_v1.md](spec/REALITY_MODULE_v1.md).

---

## Benchmarks Reales

Medidos en **`AMD Radeon 890M Graphics (RADV GFX1150)`** (Vulkan) + CPU de 24 hilos (`01_cyber_sunset`, `v0.2.3`, pipeline cacheado en estado estable, incluyendo los 4 canales `RGB + Depth + Normals + Masks`):

| Resolución | `rust-wgpu` (GPU Vulkan) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **2.08 ms** (~480 FPS) | 19.17 ms | 229.57 ms |
| **1024 × 1024** | **5.99 ms** (~167 FPS) | 72.62 ms | — |

> Sin CUDA, sin PyTorch y sin Docker obligatorio. `graphaxis` hace fallback automático `rust-wgpu` → `rust-cpu` → `python-numpy` y permite configurar `--device auto|gpu|cpu|npu`.

### Perfiles Configurables y Caché `v1.3.0` (`0 MB VRAM`, `640×640` CPU)

Controla velocidad vs. calidad desde `GRAPHAXIS_QUALITY=ultra_fast|balanced|studio_max`, `META quality=...`, `GraphAxisConfig.from_preset(...)`, FastAPI (`GET /v1/config` + parámetro `quality`) o MCP:

| Carga (`640×640` CPU) | `ultra_fast` (Aceleración / SSIM / PSNR) | `balanced` (Aceleración / SSIM / PSNR) | `studio_max` |
| :--- | :---: | :---: | :---: |
| **Mesh3D BVH PBR** (`6,144` triángulos) | **32.99 ms** (`1.85×` · `0.9894` · `39.80 dB`) | **42.29 ms** (`1.44×` · `0.9925` · `40.23 dB`) | 60.86 ms |
| **Radiance Cascades GI 2D** (`neon_gi_2d`) | **22.26 ms** (`1.20×` · `0.9980` · `51.33 dB`) | **24.45 ms** (`1.09×` · `0.9982` · `52.94 dB`) | 26.68 ms |
| **Rebote de Color GI 3D** (`gi_color_bleed_3d`) | **110.65 ms** (`1.26×` · `0.9792` · `31.89 dB`) | **134.97 ms** (`1.03×` · `0.9993` · `51.41 dB`) | 138.90 ms |
| **Vidrio/Cromo 3D** (`chrome_glass_sculpture`) | **114.56 ms** (`1.15×` · `0.9808` · `32.85 dB`) | **124.81 ms** (`1.05×` · `0.9944` · `39.55 dB`) | 131.20 ms |
| **Balón 3D PBR** (`soccer_ball_3d`) | **91.74 ms** (`1.07×` · `0.9781` · `31.08 dB`) | **95.14 ms** (`1.03×` · `0.9957` · `41.41 dB`) | 98.02 ms |
| **Caché LRU acotada en `GraphAxisEngine`** | **0.94 – 1.53 ms** (copia aislada) | **0.94 – 1.53 ms** | **0.94 – 1.53 ms** |

```bash
export GRAPHAXIS_QUALITY=ultra_fast        # ultra_fast | balanced | studio_max | custom
export GRAPHAXIS_CACHE_ENTRIES=32          # caché LRU de render (0..256)
export GRAPHAXIS_DEVICE=auto               # auto | gpu | cpu | npu | numpy
```

### Benchmarks CPU `v1.0.1` — Motor Híbrido (`0 MB VRAM`, `640×640` / `512×512`)
| Característica | Resolución | Tiempo CPU Medido | Calidad |
| :--- | :---: | :---: | :---: |
| **Radiance Cascades GI 2D** (`gi_neon_studio/neon_gi_2d`) | 640 × 640 | **28.6 ms** | Cero ruido |
| **Cinema HDR + `diffusion_curve` + Bloom** (`studio_cinema`) | 640 × 640 | **35.7 ms** | ACES Filmic |
| **Balón 3D PBR** (`studio_3d/soccer_ball_3d`) | 640 × 640 | **149.6 ms** | Icosaedro exacto |
| **Cromo/Torus con Reflejos** (`chrome_glass_sculpture`) | 640 × 640 | **163.5 ms** | PBR 1 rebote |
| **Rebote de Color GI 3D** (`gi_neon_studio/gi_color_bleed_3d`) | 640 × 640 | **179.0 ms** | Hemisferio 6 dirs |
| **2DGS en Rust puro** (`1,500` Gaussianas, `120` pasos) | 256 → 512 | **477.1 ms fit / 11.2 ms render** | **PSNR 36.51 dB · SSIM 0.9768** |

### Economía de Tokens y Tolerancia a Fallos: SVG crudo vs `.gax` ([Reporte completo](docs/BENCHMARK_SVG_VS_GAX.md))
| Métrica | SVG crudo | GraphAxis `.gax` IR |
| :--- | :---: | :---: |
| **Tokens promedio (5 escenas)** | base | **32.7% menos tokens** (hasta **54.3%** en diagramas) |
| **Edición quirúrgica (`PATCH` vs regenerar SVG)** | 607 tokens | **26 tokens (95.7% menos)** |
| **Recuperación ante fallos de LLM (10 casos)** | 0% (XML estricto) | **90%** (Auto-Healer) |
| **Canales por render** | 1 (RGB) | **4 alineados (RGB + Depth + Normals + Masks)** |

Reproducible con `graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md` (o `--provider ollama --model qwen2.5:14b`).

---

## Comparativa Honesta vs FLUX / GroundingDINO / SAM

| Capacidad | GraphAxis (Core Zero-Diffusion) | FLUX + GroundingDINO + SAM |
| :--- | :--- | :--- |
| **Posters, Ads, UI, diagramas, pixel art, SVG** | **Gana** — texto y logos exactos, WCAG verificado, 2–7 ms | Más lento, deforma texto chico y logos |
| **Edición local no destructiva** *(recolor OKLCH, bokeh, inpaint armónico, warp, overlays)* | **Gana** — ~30–50 ms, píxeles intactos **100% bit-idénticos** | 15s–minutos, riesgo de alterar el resto |
| **Ediciones quirúrgicas por `node_id`** | **Gana** — `PATCH` en **< 7 ms** | Re-difusión completa |
| **Comprensión espacial determinista** | **Gana** — matemática exacta sin alucinaciones | Requiere VLM pesado |
| **Fotorrealismo humano/DSLR desde cero** | **Cascada modular `D → C → B → A` ([spec](spec/REALITY_MODULE_v1.md))** — conecta un refinador de 2–4 pasos (FLUX/SD-Turbo) + LoRA + `RealityModule` guiado por `Depth + Normals + Masks` (fallback limpio a Camino A `0 VRAM` si no hay GPU) | **Gana solo** (con más VRAM y menor control de pose/texto) |
| **Consumo de memoria** | **~50 MB RAM**, 0 GB VRAM de difusión | 12–24 GB VRAM |

---

## Inicio Rápido (Sin compilar Rust)

### Opción A — Ruedas precompiladas (`cp310-abi3`, 5 segundos)
Desde `v0.2.4`, cada Release incluye wheels precompilados (compatibles con Python **3.10 – 3.14**) para **Linux `x86_64`**, **Linux `aarch64`**, **macOS `arm64`** y **Windows `x64`**:
```bash
pip install graphaxis-1.4.1-cp310-abi3-*.whl "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9"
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

# Prueba instantánea sin LLM, importar SVG y benchmark IR
graphaxis devices
graphaxis demo --out-dir demo_out
graphaxis svg2gax icono.svg -o icono.gax --preview icono.png
graphaxis create-expert mis_iconos --name "Mis Iconos" --from-dir ./svgs -o ./experts/mis_iconos
graphaxis bench --sizes 512,1024
graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md
```

---

## Integraciones y Seguridad (`v1.0.1`)

- **9 Expert Packs integrados (`.gpack`):** `marketing_ui`, `tech_diagrams`, `illustration_landscape`, `pixel_art`, `photo_editor`, `vector_icons`, `studio_cinema`, `studio_3d`, `gi_neon_studio`.
- **13 herramientas MCP (`Claude Desktop`, `Cursor`, `Smithery`):** incluye `fit_2dgs`, `search_visual_atoms`, `refine_scene`, `render_mesh3d`, `compose_2dgs` y **`render_reality_module`**; ver [`smithery.yaml`](smithery.yaml) y [docs/MCP_DIRECTORIES.md](docs/MCP_DIRECTORIES.md).
- **Endpoints REST (`FastAPI`):** `/v1/atoms`, `/v1/graph/fit_2dgs`, `/v1/graph/compose_2dgs`, `/v1/graph/render_mesh3d`, `/v1/graph/refine`, `/v1/graph/select_regions`, **`/v1/reality/modules`** y **`/v1/reality/render`** con headers de seguridad en todas las respuestas (incluyendo `401`/`413`).
- **Endurecimiento y OWASP Top 10:** 15 ciclos de estabilidad y limpieza + 5 ciclos OWASP Top 10 (A01–A10) verificados con **128 pruebas pytest** y **9 unit tests en Rust** (0 warnings).
- **Open WebUI:** *Admin → Settings → Images → OpenAI* apuntando a `http://127.0.0.1:8787/v1` (modelo `graphaxis`).
- **n8n:** nodo HTTP Request `POST http://127.0.0.1:8787/v1/images/generations` con `{"demo":"02_marketing_poster","size":"864x1080","n":1}`.
- **Ollama / `llama.cpp` / vLLM / FastAPI:** `graphaxis gen "atardecer sobre montañas" -o sunset.png --provider ollama --model qwen2.5:14b --expert illustration_landscape:1.0`.

---

## Contribuir con Expert Packs (`.gpack`)

Puedes aportar nuevos expertos añadiendo una carpeta en `python/graphaxis/experts/builtin/<tu_experto>/` siguiendo [EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md) (`expert.yaml` + `macros/*.gax` + `exemplars/*.gax`). Ejecuta `pytest -v` para comprobar que todo pase `DualVerifier`.

## Licencia y Autoría

MIT — desarrollado por **[Dim Works](https://www.dimworks.org)**. Ver [LICENSE](LICENSE).
