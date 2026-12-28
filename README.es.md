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

GraphAxis le da a **cualquier LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, gateways FastAPI, OpenAI) un **lienzo cartesiano normalizado y centrado** (`x, y ∈ [-1, 1]`, profundidad `z ∈ [0, 1]`) respaldado por **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + fallback NumPy**. En lugar de modelos de difusión de 12–24 GB, el LLM emite grafos matemáticos compactos (`.gax`) o parches diferenciales (`PATCH`) que renderizan en **~2–6 ms en GPU** produciendo **RGB, Depth, Normals, Masks, SVG y GIF Timelapse**.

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

## Benchmarks Reales

Medidos en **`AMD Radeon 890M Graphics (RADV GFX1150)`** (Vulkan) + CPU de 24 hilos (`01_cyber_sunset`, `v0.2.3`, pipeline cacheado en estado estable, incluyendo los 4 canales `RGB + Depth + Normals + Masks`):

| Resolución | `rust-wgpu` (GPU Vulkan) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **2.08 ms** (~480 FPS) | 19.17 ms | 229.57 ms |
| **1024 × 1024** | **5.99 ms** (~167 FPS) | 72.62 ms | — |

> Sin CUDA, sin PyTorch y sin Docker obligatorio. `graphaxis` hace fallback automático `rust-wgpu` → `rust-cpu` → `python-numpy` y permite configurar `--device auto|gpu|cpu|npu`.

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
| **Fotorrealismo humano DSLR desde cero** | Fuera del core — conectar `PhotoRefinerPlugin` / `Parametric3DPlugin` usando `Depth + Normals + Masks` | **Gana** |
| **Consumo de memoria** | **~50 MB RAM**, 0 GB VRAM de difusión | 12–24 GB VRAM |

---

## Inicio Rápido (Sin compilar Rust)

### Opción A — Ruedas precompiladas (`cp310-abi3`, 5 segundos)
Desde `v0.2.4`, cada Release incluye wheels precompilados (compatibles con Python **3.10 – 3.14**) para **Linux `x86_64`**, **Linux `aarch64`**, **macOS `arm64`** y **Windows `x64`**:
```bash
pip install graphaxis-1.0.1-cp310-abi3-*.whl "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9"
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

## Integraciones Listas para Copiar/Pegar

- **MCP (`Claude Desktop`, `Cursor`, `Smithery`):** [`smithery.yaml`](smithery.yaml) y [docs/MCP_DIRECTORIES.md](docs/MCP_DIRECTORIES.md).
- **Open WebUI:** *Admin → Settings → Images → OpenAI* apuntando a `http://127.0.0.1:8787/v1` (modelo `graphaxis`).
- **n8n:** nodo HTTP Request `POST http://127.0.0.1:8787/v1/images/generations` con `{"demo":"02_marketing_poster","size":"864x1080","n":1}`.
- **Ollama / `llama.cpp` / vLLM / FastAPI:** `graphaxis gen "atardecer sobre montañas" -o sunset.png --provider ollama --model qwen2.5:14b --expert illustration_landscape:1.0`.

---

## Contribuir con Expert Packs (`.gpack`)

Puedes aportar nuevos expertos añadiendo una carpeta en `python/graphaxis/experts/builtin/<tu_experto>/` siguiendo [EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md) (`expert.yaml` + `macros/*.gax` + `exemplars/*.gax`). Ejecuta `pytest -v` para comprobar que todo pase `DualVerifier`.

## Licencia y Autoría

MIT — desarrollado por **[Dim Works](https://www.dimworks.org)**. Ver [LICENSE](LICENSE).
