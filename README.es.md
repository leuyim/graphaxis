# GraphAxis

**Motor gráfico cartesiano, indexado por grafos y libre de difusión para LLMs.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Rust + wgpu](https://img.shields.io/badge/Core-Rust%20%2B%20wgpu%20Vulkan-orange.svg)](crates/graphaxis-core)
[![CI](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml/badge.svg)](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/leuyim/graphaxis)](https://github.com/leuyim/graphaxis/releases)

**[English](README.md)** · [Especificación IR](spec/GRAPH_IR_v1.md) · [Especificación Expert Packs](spec/EXPERT_PACK_v1.md) · [Seguridad](SECURITY.md)

GraphAxis le da a **cualquier LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, gateways FastAPI, OpenAI) un **lienzo cartesiano normalizado y centrado** (`x, y ∈ [-1, 1]`, profundidad `z ∈ [0, 1]`) respaldado por **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + fallback NumPy**. En lugar de modelos de difusión de 12–24 GB, el LLM emite grafos matemáticos compactos (`.gax`) o parches diferenciales (`PATCH`) que renderizan en **~2–6 ms en GPU** produciendo **RGB, Depth, Normals, Masks, SVG y GIF Timelapse**.

---

## Galería Visual

| Atardecer Atmosférico (`fbm_ridge` + `noise_field`) | Poster Marketing (`swiss_vector` · WCAG 8.56) |
| :---: | :---: |
| ![Cyber Sunset](docs/assets/cyber_sunset.png) | ![Marketing Poster](docs/assets/marketing_poster.png) |

| Diagrama Técnico (multilínea + export SVG) | Simetría Bilateral (`mirror_x` en `x=0`) |
| :---: | :---: |
| ![Tech Diagram](docs/assets/tech_diagram.png) | ![Pixel Sprite](docs/assets/pixel_sprite.png) |

### Salida Nativa Multi-Canal (Costo Extra Cero)
![Salida 4 Canales](docs/assets/sdf_sculpture_channels.png)

### Edición Híbrida No Destructiva (Sin SAM ni GroundingDINO)
![Antes y Después Edición OKLCH](docs/assets/edit_before_after.png)

### Timelapse en Streaming Nodo por Nodo
<p align="center"><img src="docs/assets/timelapse.gif" alt="GraphAxis Timelapse" width="320"></p>

---

## Benchmarks Reales

Medidos en **`AMD Radeon 890M Graphics (RADV GFX1150)`** (Vulkan) + CPU de 24 hilos (`01_cyber_sunset`, pipeline cacheado en estado estable, incluyendo los 4 canales `RGB + Depth + Normals + Masks`):

| Resolución | `rust-wgpu` (GPU Vulkan) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **3.88 ms** (~258 FPS) | 18.60 ms | 231.89 ms |
| **1024 × 1024** | **6.35 ms** (~157 FPS) | 66.19 ms | — |

> Sin CUDA, sin PyTorch y sin Docker obligatorio. `graphaxis` hace fallback automático `rust-wgpu` → `rust-cpu` → `python-numpy` y permite configurar `--device auto|gpu|cpu|npu`.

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

## Inicio Rápido (60 segundos)

```bash
git clone https://github.com/leuyim/graphaxis.git
cd graphaxis
python3 -m venv .venv && source .venv/bin/activate
pip install maturin && pip install -e ".[qdrant,server,dev]"
maturin develop --release

# Prueba instantánea sin LLM
graphaxis devices
graphaxis demo --out-dir demo_out
graphaxis bench --sizes 512,1024

# Generar con Ollama / llama.cpp / vLLM / FastAPI / OpenAI
graphaxis gen "atardecer sobre montañas con reflejo en agua" \
  -o sunset.png --provider ollama --model qwen2.5:14b --expert illustration_landscape:1.0

# Editar, descomponer, comprender y crear Expert Packs
graphaxis edit foto.png -o editada.png --recolor center:#ec4899 --bokeh foreground
graphaxis img2graph foto.png -o escena.gax --mode hybrid --n-primitives 48 --preview recon.png
graphaxis understand escena.gax
graphaxis experts list
graphaxis create-expert mi_estilo --name "Mi Estilo" --from-dir ./refs -o ./experts/mi_estilo

# Web Studio + API OpenAI Drop-In (/v1/images/generations & /v1/images/edits)
graphaxis serve --host 127.0.0.1 --port 8787 --device auto

# MCP Server (stdio JSON-RPC 2.0)
graphaxis mcp --device auto --memory-path .memory
```

---

## Contribuir con Expert Packs (`.gpack`)

Puedes aportar nuevos expertos añadiendo una carpeta en `python/graphaxis/experts/builtin/<tu_experto>/` siguiendo [EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md) (`expert.yaml` + `macros/*.gax` + `exemplars/*.gax`). Ejecuta `pytest -v` para comprobar que todo pase `DualVerifier`.

## Licencia

MIT — ver [LICENSE](LICENSE).
