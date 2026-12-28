# GraphAxis

**Cartesian, graph-indexed, zero-diffusion graphics engine for LLMs.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![Rust + wgpu](https://img.shields.io/badge/Core-Rust%20%2B%20wgpu%20Vulkan-orange.svg)](crates/graphaxis-core)
[![CI](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml/badge.svg)](https://github.com/leuyim/graphaxis/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/leuyim/graphaxis)](https://github.com/leuyim/graphaxis/releases)

**[Español](README.es.md)** · [IR Spec](spec/GRAPH_IR_v1.md) · [Expert Pack Spec](spec/EXPERT_PACK_v1.md) · [Security](SECURITY.md)

GraphAxis gives **any LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, FastAPI gateways, OpenAI) a deterministic **normalized centered Cartesian canvas** (`x, y ∈ [-1, 1]`, depth `z ∈ [0, 1]`) backed by a fast **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + NumPy fallback** engine. Instead of running heavy 12–24 GB diffusion models, LLMs emit compact mathematical graphs (`.gax`) or differential `PATCH` commands that render in **~2–6 ms on GPU** while outputting **RGB, Depth, Normals, Masks, SVG, and live Timelapse GIFs**.

---

## Visual Showcase

| Atmospheric Sunset (`fbm_ridge` + `noise_field`) | Marketing Poster (`swiss_vector` · WCAG 8.56) |
| :---: | :---: |
| ![Cyber Sunset](docs/assets/cyber_sunset.png) | ![Marketing Poster](docs/assets/marketing_poster.png) |

| Architecture Diagram (multiline + SVG export) | Bilateral Symmetry (`mirror_x` on `x=0`) |
| :---: | :---: |
| ![Tech Diagram](docs/assets/tech_diagram.png) | ![Pixel Sprite](docs/assets/pixel_sprite.png) |

### Native Multi-Channel Output (Zero Extra Cost)
![SDF Sculpture 4-Channel Output](docs/assets/sdf_sculpture_channels.png)

### Non-Destructive Hybrid Editing (Zero SAM / Zero GroundingDINO)
![Before and After Non-Destructive OKLCH Edit](docs/assets/edit_before_after.png)

### Live Node-by-Node Streaming Timelapse
<p align="center"><img src="docs/assets/timelapse.gif" alt="GraphAxis Timelapse" width="320"></p>

---

## Measured Benchmarks

Measured on **`AMD Radeon 890M Graphics (RADV GFX1150)`** (Vulkan) + 24-thread CPU (`01_cyber_sunset`, steady-state cached pipeline, including all 4 output channels `RGB + Depth + Normals + Masks`):

| Resolution | `rust-wgpu` (Vulkan GPU) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **3.88 ms** (~258 FPS) | 18.60 ms | 231.89 ms |
| **1024 × 1024** | **6.35 ms** (~157 FPS) | 66.19 ms | — |

> Zero CUDA, zero PyTorch, zero Docker required. `graphaxis` automatically selects `rust-wgpu` → `rust-cpu` → `python-numpy` and supports `--device auto|gpu|cpu|npu` (`npu` routes auxiliary ONNX ML workloads while rendering stays on GPU/CPU).

---

## Honest Comparison vs FLUX / GroundingDINO / SAM

| Capability | GraphAxis (Zero-Diffusion Core) | FLUX + GroundingDINO + SAM |
| :--- | :--- | :--- |
| **Marketing posters, Ads, UI, diagrams, pixel art, SVG** | **Winner** — exact text/logos, WCAG verified, 2–7 ms render | Slower, inconsistent small text/logos |
| **Non-destructive local edits** *(OKLCH recolor, bokeh, harmonic fill, warp, overlays)* | **Winner** — ~30–50 ms, untouched pixels **100% bit-identical** | 15s–minutes, risks altering untouched areas |
| **Surgical edits** *(move/recolor node by ID)* | **Winner** — `PATCH` in **< 7 ms** | Full re-diffusion |
| **Deterministic spatial understanding** *(above/below/inside/occlusion/symmetry)* | **Winner** — exact math, zero hallucinations | Requires heavy VLM |
| **Photorealistic human/DSLR synthesis from scratch** | Out of core scope — use optional `PhotoRefinerPlugin` / `Parametric3DPlugin` fed by core `Depth + Normals + Masks` | **Winner** |
| **Memory footprint** | **~50 MB RAM**, 0 GB diffusion VRAM | 12–24 GB VRAM |

---

## 7 Unified Pillars

1. **Cartesian IR (`.gax`) + Relative Layout + Auto-Healer** — centered `[-1, 1]` + `z`, `Mat3x3` nesting, polar helpers, OKLCH/hex palette, `below`/`center_in`/`mirror_x`, differential `PATCH`, Markdown-fence stripping, and strict OWASP bounds (`0 eval`).
2. **Dual `graph2img` Renderer (`rust-wgpu` / `rust-cpu` / `python-numpy`)** — analytical SDFs + CSG (`smooth_union`, `subtract`, `intersect`, `mirror_x`, `repeat`), Bézier, 2D Gaussians, deterministic PCG-32 fBM noise, 2.5D Blinn-Phong lighting, embedded DejaVu fonts, SVG & GIF timelapse, and **4 aligned channels (`RGB + Depth + Normals + Masks`)**.
3. **`img2graph` Deconstructor & Non-Destructive Editor** — Lab+XY region segmentation (no SAM/DINO), coarse-to-fine anisotropic 2D Gaussian decomposition with real `SSIM / PSNR / Delta-E` verification, OKLCH luminance-preserving recolor, bokeh, mask-aware multi-scale harmonic inpaint, warp, and transparent overlays.
4. **Deterministic Understanding & Dual Verifier** — exact Cartesian bboxes, pairwise spatial relations, bilateral X symmetry, `summarize_for_llm()`, style-calibrated anti-FP/anti-FN `DualVerifier`, and `RefinementSession` with automatic *Best-So-Far* rollback.
5. **Expert Packs (`.gpack`)** — lightweight (<500 KB), training-free domain packs ("LoRAs without training") with stackable weights, declarative macros, Style DNA, 5 built-in packs (`marketing_ui`, `tech_diagrams`, `illustration_landscape`, `pixel_art`, `photo_editor`), and `create-expert` from reference images.
6. **Qdrant Visual Graph-RAG** — Named Vectors (`semantic` bilingual EN/ES + `structural` offline 32-dim), automatic cascade **`qdrant-server` → `qdrant-embedded` → `stateless`**, anti-poisoning gate (`verified=True` only), and strict `min_score` cutoff.
7. **Universal LLM Adapter, OpenAI Drop-In API, MCP Server & Live Web Studio** — works with Ollama, `llama.cpp`, vLLM, OpenAI, Claude, Cursor, Antigravity, and n8n.

---

## 60-Second Quickstart

### Install (from source)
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

### Edit, Decompose, Understand & Build Expert Packs
```bash
graphaxis edit photo.png -o edited.png --recolor center:#ec4899 --bokeh foreground
graphaxis img2graph photo.png -o scene.gax --mode hybrid --n-primitives 48 --preview recon.png
graphaxis understand scene.gax
graphaxis experts list
graphaxis create-expert my_style --name "My Style" --from-dir ./refs -o ./experts/my_style
```

### Live Web Studio & OpenAI Drop-In API
```bash
graphaxis serve --host 127.0.0.1 --port 8787 --device auto
# Open http://127.0.0.1:8787
# OpenAI Drop-In endpoints: POST /v1/images/generations & POST /v1/images/edits
# SSE live node-by-node stream: POST /v1/graph/stream
```

### MCP Server Configuration (Claude Desktop / Cursor / Antigravity)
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

### Device Control (`auto | gpu | cpu | npu`)
- `--device auto`: picks `rust-wgpu` Vulkan GPU → `rust-cpu` SIMD → `python-numpy`.
- `--device cpu`: 0 MB VRAM/UMA (ideal alongside large local LLMs).
- `--device gpu --gpu-index 0`: explicit Vulkan/WebGPU device.
- `--device npu`: routes optional auxiliary ONNX workloads to NPU providers while keeping SDF/Bezier rendering on GPU/CPU.

---

## Contributing Expert Packs (`.gpack`)

The easiest way to contribute is adding a single self-contained folder under `python/graphaxis/experts/builtin/<your_pack>/` following [EXPERT_PACK_v1.md](spec/EXPERT_PACK_v1.md) (`expert.yaml` + `macros/*.gax` + `exemplars/*.gax`). Run `pytest -v` to verify every exemplar passes `DualVerifier`.

## License

MIT — see [LICENSE](LICENSE).
