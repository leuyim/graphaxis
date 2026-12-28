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

GraphAxis gives **any LLM** (Ollama, `llama.cpp`, vLLM, LM Studio, FastAPI gateways, OpenAI) a deterministic **normalized centered Cartesian canvas** (`x, y ∈ [-1, 1]`, depth `z ∈ [0, 1]`) backed by a fast **Rust (`wgpu` Vulkan/WebGPU + Rayon CPU SIMD) + NumPy fallback** engine. Instead of running heavy 12–24 GB diffusion models, LLMs emit compact mathematical graphs (`.gax`) or differential `PATCH` commands that render in **~2–6 ms on GPU** while outputting **RGB, Depth, Normals, Masks, SVG, and live Timelapse GIFs**.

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

## Measured Benchmarks

Measured on **`AMD Radeon 890M Graphics (RADV GFX1150)`** (Vulkan) + 24-thread CPU (`01_cyber_sunset`, `v0.2.3`, steady-state cached pipeline including all 4 output channels `RGB + Depth + Normals + Masks`):

| Resolution | `rust-wgpu` (Vulkan GPU) | `rust-cpu` (Rayon) | `python-numpy` fallback |
| :--- | :---: | :---: | :---: |
| **512 × 512** | **2.08 ms** (~480 FPS) | 19.17 ms | 229.57 ms |
| **1024 × 1024** | **5.99 ms** (~167 FPS) | 72.62 ms | — |

> Zero CUDA, zero PyTorch, zero Docker required. `graphaxis` automatically selects `rust-wgpu` → `rust-cpu` → `python-numpy` and supports `--device auto|gpu|cpu|npu` (`npu` routes auxiliary ONNX ML workloads while rendering stays on GPU/CPU).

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
| **Photorealistic human/DSLR synthesis from scratch** | Out of core scope — use optional `PhotoRefinerPlugin` / `Parametric3DPlugin` fed by core `Depth + Normals + Masks` | **Winner** |
| **Memory footprint** | **~50 MB RAM**, 0 GB diffusion VRAM | 12–24 GB VRAM |

---

## 7 Unified Pillars

1. **Cartesian IR (`.gax`) + Relative Layout + Auto-Healer** — centered `[-1, 1]` + `z`, `Mat3x3` nesting, lossless `.gax` round-trip, polar helpers, OKLCH/hex palette, `below`/`center_in`/`mirror_x`, differential `PATCH`, Markdown-fence stripping, and strict OWASP Top 10 hardening (`0 eval`, `0` unsafe sinks).
2. **Dual `graph2img` Renderer (`rust-wgpu` / `rust-cpu` / `python-numpy`)** — analytical SDFs + CSG (`smooth_union`, `subtract`, `intersect`, `mirror_x`, `repeat`), Bézier, 2D Gaussians, deterministic PCG-32 fBM noise, 2.5D Blinn-Phong lighting, embedded DejaVu fonts, XML-safe SVG & GIF timelapse, and **4 aligned channels (`RGB + Depth + Normals + Masks`)**.
3. **`img2graph` Deconstructor & Non-Destructive Editor** — Lab+XY region segmentation (no SAM/DINO), coarse-to-fine anisotropic 2D Gaussian decomposition with real `SSIM / PSNR / Delta-E` verification, OKLCH luminance-preserving recolor, bokeh, mask-aware multi-scale harmonic inpaint, warp, and transparent overlays.
4. **Deterministic Understanding & Dual Verifier** — exact Cartesian bboxes, pairwise spatial relations, bilateral X symmetry, `summarize_for_llm()`, style-calibrated anti-FP/anti-FN `DualVerifier`, and `RefinementSession` with automatic *Best-So-Far* rollback.
5. **Expert Packs (`.gpack`)** — lightweight (<500 KB), training-free domain packs ("LoRAs without training") with stackable weights, injection-safe declarative macros, Style DNA, 5 built-in packs (`marketing_ui`, `tech_diagrams`, `illustration_landscape`, `pixel_art`, `photo_editor`), and `create-expert` from reference images.
6. **Qdrant Visual Graph-RAG** — Named Vectors (`semantic` bilingual EN/ES + `structural` offline 32-dim), automatic cascade **`qdrant-server` → `qdrant-embedded` → `stateless`**, anti-poisoning gate (`verified=True` only), and strict `min_score` cutoff.
7. **Universal LLM Adapter, OpenAI Drop-In API, MCP Server & Live Web Studio** — works with Ollama, `llama.cpp`, vLLM, Open WebUI, n8n, Claude, Cursor, Antigravity, and Docker / Hugging Face Spaces.

---

## 60-Second Quickstart

### Option A — Prebuilt Wheels (No Rust Required — 5 seconds)
Starting with `v0.2.4`, GitHub Releases ship prebuilt `cp310-abi3` wheels (compatible with Python **3.10 – 3.14**) for **Linux `x86_64`**, **Linux `aarch64`**, **macOS `arm64`**, and **Windows `x64`**:
```bash
# Download the wheel matching your OS/arch from:
# https://github.com/leuyim/graphaxis/releases/latest
pip install graphaxis-0.3.0-cp310-abi3-*.whl "qdrant-client>=1.11" "fastapi>=0.115" "uvicorn>=0.30" "httpx>=0.27" "python-multipart>=0.0.9"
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
