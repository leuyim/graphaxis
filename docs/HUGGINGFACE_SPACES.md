# Deploying GraphAxis Web Studio on Hugging Face Spaces

GraphAxis runs smoothly on the **free CPU tier** of Hugging Face Spaces (~19 ms per 512×512 render with `rust-cpu` Rayon SIMD, zero GPU/VRAM required).

## One-Minute Setup

1. Create a new Space at [huggingface.co/new-space](https://huggingface.co/new-space) with:
   - **SDK:** `Docker` (blank template)
   - **Hardware:** `CPU basic (free)`
2. Copy the repo (or sync `https://github.com/leuyim/graphaxis`) into your Space repo.
3. Add this YAML frontmatter at the top of the Space's `README.md`:

```yaml
---
title: GraphAxis Studio
emoji: 📐
colorFrom: blue
colorTo: pink
sdk: docker
app_port: 7860
pinned: true
license: mit
short_description: Zero-diffusion Cartesian graphics engine for LLMs by Dim Works
---
```

4. Push to your Space — Hugging Face automatically builds the multi-stage `Dockerfile` and exposes the live Web Studio + OpenAI-compatible API (`/v1/images/generations`, `/v1/images/edits`, `/v1/graph/stream`) on port `7860`.

## Security Tip for Public Spaces
Set the Space secret `GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS=1` and `GRAPHAXIS_BLOCK_PRIVATE_URLS=1` if you allow users to supply custom external LLM/Qdrant URLs, and optionally set `GRAPHAXIS_API_KEY` to protect `/v1/*`, `/docs`, and `/openapi.json`.

Developed by [Dim Works](https://www.dimworks.org).
