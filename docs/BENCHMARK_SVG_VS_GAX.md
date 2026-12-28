# Benchmark: Raw SVG vs GraphAxis `.gax` IR

*Reproducible benchmark by [Dim Works](https://www.dimworks.org) — run locally with `graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md`.*

**Hardware:** `rust-wgpu (Vulkan: AMD Radeon 890M Graphics (RADV GFX1150))`

## 1. Token & Payload Economy (All 5 Canonical Scenes)

| Scene | Nodes | `.gax` Tokens | SVG Tokens | Token Savings | GPU ms | CPU ms | Channels |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `01_cyber_sunset` | 12 | **580** (1717 B) | 654 (1540 B) | **+11.3%** | 8.95 | 74.13 | RGB+D+N+M |
| `02_marketing_poster` | 10 | **505** (1546 B) | 813 (2067 B) | **+37.9%** | 4.67 | 26.85 | RGB+D+N+M |
| `03_tech_diagram` | 13 | **562** (1713 B) | 1229 (3015 B) | **+54.3%** | 3.55 | 27.18 | RGB+D+N+M |
| `04_pixel_sprite` | 8 | **367** (1141 B) | 530 (1233 B) | **+30.8%** | 1.31 | 5.57 | RGB+D+N+M |
| `05_sdf_sculpture` | 7 | **430** (1232 B) | 607 (1477 B) | **+29.2%** | 5.73 | 31.14 | RGB+D+N+M |

**Average token savings vs equivalent SVG:** **+32.7%** — while also emitting **Depth, Normals, and Masks** in the same pass.

## 2. Surgical Edit Cost (`PATCH` vs Full SVG Regeneration)

| Operation | Tokens Emitted | Savings | Re-Render Time |
| :--- | :---: | :---: | :---: |
| 3-line GraphAxis `PATCH` (`SET` + `MOVE` + `ROTATE`) | **26** | **95.7% fewer tokens** | **17.85 ms** |
| Regenerate full standalone `<svg>` | 607 | baseline | full re-emit |

## 3. LLM Fault-Tolerance Recovery (10 Adversarial Defect Cases)

| Defect Case | Strict XML/SVG Parser | GraphAxis Auto-Healer | Warnings Logged |
| :--- | :---: | :---: | :---: |
| `markdown_fences_prose` | ❌ | ✅ | 1 |
| `shorthand_hex_no_quotes` | ❌ | ✅ | 0 |
| `primitive_alias_circle` | ❌ | ✅ | 2 |
| `primitive_alias_card` | ❌ | ✅ | 1 |
| `pixel_coords_auto_rescale` | ❌ | ✅ | 1 |
| `negative_radius_clamped` | ❌ | ✅ | 1 |
| `json_prose_wrapper` | ❌ | ❌ | 0 |
| `bare_directives_in_prose` | ❌ | ✅ | 2 |
| `unclosed_tag_vs_clean_gax` | ❌ | ✅ | 0 |
| `trailing_text_after_svg` | ❌ | ✅ | 0 |

**Overall recovery rate:** Strict XML/SVG **0%** vs GraphAxis Auto-Healer **90%**.

## Reproduce With Your Own Local LLM (Ollama / `llama.cpp` / vLLM)
```bash
# Deterministic suite (no LLM needed)
graphaxis bench-ir --out docs/BENCHMARK_SVG_VS_GAX.md

# Live head-to-head with local Ollama model
graphaxis bench-ir --provider ollama --model qwen2.5:14b --out docs/BENCHMARK_SVG_VS_GAX.md
```
