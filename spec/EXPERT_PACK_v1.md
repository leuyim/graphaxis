# GraphAxis Expert Pack Specification (`EXPERT_PACK_v1`)

An **Expert Pack** (`.gpack` directory or archive) is a lightweight (<500 KB), training-free domain specialization ("LoRA without training") that injects composition rules, mathematical macros, Style DNA, verification thresholds, and canonical few-shot graph exemplars at runtime.

## Directory Layout

```text
my_expert/
├── expert.yaml          # Manifest, directives, Style DNA, audit thresholds
├── macros/              # Reusable parametric sub-graph templates (.gax / .json)
└── exemplars/           # Verified canonical scenes indexed into Qdrant
```

## `expert.yaml` Schema

```yaml
id: marketing_ui
version: "1.0.0"
name: "Marketing & UI Designer"
description: "High-contrast social posters, glassmorphic cards, and clean CTA layouts."
license: MIT
style_dna:
  preset: swiss_vector
  palette_hints: ["#0f172a", "#38bdf8", "#f8fafc", "#f59e0b"]
  ambient: 0.28
  grain: 0.015
  vignette: 0.15
  bloom: 0.25
directives:
  - "Maintain clear visual hierarchy using relative layout constraints."
  - "Ensure all text overlays pass WCAG AA contrast (>= 4.5)."
verification:
  min_contrast_ratio: 4.5
  min_entropy: 0.8
  max_occluded_ratio: 0.25
macros:
  - name: glass_card
    file: macros/glass_card.gax
exemplars:
  - id: promo_vertical
    file: exemplars/promo_vertical.gax
    tags: ["marketing", "vertical", "poster"]
```

## Stacking

Multiple packs can be combined with weights `[0.0, 2.0]`, e.g.:
`["cinematic_lighting:0.8", "marketing_ui:1.0"]`.
Style DNA parameters blend by normalized weight; directives concatenate in descending weight order; verification thresholds take the strictest active bound.
