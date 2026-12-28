# GraphAxis Reality Modules & Photo-Realism Cascade Specification (`v1.4.0`)

`RealityModule` makes GraphAxis extensible for **landmarks, products, architectural scenes, and human subjects** while keeping the core engine **100% deterministic, zero-diffusion, and `0 MB VRAM`**.

---

## Automatic Fallback Cascade (`D → C → B → A`)

```mermaid
flowchart LR
    Req["User Prompt / RealityModule"] --> D["Path D: Parametric3D (.glb/.obj BVH)<br/>+ Micro-Refiner (FLUX / SD-Turbo / LoRA)<br/>+ Crisp Text Re-Stamp"]
    D -->|"no refiner or error"| C["Path C: Qdrant VisualAtomStore<br/>Verified 2DGS Composition<br/>(0 VRAM)"]
    C -->|"no gs2d atoms"| B["Path B: GraphAxis .gax Director<br/>+ Micro-Refiner / LoRA<br/>+ Crisp Text Re-Stamp"]
    B -->|"no refiner or error"| A["Path A: Pure-Math Rust Render<br/>BVH PBR + SSS + Stone Detail or .gax<br/>(0 VRAM, Guaranteed Fallback)"]
```

- **Path D** gives maximum photorealism *and* exact geometry/pose/text control by feeding aligned **`RGB + Depth + Normals + Masks`** from a `.glb`/`.obj` mesh into any 1–4 step refiner (FLUX, SD-Turbo, Klein, ComfyUI, A1111, OpenAI-compatible, or custom callable) with optional **LoRA adapters**.
- **Path C** composes verified `gs2d` (2D Gaussian Splatting) assets directly from **Qdrant `VisualAtomStore`** at `0 VRAM` with drop shadows, OKLCH recolor, and lighting harmony.
- **Path B** runs `HybridDirectorPipeline` from a `.gax` scene into an optional refiner + LoRA, then re-stamps crisp typography.
- **Path A** is the **guaranteed `0 VRAM` fallback** using pure-Rust AABB BVH PBR (with SSS, world-space stone/grain micro-detail, and `golden_hour`/`blue_hour` skies) or `rust-raymarch3d` / `rust-cpu`. If Stage D already rendered the 3D guide channels and the external refiner failed, Stage A **reuses those buffers in `0 ms`**.

---

## Built-In Reference Modules

### 1. `arcos_queretaro` — Los Arcos de Querétaro (Mexico)
- Procedural glTF 2.0 `.glb` builder (`generate_arcos_queretaro_glb()`, `185.4 KiB`) with stepped plinths, beveled piers, pilasters, impost capitals, semicircular masonry arches, protruding voussoirs, cornice, and aqueduct water channel.
- Presets: `golden_hour`, `blue_hour`, `wide_aerial`.
- Pure-math CPU Path A latency (`800×520`): **`40.27 ms` (`ultra_fast`)**, **`55.08 ms` (`balanced`)**, **`75.10 ms` (`studio_max`)** — `0 MB VRAM`.
- Declarative LoRA slot (`arcos_queretaro_cantera_v1`) automatically injected if a FLUX/ComfyUI/A1111 refiner is attached.
- `.gax` fallback scene (`ARCOS_QUERETARO_GAX`).

### 2. `eiffel_tower` — Tour Eiffel (Paris, France)
- Procedural glTF 2.0 `.glb` builder (`generate_eiffel_tower_glb()`, `682.4 KiB`) with stepped stone foundation piers, 4 curved wrought-iron corner legs with diagonal X-bracing, 4 semicircular decorative arches, cantilevered 1st/2nd/3rd observation decks with parapet railings, tapered upper lattice spire, lantern cupola, and broadcast mast.
- Presets: `golden_hour`, `blue_hour`, `wide_aerial`.
- Pure-math CPU Path A latency (`640×800`): **`40.99 ms` (`ultra_fast`)**, **`54.04 ms` (`balanced`)**, **`77.07 ms` (`studio_max`)** — `0 MB VRAM`.
- Declarative LoRA slot (`eiffel_tower_paris_v1`) automatically injected if a FLUX/ComfyUI/A1111 refiner is attached.
- `.gax` fallback scene (`EIFFEL_TOWER_GAX`).

---

## Creating Custom Reality Modules (e.g., Eiffel Tower, Chichén Itzá, Products)

Drop a folder containing `module.yaml` (or `module.json`) and load it with `RealityModuleRegistry(extra_dirs=["./my_modules"])`:

```yaml
module_id: eiffel_tower
name: Tour Eiffel (Paris)
version: 1.0.0
category: landmark_architecture
description: Parametric 3D lattice monument with golden-hour and blue-hour presets.
tags: [paris, eiffel, tower, france, landmark]
verified: true
mesh_path: model.glb
mesh_format: glb
gax_path: fallback.gax
qdrant_atom_ids: []
loras: []
prompt_template: "DSLR architectural photograph of the Eiffel Tower in Paris at {preset}, crisp ironwork, 35mm lens"
```

### Security Rules (OWASP)
- `module_id` rejects `..`, `/`, `\`, CR, LF, and NUL.
- Manifests are capped at `512 KiB`, referenced `.glb`/`.obj` files at `16 MiB`, and all paths must stay strictly inside the module directory (no absolute paths or symlink escapes).
- YAML/JSON manifests can **never** inject Python callables (`mesh_builder` is stripped).
- `LoraAdapter.name` rejects `<`, `>`, `..`, `/`, `\`, CR, LF, and NUL; weights are bounded to `[-2.0, 2.0]`.
