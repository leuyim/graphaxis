# Submitting GraphAxis to MCP & AI Tool Directories

Ready-to-paste snippets for registering **GraphAxis** (developed by [Dim Works](https://www.dimworks.org)) in public MCP registries and awesome lists.

## 1. Fermion Collider + Neutrino-2 (`examples/collider/mcp_graphaxis.json`)
See full verified E2E guide in [docs/FERMION_COLLIDER.md](FERMION_COLLIDER.md):
```bash
collider --mcp-config examples/collider/mcp_graphaxis.json
```

## 2. Smithery (`smithery.yaml` already included)
- Connect repository: `https://github.com/leuyim/graphaxis`
- Smithery automatically detects `smithery.yaml` (`graphaxis mcp --device auto --memory-path .memory`).

## 3. `punkpeye/awesome-mcp-servers`
Add under **Design / Graphics / Multimedia**:
```markdown
- [leuyim/graphaxis](https://github.com/leuyim/graphaxis) ![Python](https://img.shields.io/badge/python-3.10+-blue.svg) ![Rust](https://img.shields.io/badge/rust-wgpu-orange.svg) - Zero-diffusion Cartesian graphics engine for LLMs (~2–6 ms Vulkan GPU) with multi-channel outputs (RGB, Depth, Normals, Masks, SVG), non-destructive OKLCH editing, Expert Packs, and Qdrant Graph-RAG. Built by [Dim Works](https://www.dimworks.org).
```

## 4. `modelcontextprotocol/servers` (Community Servers)
```markdown
- **[GraphAxis](https://github.com/leuyim/graphaxis)** by [Dim Works](https://www.dimworks.org) - Deterministic Cartesian scene-graph renderer (`render_graph`, `patch_graph`, `understand_image`, `img2graph`, `svg_to_gax`, `edit_image`, `list_and_stack_experts`) powered by Rust + wgpu Vulkan / Rayon CPU.
```

## 5. MCP Tools Exposed
| Tool | Description |
| :--- | :--- |
| `render_graph` | Render compact `.gax` Cartesian scene graph to PNG + optional SVG & audit |
| `patch_graph` | Apply surgical differential `PATCH` commands by node ID in `<7 ms` |
| `understand_image` | Deterministic spatial topology, bboxes, symmetry & WCAG contrast audit |
| `img2graph` | Decompose raster image into editable `.gax` with `SSIM/PSNR/Delta-E` |
| `edit_image` | Non-destructive OKLCH recolor, bokeh, harmonic inpaint, warp & overlays |
| `list_and_stack_experts` | List or stack training-free `.gpack` Expert Packs with Qdrant RAG |
| `svg_to_gax` | Import external SVG icons/vectors into compact `.gax` IR (XXE-safe) |
