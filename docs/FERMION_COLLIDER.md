# Fermion Collider + Neutrino-2 + GraphAxis MCP (`0 MB VRAM`)

Pair **[Fermion Collider](https://github.com/fermionresearch/collider)** (Apache-2.0 local agent harness for **Neutrino-2**) with **GraphAxis `v1.7.0`** over stdio MCP to give local edge models deterministic 2D/3D PBR rendering and Zero-SAM/GroundingDINO non-destructive photo editing with **0 MB extra VRAM**.

## Why They Fit Together
- **Neutrino-2** packs frontier reasoning into ~4.8 GB so it fits comfortably on laptops and 6–8 GB GPUs.
- Loading FLUX or SAM/GroundingDINO alongside it requires swapping out the LLM or hitting OOM (~16 GB+ VRAM).
- **GraphAxis MCP (`graphaxis mcp`)** runs purely on CPU SIMD or Vulkan (`~50 MB RAM`, **0 MB VRAM** diffusion overhead), exposes **13 stdio JSON-RPC 2.0 tools**, and returns compact `[image: image/png, ~N bytes]` summaries in Collider without blowing up the KV context window.

## 2-Step Quickstart

```bash
# 1. Install GraphAxis from a prebuilt wheel (no Rust toolchain required)
#    https://github.com/leuyim/graphaxis/releases/latest
pip install graphaxis-1.7.0-*.whl

# 2. Launch Fermion Collider attached to GraphAxis MCP
collider --mcp-config examples/collider/mcp_graphaxis.json
```

`examples/collider/mcp_graphaxis.json`:
```json
{
  "mcpServers": {
    "graphaxis": {
      "command": "graphaxis",
      "args": ["mcp"]
    }
  }
}
```

## Verified End-to-End Test (`MCPServerBridge` → `graphaxis mcp`)

Tested directly against `fermionresearch/collider` (`collider_cli.mcp.MCPServerBridge` + `collider_cli.tools.ToolRegistry`) with `graphaxis==1.7.0`:

| Step / MCP Tool | Engine Time | Total RPC Time | Result |
| :--- | :---: | :---: | :--- |
| `initialize` + `tools/list` | — | `600.9 ms` | **13/13** tools registered (`graphaxis__*`) |
| `render_graph` (`gi_color_bleed_3d.gax`, 512×512) | `114.0 ms` | `219.4 ms` | `rust-raymarch3d`, `5/5` visible, `0` occluded, WCAG `7.88`, `score=1.0`, `warnings=[]` |
| `understand_image` (768×768 photo) | `245.4 ms` | `455.8 ms` | `12` regions, `1` foreground object, exact `bbox_px`, `ellipse`, `llm_scene_brief` |
| `edit_image` (7-pentagon black → red, 768×768) | `415.5 ms` | `860.8 ms` | `untouched_preserved_ratio=1.0`, `warnings=[]`, `[image: image/png, ~1014583 bytes]` |
| Shutdown (`bridge.close()`) | — | Clean | Child process stopped (`running=False`) |

## 13 MCP Tools Exposed to Collider
`render_graph`, `patch_graph`, `understand_image`, `img2graph`, `edit_image`, `list_and_stack_experts`, `svg_to_gax`, `fit_2dgs`, `search_visual_atoms`, `refine_scene`, `render_mesh3d`, `compose_2dgs`, `render_reality_module`.

## Visual Showcase
- Non-destructive 768×768 edit (0 MB VRAM): [`docs/assets/edit_soccer_before_after.png`](assets/edit_soccer_before_after.png)
- Pure-Rust 3D PBR SDF soccer ball (`451.9 ms`, 0 MB VRAM): [`docs/assets/studio_3d_soccer.png`](assets/studio_3d_soccer.png)
- Deterministic construction timelapse: [`docs/assets/timelapse.gif`](assets/timelapse.gif)
