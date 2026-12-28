# Security Policy

GraphAxis is designed as a **100% declarative, sandboxed graphics engine** following OWASP Top 10 principles.

## Built-In Security Controls

1. **Declarative-Only IR (No Code Execution):**
   - Zero `eval()`, `exec()`, shell invocations, or external URL/network fetching inside the IR parser, renderer, macro expander, or SVG exporter.
   - Macro expansion performs strict `{{key}}` string substitution only.
2. **Strict Resource Bounds:**
   - Canvas dimensions clamped to `[16, 4096]`.
   - `max_nodes = 4096`, `max_palette = 256`, `max_materials = 64`, `max_lights = 16`, `max_polygon_verts = 32`.
   - All floating-point coordinates validated finite (`NaN` / `±Inf` rejected).
   - DAG cycle detection enforced on `parent` and `layout.target`.
   - Upload size capped at `20 MiB` on FastAPI image endpoints.
3. **Web Studio Hardening:**
   - Zero external CDNs and zero Node.js build pipeline.
   - Strict `Content-Security-Policy` (`default-src 'self'; script-src 'self'; frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, and `Referrer-Policy: no-referrer`.
   - Safe DOM updates only (zero `innerHTML`, zero inline scripts).
4. **API Authentication:**
   - Optional Bearer token auth on `/v1/*` via `GRAPHAXIS_API_KEY` or `--api-key`, verified with constant-time `secrets.compare_digest`.
5. **Expert Pack Path Traversal Protection:**
   - Macro and exemplar file references are resolved and checked to remain strictly inside the pack root directory.
6. **Qdrant Anti-Poisoning Gate:**
   - Unverified graphs (`verified=False`) are rejected from vector memory; strict similarity thresholds prevent irrelevant retrieval.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories at `https://github.com/leuyim/graphaxis/security/advisories/new` instead of opening a public issue.
