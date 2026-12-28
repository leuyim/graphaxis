# Security Policy

GraphAxis is designed as a **100% declarative, sandboxed graphics engine** following OWASP Top 10 principles.

## Built-In Security Controls

1. **Declarative-Only IR (No Code Execution / Injection Defense):**
   - Zero `eval()`, `exec()`, `pickle`, `yaml.load()`, shell invocations, or external URL/network fetching inside the IR parser, renderer, macro expander, or SVG exporter.
   - Macro expansion performs strict `{{key}}` string substitution and blocks `\n`, `\r`, and `\x00` directive injection.
   - SVG export strips illegal XML 1.0 control characters, escapes all entities/attributes, and sanitizes gradient IDs.
2. **Strict Resource Bounds & DoS Protection:**
   - Canvas dimensions clamped to `[16, 4096]`.
   - `max_nodes = 4096`, `max_palette = 256`, `max_materials = 64`, `max_lights = 16`, `max_polygon_verts = 32`.
   - All floating-point coordinates validated finite (`NaN` / `±Inf` rejected).
   - DAG cycle detection enforced on `parent` and `layout.target`.
   - Bounded HTTP request body caps (`2 MiB` JSON, `28 MiB` base64/upload), chunked upload reads capped at `20 MiB`, pre-decode base64 checks, max `32` `EditOp`s per request, max `1 MiB` `.gax` input, max `128` nodes / `2048px` on SSE streaming, and max `120` frames in timelapse GIF export.
   - MCP stdio reader enforces a `32 MiB` line limit; stateless vector store is capped at `10,000` points (FIFO eviction).
   - `load_scene()` restricts string file loading strictly to `.gax`/`.json` regular files `<= 2 MiB`; `load_expert_dir()` enforces manifest/pack size caps.
3. **SSRF & Outbound HTTP Defense:**
   - External LLM and Qdrant URLs enforce `http://`/`https://` only, forbid embedded credentials, block cloud-metadata hosts/IPs (including IPv4-mapped IPv6, decimal, hex, dotted-octal, and shorthand IPv4 notations), perform DNS resolution checks, disable HTTP redirects (`follow_redirects=False`), and optionally block all private/loopback targets via `GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS=1` / `GRAPHAXIS_BLOCK_PRIVATE_URLS=1`.
4. **Web Studio & Error-Handling Hardening:**
   - Zero external CDNs and zero Node.js build pipeline.
   - Strict `Content-Security-Policy` (`default-src 'self'; script-src 'self'; object-src 'none'; form-action 'self'; frame-ancestors 'none'`), `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, `COOP`/`CORP`, and `Cache-Control: no-store` on `/v1/*`.
   - Safe DOM updates only (zero `innerHTML`, zero inline scripts).
   - Error sanitizer redacts Bearer tokens, URL credentials, secret parameters, and local filesystem paths.
5. **API Authentication:**
   - Optional Bearer token auth on `/v1/*`, `/docs`, `/openapi.json`, and `/redoc` via `GRAPHAXIS_API_KEY` or `--api-key`, verified with constant-time `secrets.compare_digest`.
6. **Expert Pack Path Traversal Protection:**
   - `expert_id` is validated strictly (`^[a-zA-Z0-9][a-zA-Z0-9_-]{0,63}$`), generated exemplar IDs are sanitized, and all macro/exemplar paths are resolved inside the pack root directory.
7. **Qdrant Anti-Poisoning Gate:**
   - Unverified graphs (`verified=False`) are rejected from vector memory; strict similarity thresholds prevent irrelevant retrieval.

## Reporting a Vulnerability

Please report security issues privately through GitHub Security Advisories at `https://github.com/leuyim/graphaxis/security/advisories/new` instead of opening a public issue.
