# GEMINI.md — ApexAstro-RS Architectural & Coding Blueprint

> **Repository:** `ApexAstro-RS` (Sibling crate/app to `buckster123/ApexOS-RS`)  
> **Primary Mandate:** Build a pure-Rust, 100% Agent-First (AUX) astronomical & scientific anomaly discovery engine that runs both as an optional module inside `ApexOS-RS` (`install.sh --with-astro`) and as a standalone MCP/CLI binary for any AI harness.

---

## 1. Core Architectural Invariants

1. **Dual-Mode Deployment (Zero Hard Coupling):**
   - **Standalone Mode:** Must compile and run completely independently of `ApexOS-RS` via `astro-cli` and `astro-mcp` (stdio or local HTTP/SSE), usable by Gemini CLI, Claude Code, or any MCP-compatible orchestrator.
   - **ApexOS-RS Sibling Mode:** Integrates cleanly when `ApexOS-RS` is present on the host—registering `astro-mcp` in `plugins.toml`, emitting discoveries to `cerebro-mcp` via stdio/MCP, and respecting `ApexOS-RS` hardware tier environment variables (`APEX_TIER=nano|micro|standard|pro|titan`).
2. **Two-Layer "1 + 2" Discovery Pipeline:**
   - **Layer 1 — Continuous Rust Triage (`astro-triage`):** Never send raw telescope telemetry to an LLM. Use pure Rust + `ort` (ONNX Runtime), wavelet transforms, and statistical anomaly scoring to filter high-volume streams down to high-surprise candidates.
   - **Layer 2 — Agentic Analyst (`astro-mcp`):** Expose high-level, deterministic MCP tools so the LLM acts as a junior astronomer—querying catalogs (`SIMBAD`, `VizieR`, `Gaia`, `MPC`), inspecting rendered `[Science | Reference | Difference]` PNG triplets, and dispatching targeted Python analysis scripts.
3. **Pure-Rust Core + Confined Python Escape Hatch:**
   - All daemons, stream ingesters, FITS/VOTable parsers, ONNX runners, MCP servers, and CLI tools **must be written in Rust** (no Node.js, no Electron, no browser runtime).
   - Python (`astropy`, `lightkurve`, `astroquery`) is permitted **only** inside `astro-sandbox` as an ephemeral, resource-capped subprocess with strict wall-clock timeouts and read-only data mounts.
4. **Domain-Agnostic Core Traits:**
   - Design `astro-core` around generic multidimensional `ObservationTensor` and `TimeSeriesSignal` traits rather than hardcoding astronomy-only structs—so future modules (radio/SDR, satellite telemetry, terrestrial sensor grids) plug into the exact same triage and MCP pipeline.

---

## 2. Agent-First UX (AUX) Contract

Every tool in `astro-mcp` and every `--json` output in `astro-cli` must obey these rules:

- **Strict Token Budgets:** Never return raw FITS pixel arrays, uncompressed light-curve CSVs, or multi-megabyte catalog dumps in tool responses. Return statistical summaries, local artifact paths (PNG triplets, Parquet/FITS slices), and candidate IDs.
- **Deterministic Schemas & Affordances:** Every tool response must include a structured status envelope, key metrics, and an explicit `next_actions` array suggesting valid follow-up MCP tool calls and arguments.
- **Honest Diagnostics (Model Welfare Alignment):** Upstream failures (e.g., `MAST` rate-limiting, `Fink` broker downtime, missing `astro-sandbox` Python venv) must surface the exact root cause and retry hints—never generic `"timed out"` or `"internal error"` strings.

---

## 3. Target Workspace Layout

Before scaffolding `Cargo.toml`, inspect the sibling `../ApexOS-RS` directory (if present on disk) to match workspace dependency versions (`tokio`, `serde`, `tracing`, `rmcp`/MCP protocol crates, `ort`).

```text
ApexAstro-RS/
├── crates/
│   ├── astro-core/      # Generic tensor/time-series traits, FITS/VOTable I/O, AUX envelopes
│   ├── astro-ingest/    # Async connectors: Rubin/Fink alerts, MAST/TESS, DESI/Hubble cutouts, MPC
│   ├── astro-triage/    # Layer 1: Rust + ONNX Runtime (ort), wavelets, anomaly scoring
│   ├── astro-sandbox/   # Confined Python subprocess runner (astropy / lightkurve / astroquery)
│   ├── astro-mcp/       # Layer 2: MCP server (stdio + HTTP) exposing AUX tools
│   └── astro-cli/       # Standalone CLI + daemon mode + JSON output
├── models/              # Lightweight ONNX weights / autoencoders (fetched on install, not in git)
├── deploy/              # systemd units (non-root, ProtectSystem=strict) + ApexOS-RS plugin snippet
├── docs/
│   ├── ApexAstro-RS-Architecture.pdf
│   └── HANDOVER-A2A.md
├── install.sh           # Supports standalone install and `--apexos-dir` / `--with-astro` hook
└── GEMINI.md
```

---

## 4. Hardware Tier & Security Rules

- **Tier Awareness (`APEX_TIER`):**
  - `nano` / `micro` (Pi Zero 2W / Pi 4 1–2 GB): Disable heavy local ONNX models; run lightweight statistical/wavelet triage and offload vision/LLM inference to a mesh GPU node or API.
  - `standard` (Pi 5 / x86 mini-PC): Run quantized ONNX triage models (`bge-small` / lightweight CNNs) + local SQLite/Parquet candidate store.
  - `pro` / `titan` (GPU workstation / DGX): Enable full local VLM triplet captioning and batch archive mining.
- **Systemd Hardening:** Follow `ApexOS-RS` security posture—run daemons as non-root with `ProtectSystem=strict`, SSRF-guarded outbound HTTP clients (allowlisted astronomical archive domains), and confined workspace paths.
- **Verification Gate:** Every PR or self-evolution commit must pass `cargo fmt --check`, `cargo clippy --workspace -- -D warnings`, and `cargo test --workspace` with offline mock fixtures (no live internet required for unit tests).
