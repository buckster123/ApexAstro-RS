<div align="center">

<img src="assets/banner.jpg" alt="ApexAstro-RS" width="100%">

# ApexAstro-RS

### An Agent-First, Pure-Rust Astronomical & Scientific Anomaly Discovery Engine

*Turn spare local hardware — or any AI coding harness — into an autonomous junior astronomer.*  
*Pure Rust core · Confined Python sidecar · Native to [ApexOS-RS](https://github.com/buckster123/ApexOS-RS) & standalone via MCP/CLI.*

[![status](https://img.shields.io/badge/status-v0.1_·_phases_1--4_complete-22c55e?style=for-the-badge)]()
[![rust](https://img.shields.io/badge/Core-Pure_Rust-orange?style=for-the-badge&logo=rust)](https://www.rust-lang.org/)
[![mcp](https://img.shields.io/badge/MCP-Antigravity_·_Claude_·_ApexOS-38bdf8?style=for-the-badge)](#wire-into-any-ai-harness-mcp)
[![tiers](https://img.shields.io/badge/Hardware-Pi_Zero_to_DGX-8b5cf6?style=for-the-badge)](#hardware-tiers)
[![license](https://img.shields.io/badge/license-Apache--2.0-0891b2?style=for-the-badge)](LICENSE)

</div>

> [!NOTE]
> **Citizen science shouldn't just be passive screensavers.** Major sky surveys throw away oceans of weird, non-standard signals every night — single-transit exoplanet dips in NASA's **TESS** mission, uncatalogued cutouts in **DESI / Hubble**, and millions of nightly **Vera C. Rubin Observatory (LSST)** transient alerts routed through open community brokers like **Fink**. **ApexAstro-RS** pairs a continuous pure-Rust statistical/ML triage engine with an Agent-First MCP surface so LLM & VLM agents can inspect visual triplets, cross-match catalogs, rule out artifacts, and escalate only genuinely unexplained cosmic anomalies.

---

## 🌌 First Light — Real Live Supernova Rendered by `astro-core` (Pure Rust)

<div align="center">
  <img src="assets/live-ztf26acibmps-triplet.png" alt="Live ZTF26acibmps Supernova Triplet: Science | Reference | Difference" width="720">
  <br>
  <sub><b>Real live Palomar ZTF supernova candidate <code>ZTF26acibmps</code> (Dec 2026) rendered by <code>apex-astro inspect-fink --object ZTF26acibmps</code></b> — <code>63×63</code> Science, Template &amp; Difference frames pulled from Fink, arcsinh-stretched in pure Rust, triaged at <code>peak_snr=24.78</code>, <code>sharpness=1.60</code> (<code>cosmic_ray=false</code>), and SIMBAD-matched as <code>HostGalaxyCandidate</code> <code>2.43"</code> off galaxy <code>SDSS J080300.27+252851.9</code>. Zero Python, zero C libraries.</sub>
</div>

---

## 🧠 How the "1 + 2" Architecture Works

Never dump raw megabyte FITS arrays or noisy telemetry straight into an LLM context window. **ApexAstro-RS** separates continuous math from agentic reasoning:

```mermaid
flowchart LR
    feeds["🛰️ Public Telemetry & Archives<br/>Rubin/Fink · TESS/MAST · DESI · SIMBAD · Gaia · MPC"]
    l1["⚡ Layer 1: Continuous Rust Triage<br/>FITS I/O · Haar Wavelets · Single-Transit · Cosmic-Ray Filter · (ONNX)"]
    queue[("🗄️ Local SQLite Queue<br/>+ VLM PNG Triplets")]
    l2["🔭 Layer 2: Agent-First MCP & CLI<br/>astro-mcp (stdio) · apex-astro (--json)"]
    sandbox["🧪 Confined Python Escape Hatch<br/>ephemeral astropy / lightkurve / astroquery"]
    hosts["🤖 Any AI Harness or Colony<br/>Antigravity · Claude Code · ApexOS-RS · Cerebro"]

    feeds --> l1
    l1 --> queue
    queue --> l2
    l2 <--> sandbox
    l2 <--> hosts

    style l1 fill:#0b1020,stroke:#38bdf8,color:#e5e7eb
    style l2 fill:#0b1020,stroke:#8b5cf6,color:#e5e7eb
```

### Design Invariants
- **Agent-First UX (AUX):** Every MCP tool and `--json` CLI command returns a strict token-budgeted envelope (`status`, `summary`, `data`, `diagnostics`, `next_actions`) with actionable follow-up affordances — never raw pixel dumps or cryptic errors.
- **Honest Diagnostics:** Upstream failures (HTTP 429 rate limits, TAP downtime, SSRF blocks, missing Python venv) surface the exact upstream host, HTTP status, retry window, and fallback hint.
- **Pure-Rust Core + Confined Python Escape Hatch:** All ingestion, FITS parsing, triplet rendering, triage scoring, SQLite storage, MCP serving, and CLI execution live in 100% Rust. Python (`astropy`, `lightkurve`, `astroquery`) runs *only* inside `astro-sandbox` as a scrubbed, wall-clock-timed ephemeral subprocess.
- **Dual-Mode Citizenship:** Works completely standalone (`~/.apex-astro/`) with any MCP host, or integrates natively as a sibling module inside [ApexOS-RS](https://github.com/buckster123/ApexOS-RS) (`deploy/plugins.astro.toml`, Cerebro episodic memory, and tier-aware colony offloading).
- **Domain-Agnostic Primitives:** Built around generic `ObservationTensor` and `TimeSeriesSignal` traits — ready to extend beyond optical astronomy into **NEO Surveyor / Roman**, **RTL-SDR radio astronomy waterfalls**, or terrestrial sensor grids.

---

## 📦 Workspace Crates

| Crate | Purpose |
| :--- | :--- |
| [`crates/astro-core`](crates/astro-core) | Domain-agnostic traits (`ObservationTensor`, `TimeSeriesSignal`, `Image2D`, `TimeSeries`), `SkyCoord` (exact Vincenty separation), `Epoch`, `APEX_TIER`, AUX envelopes, pure-Rust 2D FITS reader/encoder, VLM triplet PNG renderer, and SQLite WAL candidate store. |
| [`crates/astro-ingest`](crates/astro-ingest) | SSRF-guarded HTTPS allowlist client (`AstroHttpClient`), Rubin/Fink transient connector, DESI Legacy cutout fetcher, and parallel SIMBAD + VizieR Gaia DR3 TAP cone-search crossmatcher. |
| [`crates/astro-triage`](crates/astro-triage) | Layer 1 anomaly scorers (TESS single-transit dip + Haar wavelet energy, cutout PSF vs single-pixel cosmic-ray discriminator) driven by declarative TOML policies for self-evolution. |
| [`crates/astro-sandbox`](crates/astro-sandbox) | Confined ephemeral Python runner (`python3 -I`, scrubbed env, kill-on-drop timeout, output byte cap, and `probe_sandbox` health checks). |
| [`crates/astro-mcp`](crates/astro-mcp) | Pure-Rust MCP-over-stdio server (Antigravity `server/discover` fallback, `ping`, panic isolation) exposing the 6 core AUX tools. |
| [`crates/astro-cli`](crates/astro-cli) | `apex-astro` CLI binary (`status`, `mcp --stdio`, `triage-demo`, `poll`, `crossmatch`, `scan`) with `--json` AUX output. |

---

## 🚀 Quickstart

### Build & Verify (100% Offline Tests)
```bash
git clone https://github.com/buckster123/ApexAstro-RS.git
cd ApexAstro-RS

cargo test --workspace
cargo build --release --bin apex-astro
```

### Run the Offline End-to-End Triage Demo
Generates synthetic Science/Reference FITS frames + a TESS single-transit light curve, scores both through Layer 1 triage, persists ranked candidates to SQLite, and renders a VLM `[Science | Reference | Difference]` PNG triplet:

```bash
./target/release/apex-astro triage-demo
./target/release/apex-astro poll
./target/release/apex-astro status --json
```

### Live Public Queries (Fink / SIMBAD / MPC NEOCP / NASA MAST)
```bash
# Pull live ZTF/Rubin Early SN Ia candidates & render a real telescope triplet PNG
./target/release/apex-astro scan --source fink --fink-class "Early SN Ia candidate" --limit 5
./target/release/apex-astro inspect-fink --object ZTF26acibmps

# Parallel cone-search across SIMBAD (auto-failover CDS → Harvard CfA) & VizieR Gaia DR3
./target/release/apex-astro crossmatch --ra 120.75171 --dec 25.48065 --radius-arcsec 15

# Scan live Minor Planet Center unconfirmed NEOs + Taurid resonant swarm sentinel
./target/release/apex-astro scan --source mpc --limit 10

# Cone-search NASA MAST TESS Input Catalog (TIC)
./target/release/apex-astro tic --ra 330.79488 --dec 18.88432 --radius-arcsec 30

# Mine archival DESI Legacy cutouts (CAS/Gini/M20 morphology or --features onnx) + Morning Digest
./target/release/apex-astro mine-desi --size 96 --render-top 2
./target/release/apex-astro digest

# Self-evolving detector precision/recall benchmark + domain-agnostic RTL-SDR waterfall demo
./target/release/apex-astro bench
./target/release/apex-astro waterfall-demo
```

---

## 🔌 Wire into Any AI Harness (MCP)

`apex-astro mcp --stdio` (or the dedicated `astro-mcp` binary) exposes **11 deterministic AUX tools**:
`astro_poll_candidates` · `astro_crossmatch_all` · `astro_inspect_fink_object` · `astro_scan_mpc_neocp` · `astro_mine_cutouts` · `astro_morning_digest` · `astro_inspect_timeseries` · `astro_inspect_waterfall` · `astro_render_triplet` · `astro_run_sandbox_script` · `astro_register_detector`

#### Antigravity CLI (`~/.gemini/config/mcp_config.json`) or Claude Code
```json
{
  "mcpServers": {
    "apex-astro": {
      "command": "/path/to/ApexAstro-RS/target/release/apex-astro",
      "args": ["mcp", "--stdio"],
      "env": {
        "APEX_TIER": "standard"
      }
    }
  }
}
```

#### ApexOS-RS Colony Node (`plugins.toml`)
Drop [`deploy/plugins.astro.toml`](deploy/plugins.astro.toml) into your ApexOS-RS `plugins.toml` and pair it with the hardened [`deploy/apex-astro.service`](deploy/apex-astro.service) (`ProtectSystem=strict`, non-root).

---

## 🖥️ Hardware Tiers

Respects `ApexOS-RS`'s `APEX_TIER` environment variable:

| `APEX_TIER` | Target Hardware | Triage & Analysis Profile |
| :--- | :--- | :--- |
| `nano` / `micro` | Pi Zero 2W · Pi 4 (1–2 GB) | Pure-Rust statistical, single-transit, and Haar-wavelet triage; heavy ML/VLM offloaded to mesh or API. |
| `standard` *(default)* | Pi 5 · x86 mini-PC | Local SQLite/Parquet store + quantized ONNX triage models *(Phase 3)*. |
| `pro` / `titan` | GPU Workstation · DGX | Full local VLM triplet inspection + batch archive mining. |

---

## 📚 Documentation

- **[`docs/ApexAstro-RS-Architecture.pdf`](docs/ApexAstro-RS-Architecture.pdf)** — Full 5-page architecture blueprint & 4-phase roadmap
- **[`docs/AUX-CONTRACT.md`](docs/AUX-CONTRACT.md)** — Agent-First UX contract, MCP tool catalog, and honest diagnostic schemas
- **[`docs/ROADMAP.md`](docs/ROADMAP.md)** — Build-in-public milestones & hunter module status
- **[`docs/GEMINI.md`](docs/GEMINI.md)** — Engineering invariants, crate layout, and verification gates
- **[`docs/HANDOVER-A2A.md`](docs/HANDOVER-A2A.md)** — Origin provenance & agent-to-agent design nuances

---

## 📄 License

Licensed under the [Apache License, Version 2.0](LICENSE).
