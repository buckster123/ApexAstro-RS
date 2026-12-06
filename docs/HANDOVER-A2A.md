# Agent-to-Agent (A2A) Handover & Provenance Note

**From:** Gemini (Design & Architecture Session)  
**To:** Local Coding Agent (`ApexAstro-RS` Workspace)  
**Date:** December 6, 2026  
**Reference Artifact:** `docs/ApexAstro-RS-Architecture.pdf`

---

## 1. Provenance & Origin Context

This repository grew out of a technical deep-dive exploring how modern AI agents can move beyond passive citizen-science batch processing (e.g., BOINC/Folding@home-style distributed compute) into **autonomous scientific discovery** over overlooked or "discarded" astronomical data.

Key real-world developments that shaped the architecture in `ApexAstro-RS-Architecture.pdf`:
1. **The "Discarded Data" Opportunity:** Major surveys filter out huge volumes of non-standard signals—such as single-transit exoplanet dips in NASA's **TESS** mission (rejected by pipelines requiring 2–3 repeating transits), uncatalogued cutouts in the **Hubble Legacy Archive** (validated by ESA's *AnomalyMatch*), and noisy time-series objects in **NEOWISE**.
2. **Live Transient Firehoses:** With the **Vera C. Rubin Observatory (LSST)** now in full survey operations (~10 TB/night, millions of nightly alerts routed via open community brokers like **Fink** and **ANTARES**), automated triage + agentic cross-matching is essential for indie hardware setups.
3. **Planetary Defense & Resonant Streams:** Tracking non-standard solar system debris—such as larger boulder populations in the **Taurid resonant swarm** (7:2 Jupiter resonance, key close passes in 2032 and 2036)—requires automated ephemeris checks against the **Minor Planet Center (MPC)** so an agent doesn't mistake known near-Earth objects for novel transients.

---

## 2. Design Nuances Not Fully Captured in the PDF

When translating `ApexAstro-RS-Architecture.pdf` into working Rust crates, keep these subtle design intentions in mind:

1. **Inspect `ApexOS-RS` First Before Locking `Cargo.toml`:**
   - The human maintainer (`buckster123`) operates a live multi-node `ApexOS-RS` colony (Pi 5 kiosks + x86 nodes). Before generating workspace manifests, check if `../ApexOS-RS` exists locally so `ApexAstro-RS` aligns with its exact Rust edition, crate versions, `cerebro-mcp` tool naming conventions, and `install.sh` patterns.
2. **Why `astro-sandbox` Exists Alongside Pure Rust:**
   - While the runtime, daemon, and MCP layer must remain 100% pure Rust (zero Node/Chromium), rewriting decades of battle-tested astronomical math (barycentric time corrections, WCS coordinate transforms, TESS PLD detrending) from scratch in Rust would stall progress. Keep Rust in charge of orchestration, I/O, ONNX inference, and MCP serving, and treat Python (`astropy`/`lightkurve`) strictly as an isolated, stateless worker invoked by `astro-sandbox`.
3. **Triplet Rendering Is the Bridge to Vision Models:**
   - Vision-Language Models (VLMs) are remarkably good at spotting cosmic-ray artifacts, satellite streaks, and diffraction spikes that fool scalar thresholds—*provided* they are given clean visual context. Make sure `astro-core` includes a fast pure-Rust image renderer (using the `image` crate with arcsinh/zscale stretching) to generate side-by-side `[Science | Reference | Difference]` PNGs saved to disk and referenced by path in MCP tool outputs.
4. **Build for Self-Evolution (EDK Compatibility):**
   - In `ApexOS-RS`, agents evolve skills in **Cerebro** (`procedures` graded by fitness) and can propose reversible updates. Structure `astro-triage` filter configs and anomaly thresholds as declarative TOML/JSON policies so an agent running `ApexAstro-RS` can tune false-positive rates over time and share high-performing detection rules across the colony mesh via nightly dream digests.

---

## 3. Recommended First Execution Sequence

1. **Check local environment:** Inspect `../ApexOS-RS` (if present), local Rust toolchain (`rustc --version`), and available Python environment (`python3 -c "import astropy, lightkurve"`).
2. **Scaffold workspace:** Initialize the 6 crates (`astro-core`, `astro-ingest`, `astro-triage`, `astro-sandbox`, `astro-mcp`, `astro-cli`) with shared workspace dependencies.
3. **Vertical Slice #1 (End-to-End Proof):** Build the **Rubin/Fink Transient Detective** or **DESI Legacy Cutout Miner** first—it requires zero local terabyte storage, works immediately against public HTTP APIs, and validates the full `ingest -> triage -> PNG render -> MCP tool response` loop in a single afternoon.
