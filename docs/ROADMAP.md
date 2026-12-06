# ApexAstro-RS Build-in-Public Roadmap

Tracking our progress from initial scaffold to autonomous, self-evolving cosmic discovery.

---

## Phase 1 — Core Primitives, Triage & MCP Skeleton ✅ Complete
- [x] 6-crate pure-Rust Cargo workspace aligned with `ApexOS-RS` conventions
- [x] Domain-agnostic `ObservationTensor` / `TimeSeriesSignal` traits (`astro-core`)
- [x] `SkyCoord` (exact Vincenty separation), `Epoch` (MJD/JD/UTC), `APEX_TIER` gating
- [x] Pure-Rust 2D FITS reader & encoder (`BITPIX` 8/16/32/-32/-64, `BZERO`/`BSCALE`, `CRVAL1`/`CRVAL2`)
- [x] Pure-Rust VLM `[Science | Reference | Difference]` PNG triplet renderer (arcsinh stretch, reticles, N/E compass)
- [x] SQLite WAL candidate queue store
- [x] SSRF-guarded HTTPS archive client + Rubin/Fink connector + DESI Legacy cutout fetcher
- [x] Parallel SIMBAD TAP & VizieR Gaia DR3 TAP cone-search crossmatching with `NoveltyVerdict`
- [x] Layer 1 statistical & Haar wavelet scorers (TESS single-transit dips + PSF vs cosmic-ray discrimination) + declarative TOML policies
- [x] Confined ephemeral Python runner (`astro-sandbox`)
- [x] `astro-mcp` stdio server (Antigravity, Claude Code, and ApexOS-RS compatible) + `apex-astro` CLI
- [x] Hardened systemd unit & `ApexOS-RS` `plugins.toml` drop-in

---

## Phase 2 — Live Hunters & Ephemeris Crossmatching 🚧 Next
- [ ] **Minor Planet Center (MPC) & Taurid Swarm Sentinel:** Automated NEO/asteroid ephemeris cone checks so known solar system movers are cleanly separated from novel optical transients (preparing for 2032/2036 Taurid resonant swarm windows).
- [ ] **Rubin / Fink Live Transient Detective:** End-to-end cutout pull (Fink science/template stamps or DESI reference) → Layer 1 triage → rendered VLM triplet → morning discovery digest.
- [ ] **TESS Single-Transit Exoplanet Hunter:** MAST/TESS light-curve fetcher + `astro-sandbox` `lightkurve` PLD detrending & centroid-shift verification worker.
- [ ] **NED & Pan-STARRS Connectors:** Additional crossmatch catalogs and multi-epoch archival cutouts.
- [ ] **Standalone `install.sh`:** One-line installer supporting both standalone mode (`~/.apex-astro/`) and `ApexOS-RS` (`--apexos-dir` / `--with-astro`).

---

## Phase 3 — Layer 1 ONNX Triage Engine
- [ ] Optional `onnx` Cargo feature in `astro-triage` using `ort` (gated cleanly by `APEX_TIER=standard|pro|titan` so `nano`/`micro` Pis stay featherweight).
- [ ] Archival "Discarded Cutout" Miner: CLIP / DINOv2 / autoencoder embeddings over DESI & Hubble cutouts to surface gravitational lenses, mergers, and low-surface-brightness anomalies.
- [ ] Parquet export for local candidate light curves so `astro-sandbox` scripts operate zero-copy on disk.

---

## Phase 4 — ApexOS-RS Deep Integration & Beyond Optical Astronomy
- [ ] Native `CerebroCortex` episode & graded procedure persistence (nightly `dream_run` consolidation of false-positive rules across the colony mesh).
- [ ] Tier-aware colony offloading (Pi 5 kiosk polls alerts at ~40 MB RSS, dispatches ONNX/VLM/Python batches to GPU nodes).
- [ ] Self-evolving detector loop (agents tune declarative TOML policies and validate precision/recall against offline benchmark fixtures).
- [ ] Domain expansion via `ObservationTensor` / `Spectrogram`: **NEO Surveyor**, **Nancy Grace Roman**, **RTL-SDR radio astronomy / meteor-scatter waterfalls**, and terrestrial sensor feeds.
