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

## Phase 2 — Live Hunters & Ephemeris Crossmatching ✅ Core Shipped
- [x] **Host-Galaxy Verdict Nuance:** Distinguishes extragalactic `HostGalaxyCandidate` (`otype=G/AGN/...` within `15"`) from known stellar matches (proven live on `ZTF26acibmps` `2.43"` off `SDSS J080300.27+252851.9`).
- [x] **Minor Planet Center (MPC) NEOCP & Taurid Swarm Sentinel:** Live `neocp.txt` ingestion + automatic Taurid 7:2 Jupiter-resonant stream & radiant-corridor flagging (proven live flagging `Sar3033` at `8.3°` & `ZTF10IE` at `17.1°` from the Taurid radiant).
- [x] **Rubin / Fink Live Transient Detective:** End-to-end live `Science`/`Template`/`Difference` `63×63` cutout fetch (`api.ztf.fink-portal.org/api/v1/cutouts`) → Layer 1 PSF-vs-cosmic-ray triage → pure-Rust VLM triplet PNG rendering (`apex-astro inspect-fink`, `astro_inspect_fink_object`).
- [x] **NASA MAST / TESS Input Catalog & CSV Light-Curve Triage:** Live TIC cone search (`apex-astro tic`) + local CSV single-transit & Haar-wavelet scanner (`apex-astro inspect-lc`).
- [x] **Standalone `install.sh`:** Idempotent installer supporting standalone mode (`~/.local/bin`, `~/.apex-astro/`), optional `--with-python` sandbox venv, and `--apexos-dir` hook.
- [ ] **Follow-Up (Phase 2.5):** Full `lightkurve` PLD detrending worker script template, NED & Pan-STARRS cutouts, and automated morning discovery digest formatter.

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
