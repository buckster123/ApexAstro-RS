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
- [x] **Follow-Up (Phase 2.5) ✅ Shipped:**
  - Fink PSF-matched `Difference` central-ROI triage (`score_difference_cutout`) + parallel `/api/v1/objects` RA/Dec/photometry metadata hydration
  - Parallel NASA/IPAC NED Extragalactic TAP crossmatching (with spectroscopic/photometric redshift `z`) alongside SIMBAD & Gaia DR3
  - STScI Pan-STARRS1 (`ps1images.stsci.edu`, `Dec >= -30°`) 3π-sky FITS cutout fetcher with automatic DESI DR10 out-of-footprint fallback (`survey=auto|desi|panstarrs`)
  - Parameterized `lightkurve` TESS PLD detrending + single-transit & centroid-shift BEB vetting sandbox template (`tess_pld_single_transit`, `apex-astro pld-template`)
  - Automated Morning Discovery Digest formatter (`astro_morning_digest`, `apex-astro digest`)

---

## Phase 3 — Layer 1 ONNX Triage Engine & Archival Cutout Miner ✅ Shipped
- [x] Optional `onnx` Cargo feature in `astro-triage` / `astro-mcp` / `astro-cli` using `ort = "=2.0.0-rc.10"` (`load-dynamic`), gated cleanly by `APEX_TIER=standard|pro|titan` so `nano`/`micro` Pis stay featherweight with zero C++ deps.
- [x] Pure-Rust 16-D astronomical morphology embedder (`MorphologyEmbedder`: Concentration, Asymmetry, Smoothness/Clumpiness, Lotz+2004 Gini, M20, Ellipticity, azimuthal Fourier `m=1`/`m=2` arc modes) + unsupervised `CutoutAnomalyMiner` (centroid + k-NN cosine distance).
- [x] Archival DESI Legacy Cutout Miner (`apex-astro mine-desi`, `astro_mine_cutouts`) with polite rate-limit pacing, single-cutout VLM PNG rendering (`render_cutout_png`), and SQLite persistence — proven live separating interacting merger `Arp 240 / NGC 5257` (`A=0.50`) from giant elliptical `M87` (`A=0.02`).
- [x] Morning Discovery Digest (`apex-astro digest`, `astro_morning_digest`) generating grouped Markdown briefings + zero-copy JSONL exports for `astro-sandbox`.

---

## Phase 4 — ApexOS-RS Integration, Self-Evolving Filters & Beyond Optical Astronomy ✅ Core Shipped
- [x] **Self-Evolving Detector Benchmark Gate (`astro-triage::benchmark`, `apex-astro bench`):** Deterministic 10-case precision/recall/F1 validation suite gating `astro_register_detector` so noisy or broken policies are rejected before promotion.
- [x] **Zero-Coupling Cerebro / Colony Handoffs (`astro-core::colony`):** Formats discoveries and validated TOML detector policies into exact `cerebro-mcp` `remember` / `store_procedure` payloads while keeping standalone mode zero-dependency.
- [x] **Domain-Agnostic `Spectrogram` & Radio/SDR Waterfall Scorer (`astro-triage::waterfall`, `astro_inspect_waterfall`, `apex-astro waterfall-demo`):** Proves `ObservationTensor` beyond optical astronomy with per-channel RFI carrier rejection, meteor-scatter/FRB burst detection, and plasma PNG waterfall rendering.
- [x] **Automated Nightly Operations (`deploy/` & `install.sh`):** Added hardened `deploy/apex-astro-digest.{service,timer}` and `--onnx` / `--with-python` / `--apexos-dir` flags in `install.sh`.
- [ ] **Next (Colony Field Dogfooding):** Wire `Callosum-RS` + live `ApexOS-RS` node dogfooding over the colony mesh so a resident ApexOS node drives `astro-mcp` autonomously and files real field reports.

---

## Phase 5 — Multi-Domain Heliosphere, Deep-Space & Terrestrial Expansion 🚧 In Progress
- [x] **Module C — Space Weather & Fennoscandian Magnetometer Nowcaster (`astro_space_weather`, `apex-astro space-weather`):** Live NOAA SWPC 1-min L1 solar wind (`rtsw_mag_1m.json`, `rtsw_wind_1m.json`), planetary Kp, and Nordic BGS INTERMAGNET ground magnetometers (`ABK`, `SOD`, `NUR`, `LER`) scoring southward IMF `Bz` and real-time local `|dB/dt|` substorm onsets with kiosk alert recommendations.
- [x] **Module D — NASA Deep Space Network (DSN Now) & SatNOGS Telemetry Monitor (`astro_spacecraft_telemetry`, `apex-astro dsn`):** Live `eyes.nasa.gov/dsn/data/dsn.xml` dish-lock telemetry across Goldstone/Madrid/Canberra plus SatNOGS open ground-station observations with weak-carrier / failed-pass anomaly flagging.
- [x] **Module B — Pure-Rust NASA MAST TESS `PDCSAP_FLUX` Light-Curve Hunter (`astro_hunt_tess_lightcurve`, `apex-astro hunt-tess`):** Unauthenticated MAST CAOM search + allowlisted 307 S3 download + pure-Rust FITS `BINTABLE` (`TIME`, `PDCSAP_FLUX`, `QUALITY`) reader + pure-Rust median binning + automatic `lightkurve` PLD follow-up handoff.
- [x] **Module E — Open Seismology & Infrasound Bolide Correlator (`astro_correlate_seismo`, `apex-astro seismo`):** Live GEOFON + USGS FDSN event feeds + EarthScope / UIB Norway EIDA / GEOFON miniSEED waveform dataselect with pure-Rust miniSEED 2.0 (STEIM-1/STEIM-2/INT32/FLOAT32/FLOAT64) decoding, STA/LTA shockwave triggers, and acoustic bolide travel-time windows.
- [ ] **Module A — Live VHF Meteor Scatter Radar (`--features sdr`, awaits RTL-SDR hardware)**
- [ ] **Module F — Colony Mesh Parallax & Nightly Detector Federation (awaits multi-node deployment)**

---

## Phase 6 — Native GPU Mission HUD (`astro-hud`), Two-Way Agent Bridge & ACP Chat ✅ Complete
- [x] **Slice H1 — SolarHam GPU Floating Widget & Mission Control Console (`crates/astro-hud`):** Frameless draggable always-on-top `eframe`/`wgpu` HUD with live 60fps WGSL Heliosphere/Aurora shader (`heliosphere.wgsl`) + zero-GPU vector fallback, 5 live telemetry tabs (Space Weather & Nordic Mag, NASA DSN & SatNOGS, GPU Sky Plate Inspector, Pure-Rust TESS Hunter, Auto-Watch & Co-Op Notes).
- [x] **Slice H2 — Two-Way Loopback Agent ↔ HUD Bridge (`127.0.0.1:7420`, `astro_hud_control` MCP tool #16):** Live `GET /state` & `POST /command` allowing autonomous agents to push sky plates, banners, tab switches, watch schedules, and read human notes in real time.
- [x] **Slice H3 — Onboard CASTOR Astronomer Chat Drawer & Mk1.1 Readability Polish:** Collapsible right-hand CASTOR Comms drawer piggybacking on Antigravity CLI (`agy acp --disable-telemetry`, ACP v1 stdio JSON-RPC with full 16-tool `apex-astro` MCP access) plus direct Gemini REST API fallback (`GEMINI_API_KEY`), zero-tofu ASCII/styled controls (coral-red `[X]` close button, painted LEDs), crisp system-sans readable typography + live `A- / A+` UI zoom (`0.85×–1.50×`), and `./install.sh --with-hud`.
