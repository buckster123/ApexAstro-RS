//! JSON Schema definitions for the 6 core Agent-First (AUX) MCP tools.

use serde_json::{json, Value};

pub fn all_tool_schemas() -> Vec<Value> {
    vec![
        json!({
            "name": "astro_poll_candidates",
            "description": "Fetch top-ranked anomaly candidates from the local Layer 1 SQLite triage queue, filtered by surprise score, domain tag, or source. Returns compact AUX candidate cards with next_actions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "min_surprise": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.0 },
                    "domain": { "type": "string", "description": "Optional domain tag filter (e.g. optical_transient, single_transit_exoplanet)" },
                    "source": { "type": "string", "description": "Optional connector source filter (e.g. rubin_fink, tess_mast)" },
                    "dedupe": { "type": "boolean", "default": true, "description": "Deduplicate recurring scans by (source, source_id) keeping latest epoch; set false to inspect multi-epoch motion history" }
                }
            }
        }),
        json!({
            "name": "astro_crossmatch_all",
            "description": "Parallel cone-search across SIMBAD TAP (CDS/Harvard failover), Gaia DR3 TAP (GAVO/ESA/VizieR failover), and NASA/IPAC NED Extragalactic TAP (with redshift z) using ORDER BY DISTANCE ASC. Returns separation-sorted matches, novelty verdict, honest diagnostics, and follow-up affordances.",
            "inputSchema": {
                "type": "object",
                "required": ["ra_deg", "dec_deg"],
                "properties": {
                    "ra_deg": { "type": "number", "description": "Right Ascension in decimal degrees [0, 360)" },
                    "dec_deg": { "type": "number", "description": "Declination in decimal degrees [-90, 90]" },
                    "radius_arcsec": { "type": "number", "minimum": 0.5, "maximum": 120.0, "default": 10.0 }
                }
            }
        }),
        json!({
            "name": "astro_inspect_timeseries",
            "description": "Run Layer 1 single-transit dip detection, robust MAD statistics, and Haar wavelet transient energy analysis on a light curve. Never echoes raw arrays back into context.",
            "inputSchema": {
                "type": "object",
                "required": ["timestamps", "values"],
                "properties": {
                    "timestamps": { "type": "array", "items": { "type": "number" }, "description": "Timestamps in days (MJD/BTJD)" },
                    "values": { "type": "array", "items": { "type": "number" }, "description": "Flux or signal values" },
                    "policy_name": { "type": "string", "description": "Optional registered triage policy name" }
                }
            }
        }),
        json!({
            "name": "astro_render_triplet",
            "description": "Render a VLM-ready [Science | Reference | Difference] composite PNG triplet with arcsinh stretching, target reticles, and N/E orientation markers from local FITS file paths.",
            "inputSchema": {
                "type": "object",
                "required": ["science_fits", "reference_fits"],
                "properties": {
                    "science_fits": { "type": "string", "description": "Path to 2D Science FITS file" },
                    "reference_fits": { "type": "string", "description": "Path to 2D Reference FITS file" },
                    "difference_fits": { "type": "string", "description": "Optional path to pre-computed Difference FITS file" },
                    "output_name": { "type": "string", "description": "Optional output PNG filename under artifacts/" },
                    "panel_size": { "type": "integer", "minimum": 64, "maximum": 512, "default": 192 },
                    "inline_image": { "type": "boolean", "default": false, "description": "Attach rendered PNG inline for direct multimodal VLM inspection" }
                }
            }
        }),
        json!({
            "name": "astro_run_sandbox_script",
            "description": "Execute a confined, ephemeral Python analysis script (astropy/lightkurve/astroquery) or a built-in parameterized template (e.g. 'tess_pld_single_transit') with scrubbed environment, strict timeout, and token-budgeted output.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "script": { "type": "string", "description": "Raw Python source code to execute inside the ephemeral sandbox (required unless 'template' is specified)" },
                    "template": {
                        "type": "string",
                        "enum": ["tess_pld_single_transit"],
                        "description": "Optional built-in vetted sandbox template (currently: 'tess_pld_single_transit')"
                    },
                    "template_args": {
                        "type": "object",
                        "description": "Arguments for the chosen template (for tess_pld_single_transit: { target, sector?, dip_sigma?, min_points?, pld_components?, bin_minutes?, merge_gap_days? })"
                    },
                    "timeout_secs": { "type": "integer", "minimum": 1, "maximum": 120, "default": 30 }
                }
            }
        }),
        json!({
            "name": "astro_register_detector",
            "description": "Validate a declarative TOML/JSON Layer 1 triage policy against the offline precision/recall/F1 benchmark gate, promote it into <data_dir>/policies/ if it passes, and emit a ready-to-store Cerebro procedure handoff payload.",
            "inputSchema": {
                "type": "object",
                "required": ["name"],
                "properties": {
                    "name": { "type": "string", "description": "Policy identifier (alphanumeric, '_' or '-')" },
                    "version": { "type": "string", "default": "1.0.0" },
                    "min_cutout_snr": { "type": "number", "default": 5.0 },
                    "max_cosmic_ray_sharpness": { "type": "number", "default": 8.0 },
                    "min_transit_dip_sigma": { "type": "number", "default": 4.0 },
                    "min_transit_points": { "type": "integer", "default": 3 },
                    "min_surprise_emit": { "type": "number", "default": 0.55 },
                    "enable_local_onnx": { "type": "boolean", "default": true },
                    "min_precision_gate": { "type": "number", "default": 0.75 },
                    "min_recall_gate": { "type": "number", "default": 0.75 },
                    "dry_run": { "type": "boolean", "default": false, "description": "Evaluate benchmark without persisting policy" }
                }
            }
        }),
        json!({
            "name": "astro_inspect_fink_object",
            "description": "Fetch live Science, Template (Reference), Difference cutouts and slim RA/Dec/photometry metadata from the Fink broker for a ZTF objectId, run Layer 1 central-ROI PSF-vs-cosmic-ray triage on the PSF-matched Difference stamp, and render a real VLM [Science | Reference | Difference] PNG triplet.",
            "inputSchema": {
                "type": "object",
                "required": ["object_id"],
                "properties": {
                    "object_id": { "type": "string", "description": "ZTF alert objectId (e.g. ZTF26acibmps)" },
                    "panel_size": { "type": "integer", "minimum": 64, "maximum": 512, "default": 192 },
                    "persist": { "type": "boolean", "default": true, "description": "Upsert inspected object into local SQLite triage queue" },
                    "inline_image": { "type": "boolean", "default": false, "description": "Attach rendered triplet PNG inline for direct multimodal VLM inspection" }
                }
            }
        }),
        json!({
            "name": "astro_scan_mpc_neocp",
            "description": "Poll the live Minor Planet Center NEO Confirmation Page (neocp.txt), score unconfirmed Near-Earth Objects, and flag candidates aligned with the Taurid 7:2 resonant swarm corridor.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 10 },
                    "persist": { "type": "boolean", "default": true, "description": "Persist ranked NEO candidates into local SQLite triage queue" }
                }
            }
        }),
        json!({
            "name": "astro_mine_cutouts",
            "description": "Unsupervised archival cutout miner: fetches live DESI Legacy DR10 FITS cutouts with automatic Pan-STARRS1 (PS1, dec >= -30°) fallback for out-of-footprint targets, embeds each cutout via tier-aware ONNX or pure-Rust CAS/Gini/M20 morphology, ranks outliers, renders PNGs for top anomalies, and persists them to SQLite.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "targets": {
                        "type": "array",
                        "description": "Array of {id?, ra_deg, dec_deg} targets to fetch from DESI Legacy DR10 / Pan-STARRS PS1",
                        "items": {
                            "type": "object",
                            "required": ["ra_deg", "dec_deg"],
                            "properties": {
                                "id": { "type": "string" },
                                "ra_deg": { "type": "number" },
                                "dec_deg": { "type": "number" }
                            }
                        }
                    },
                    "survey": {
                        "type": "string",
                        "enum": ["auto", "desi", "panstarrs"],
                        "default": "auto",
                        "description": "Survey selection: 'auto' tries DESI DR10 first and falls back to Pan-STARRS PS1 (dec >= -30°)"
                    },
                    "size_px": { "type": "integer", "minimum": 32, "maximum": 256, "default": 96 },
                    "render_top": { "type": "integer", "minimum": 0, "maximum": 10, "default": 3 },
                    "persist": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "astro_morning_digest",
            "description": "Generate a grouped Morning Discovery Digest (Markdown + structured sections) from the local SQLite triage queue across optical transients, Taurid/MPC NEOs, TESS dips, and archival cutout anomalies, optionally saving it to disk and exporting JSONL for astro-sandbox.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "min_surprise": { "type": "number", "minimum": 0.0, "maximum": 1.0, "default": 0.45 },
                    "per_domain_limit": { "type": "integer", "minimum": 1, "maximum": 20, "default": 5 },
                    "save": { "type": "boolean", "default": true },
                    "include_raw": { "type": "boolean", "default": false, "description": "Include full raw CandidatePacket arrays alongside compact sections & Markdown" }
                }
            }
        }),
        json!({
            "name": "astro_inspect_waterfall",
            "description": "Domain-agnostic radio / RTL-SDR spectrogram anomaly scorer: suppresses persistent narrowband RFI carriers per frequency channel, detects transient meteor-scatter pings or broadband bursts, and renders a plasma waterfall PNG.",
            "inputSchema": {
                "type": "object",
                "required": ["power_db"],
                "properties": {
                    "power_db": {
                        "type": "array",
                        "description": "2D array [n_time][n_freq] of power values in dB",
                        "items": { "type": "array", "items": { "type": "number" } }
                    },
                    "freq_start_mhz": { "type": "number", "default": 143.0 },
                    "freq_step_mhz": { "type": "number", "default": 0.005 },
                    "time_step_secs": { "type": "number", "default": 0.25 },
                    "output_name": { "type": "string", "default": "waterfall.png" },
                    "inline_image": { "type": "boolean", "default": false, "description": "Attach rendered waterfall PNG inline for direct multimodal VLM inspection" }
                }
            }
        }),
        json!({
            "name": "astro_space_weather",
            "description": "Live Space Weather & Fennoscandian Magnetometer Nowcaster (Phase 5C): queries NOAA SWPC 1-min L1 solar wind (Bz, speed, density), planetary Kp, and Nordic INTERMAGNET ground magnetometers (ABK Abisko, SOD Sodankylä, NUR Nurmijärvi, LER Lerwick) to detect southward IMF turnings and local dB/dt substorm onsets.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "station": {
                        "type": "string",
                        "enum": ["ABK", "SOD", "NUR", "LER"],
                        "default": "ABK",
                        "description": "Nordic INTERMAGNET station code (ABK=Abisko 68.4°N, SOD=Sodankylä 67.4°N, NUR=Nurmijärvi 60.5°N, LER=Lerwick 60.1°N)"
                    },
                    "persist": { "type": "boolean", "default": true, "description": "Persist nowcast into local SQLite triage queue" }
                }
            }
        }),
        json!({
            "name": "astro_spacecraft_telemetry",
            "description": "Live NASA Deep Space Network (DSN Now) & SatNOGS Ground-Station Telemetry Monitor (Phase 5D): tracks active Goldstone/Madrid/Canberra dish locks (band, data rate, received power, RTLT) and recent SatNOGS satellite passes with anomaly flagging.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_dsn": { "type": "boolean", "default": true },
                    "include_satnogs": { "type": "boolean", "default": true },
                    "norad_id": { "type": "integer", "description": "Optional NORAD catalog ID filter for SatNOGS observations" },
                    "satnogs_limit": { "type": "integer", "minimum": 1, "maximum": 25, "default": 5 },
                    "persist": { "type": "boolean", "default": true, "description": "Persist notable DSN links and flagged SatNOGS passes into SQLite" }
                }
            }
        }),
        json!({
            "name": "astro_hunt_tess_lightcurve",
            "description": "Pure-Rust NASA MAST TESS PDCSAP_FLUX light-curve hunter (Phase 5B): queries MAST CAOM, downloads a TESS SPOC FITS BINTABLE directly in Rust (zero Python), optionally bins cadences, runs Layer 1 single-transit dip & Haar-wavelet triage, persists flagged candidates to SQLite, and suggests lightkurve PLD centroid-vetting follow-up.",
            "inputSchema": {
                "type": "object",
                "required": ["tic_id"],
                "properties": {
                    "tic_id": { "type": "string", "description": "TESS Input Catalog ID (e.g. '25155310' or 'TIC 25155310')" },
                    "sector": { "type": "integer", "description": "Optional TESS sector number (omit for first available 120s SPOC sector)" },
                    "bin_minutes": { "type": "number", "default": 15.0, "description": "Pure-Rust median binning window in minutes before Layer 1 dip search (0 disables binning)" },
                    "policy_name": { "type": "string", "description": "Optional registered triage policy name" },
                    "persist": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "astro_correlate_seismo",
            "description": "Open Seismology & Infrasound Bolide Correlator (Phase 5E): queries live FDSN seismic/explosion event catalogs (GEOFON + USGS) and/or fetches and decodes live FDSN miniSEED waveforms (EarthScope / UIB Norway EIDA / GEOFON, default Kongsberg Norway IU.KONO.00.BHZ) in pure Rust with STA/LTA shockwave detection.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "include_events": { "type": "boolean", "default": true },
                    "include_waveform": { "type": "boolean", "default": true },
                    "nordic_only": { "type": "boolean", "default": true, "description": "Restrict event query to Fennoscandia/Nordic bounding box (55-72N, 0-32E); false queries global" },
                    "min_magnitude": { "type": "number", "default": 2.5 },
                    "event_limit": { "type": "integer", "minimum": 1, "maximum": 25, "default": 5 },
                    "network": { "type": "string", "default": "IU" },
                    "station": { "type": "string", "default": "KONO" },
                    "location": { "type": "string", "default": "00" },
                    "channel": { "type": "string", "default": "BHZ" },
                    "start_utc": { "type": "string", "description": "Optional ISO-8601 UTC start time for bolide/event window (defaults to 15 min ago)" },
                    "duration_secs": { "type": "integer", "minimum": 15, "maximum": 300, "default": 60 },
                    "persist": { "type": "boolean", "default": true }
                }
            }
        }),
        json!({
            "name": "astro_hud_control",
            "description": "Two-way live control bridge to the native GPU `astro-hud` window (`127.0.0.1:7420`): read the user's live HUD state & pinned notes (`get_state`), or push sky plates, banners, tab switches, compact/console mode toggles, Nordic station changes, live Fink/TESS actions, and auto-watch schedules in real time.",
            "inputSchema": {
                "type": "object",
                "required": ["action"],
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "get_state",
                            "focus_tab",
                            "set_mode",
                            "pin_image",
                            "post_banner",
                            "clear_banner",
                            "refresh_now",
                            "set_station",
                            "inspect_fink",
                            "hunt_tess",
                            "crossmatch",
                            "schedule_watch"
                        ]
                    },
                    "port": { "type": "integer", "default": 7420, "description": "Loopback HUD bridge port (default 7420)" },
                    "tab": { "type": "string", "description": "Target tab for focus_tab (helio|dsn|sky_plate|tess|watch)" },
                    "compact": { "type": "boolean" },
                    "always_on_top": { "type": "boolean" },
                    "opacity": { "type": "number", "minimum": 0.35, "maximum": 1.0 },
                    "shader_enabled": { "type": "boolean" },
                    "path": { "type": "string", "description": "Absolute PNG path for pin_image" },
                    "title": { "type": "string" },
                    "subtitle": { "type": "string" },
                    "level": { "type": "string", "enum": ["info", "watch", "alert"] },
                    "message": { "type": "string" },
                    "target": { "type": "string", "description": "Refresh target (all|space_weather|dsn|seismo|queue)" },
                    "station": { "type": "string", "enum": ["ABK", "SOD", "NUR", "LER"] },
                    "object_id": { "type": "string" },
                    "tic_id": { "type": "string" },
                    "sector": { "type": "integer" },
                    "bin_minutes": { "type": "number" },
                    "ra_deg": { "type": "number" },
                    "dec_deg": { "type": "number" },
                    "radius_arcsec": { "type": "number" },
                    "space_weather_secs": { "type": "integer" },
                    "dsn_secs": { "type": "integer" },
                    "seismo_secs": { "type": "integer" }
                }
            }
        }),
    ]
}
