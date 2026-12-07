# Agent-First UX (AUX) Contract & MCP Tool Reference

Every MCP tool in `astro-mcp` and every `--json` subcommand in `apex-astro` obeys the **Agent-First UX (AUX)** contract so LLM/VLM agents can reason cleanly over astronomical telemetry without blowing context budgets or hitting opaque errors.

---

## 1. Response Envelope

All tool responses serialize as a deterministic JSON envelope (`astro_core::AuxResponse<T>`):

```json
{
  "status": "ok | partial | blocked | error",
  "summary": "One-sentence semantic headline",
  "data": {},
  "diagnostics": [
    {
      "upstream": "simbad_tap",
      "http_status": 429,
      "root_cause": "upstream returned HTTP 429 Too Many Requests: ...",
      "retry_after_secs": 60,
      "fallback_hint": "SIMBAD TAP may be temporarily busy; retry in 30s or query VizieR directly."
    }
  ],
  "next_actions": [
    {
      "tool": "astro_crossmatch_all",
      "arguments": { "ra_deg": 150.119166, "dec_deg": 2.205833, "radius_arcsec": 10.0 },
      "rationale": "Cross-match top candidate DEMO-TRANS-001 against SIMBAD & Gaia DR3"
    }
  ]
}
```

### Core Guarantees
1. **Strict Token Budgets:** Raw FITS pixel matrices and full light-curve arrays are never echoed into tool outputs. Tools emit compact statistical summaries and local artifact paths (PNG triplets, FITS slices, SQLite IDs). Sandbox stdout/stderr is hard-capped at 16 KiB with explicit truncation flags.
2. **Actionable Affordances (`next_actions`):** Responses suggest concrete, valid follow-up MCP tool calls and arguments so agents can chain investigations (`poll` → `render_triplet` → `crossmatch_all` → `run_sandbox_script`).
3. **Honest Diagnostics:** Upstream failures never collapse into `"internal error"`. `diagnostics[]` surfaces the exact upstream name, HTTP status code, `Retry-After` window, and fallback mirror or installation hint.
4. **SSRF & Sandbox Safety:** Outbound HTTP requests are restricted to HTTPS on an explicit astronomical archive host allowlist (`astro_ingest::DEFAULT_ALLOWED_HOSTS`). Python execution runs isolated (`python3 -I`) with a scrubbed environment, temporary working directory, and kill-on-drop wall-clock timeout.

---

## 2. MCP Wire Behavior (`astro-mcp`)

- **Transport:** Bounded newline-delimited JSON-RPC 2.0 over `stdio` (16 MiB max frame cap; malformed frames emit `-32700` without crashing the daemon).
- **Handshake Compatibility:** Handles `initialize` and `ping` inside the main dispatch loop with an `initialized` guard — rejecting premature `tools/*` calls (`-32601`) while allowing clients like Antigravity CLI that probe `server/discover` before falling back to `initialize` to connect cleanly.
- **Per-Call Panic Isolation:** Every `tools/call` executes on an isolated Tokio task; a handler panic converts cleanly into JSON-RPC `-32603` without bringing down the server.

---

## 3. Core MCP Tools

| Tool | Required Args | Optional Args | Purpose |
| :--- | :--- | :--- | :--- |
| `astro_poll_candidates` | *(none)* | `limit` (1–50), `min_surprise` (0–1), `domain`, `source` | Fetch top-ranked candidates from the local SQLite triage queue. |
| `astro_crossmatch_all` | `ra_deg`, `dec_deg` | `radius_arcsec` (0.5–120, default `10.0`) | Parallel cone-search across SIMBAD TAP & VizieR Gaia DR3 TAP; returns separation-sorted matches (max 20) and `NoveltyVerdict`. |
| `astro_inspect_timeseries` | `timestamps[]`, `values[]` | `policy_name` | Run single-transit box-dip detection, robust MAD statistics, and 1-level Haar wavelet energy ratio. |
| `astro_render_triplet` | `science_fits`, `reference_fits` | `difference_fits`, `output_name`, `panel_size` (64–512) | Render VLM-ready `[Science \| Reference \| Difference]` PNG with arcsinh stretch, reticles, N/E compass, and cosmic-ray triage metrics. |
| `astro_run_sandbox_script` | `script` | `timeout_secs` (1–120, default `30`) | Execute an ephemeral Python (`astropy`/`lightkurve`/`astroquery`) analysis script inside `astro-sandbox`. |
| `astro_register_detector` | `name` | `version`, `min_cutout_snr`, `max_cosmic_ray_sharpness`, `min_transit_dip_sigma`, `min_transit_points`, `min_surprise_emit`, `enable_local_onnx`, `min_precision_gate`, `min_recall_gate`, `dry_run` | Benchmark a declarative Layer 1 triage policy against the offline precision/recall/F1 validation suite, promote to `<data_dir>/policies/` if it passes, and emit a Cerebro `store_procedure` handoff payload. |
| `astro_inspect_fink_object` | `object_id` | `panel_size` (64–512, default `192`) | Fetch live `Science`/`Template`/`Difference` stamps from Fink for a ZTF `objectId`, run Layer 1 PSF-vs-cosmic-ray triage, and render a real VLM triplet PNG. |
| `astro_scan_mpc_neocp` | *(none)* | `limit` (1–50, default `10`), `persist` (bool, default `true`) | Poll the live Minor Planet Center NEO Confirmation Page (`neocp.txt`), score unconfirmed NEOs, and flag Taurid-stream aligned candidates. |
| `astro_mine_cutouts` | `targets[]` (`{id?, ra_deg, dec_deg}`) | `size_px` (32–256), `render_top` (0–10), `persist` (bool) | Fetch live DESI Legacy FITS cutouts with polite pacing, embed via tier-aware ONNX or pure-Rust CAS/Gini/M20 morphology, rank unsupervised outliers, render PNGs, and persist anomalies. |
| `astro_morning_digest` | *(none)* | `min_surprise` (default `0.45`), `per_domain_limit` (default `5`), `save` (bool) | Generate a domain-grouped Markdown Morning Discovery Digest + zero-copy JSONL export from the local SQLite triage queue. |
| `astro_inspect_waterfall` | `power_db` (`[n_time][n_freq]`) | `freq_start_mhz`, `freq_step_mhz`, `time_step_secs`, `output_name` | Suppress persistent narrowband RFI carriers per channel, detect transient meteor-scatter pings or broadband bursts, and render a plasma waterfall PNG. |

---

## 4. Python Sandbox Setup (Optional)

Pure-Rust features work with zero Python packages. To unlock `astropy` / `lightkurve` / `astroquery` inside `astro_run_sandbox_script`, create an isolated venv at `~/.apex-astro/.venv`:

```bash
python3 -m venv ~/.apex-astro/.venv
~/.apex-astro/.venv/bin/pip install astropy lightkurve astroquery numpy
apex-astro status
```

`astro-sandbox` automatically detects `~/.apex-astro/.venv/bin/python` when present.
