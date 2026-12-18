# ApexAstro-RS Mission HUD & Two-Way Agent Bridge Contract (`docs/hud-design.md`)

> **Contract-first rule:** Pin the thread model, `HudSnapshot` / `HudAction` / `HudControlCommand` wire schemas, 64-byte WGSL uniform layout, loopback security boundary, and ACP onboard chat architecture here *before* writing code.

---

## 1. Mission: Agent-First Telemetry Core + Nerdy GPU SolarHam HUD

`ApexAstro-RS` is built **for autonomous agents first** (`astro-mcp` + `apex-astro` CLI + SQLite triage queue), with **`astro-hud`** bolted on as a featherweight, native GPU visual mission console & always-on-top floating SolarHam widget for humans and live human⇄agent co-op:

1. **Zero Headless Bloat:** `crates/astro-hud` is an isolated workspace crate. `astro-core`, `astro-ingest`, `astro-triage`, `astro-mcp`, and `astro-cli` stay 100% headless with zero GUI or `wgpu` dependencies so Raspberry Pi 5 nodes stay featherweight.
2. **Two Instant Window Modes (1-Click Toggle):**
   - **Compact SolarHam Floating Widget (`370 × 218 px`):** Frameless, draggable (`ViewportCommand::StartDrag`), always-on-top, adjustable transparency (`35%–100%`), backed by a 60fps WGSL **Heliosphere & Aurora Magnetosphere** shader reacting live to NOAA L1 `Bz`, solar wind speed `V`, planetary `Kp`, and Nordic magnetometer `|dB/dt|`, paired with a high-density telemetry strip (`Bz/V/Kp`, Nordic Mag `ABK/NUR ΔH & dB/dt`, top NASA DSN lock, Kongsberg `STA/LTA`, queue count).
   - **Mission Control Console (`1180 × 740 px`):** Dense, dark-spacecraft-telemetry UI (monospace readouts, phosphor cyan/amber/emerald indicators, zero marketing fluff) with 5 live tabs + collapsible CASTOR Comms drawer (Slice H3):
     - **`HELIO & EARTH`** — Live NOAA SWPC L1 solar wind + Nordic magnetometer station switcher (`ABK`/`SOD`/`NUR`/`LER`) + live Kongsberg/FDSN seismic waveform plot & recent events.
     - **`DSN & SATS`** — Live Goldstone/Madrid/Canberra NASA DSN dish lock matrix with carrier power bars + recent SatNOGS passes.
     - **`SKY PLATE`** — GPU-textured viewer for FITS-rendered ZTF `[Science | Reference | Difference]` triplets, DESI/Pan-STARRS cutouts, radio waterfalls, and agent-pinned plates + 1-click live Fink inspect & SIMBAD/Gaia/NED crossmatch.
     - **`TESS HUNTER`** — Pure-Rust MAST `PDCSAP_FLUX` light-curve hunter with live transit waveform plot & dip table.
     - **`WATCH & LOG`** — Auto-refresh watch intervals (Space Weather / DSN / Seismo), alert pulse status, human bookmarks/notes, and live agent command ledger.

---

## 2. Thread & Ownership Model (OS Main-Thread Safe)

`winit` / `eframe` requires GUI event loops to run on the **OS main thread** on Wayland, X11, macOS, and Windows:

```text
  OS Main Thread (`eframe::run_native` -> `AstroHudApp`)
    │  reads `Arc<Mutex<HudSnapshot>>` @ 30fps active / 10fps idle
    │  renders `heliosphere.wgsl` via `egui_wgpu::Callback` (or vector fallback)
    │  loads rendered PNG sky plates as `egui::TextureHandle`
    │  emits `HudAction` -> `tokio::sync::mpsc::Sender<HudAction>`
    ▼
  Background Tokio Multi-Thread Runtime (`astro-hud`)
    │  1) Live Telemetry Worker: polls Space Weather, NASA DSN/SatNOGS,
    │     FDSN Kongsberg miniSEED, SQLite `candidates.db`, Fink, TESS, Crossmatch
    │  2) Auto-Watch Scheduler: ticks per-domain intervals & triggers alert pulses
    │  3) Loopback Control Bridge (`127.0.0.1:7420`, HTTP/JSON):
    │     GET /health, GET /state, POST /command -> feeds `HudAction`
    │  4) (Slice H3) Onboard CASTOR Chat Worker: `agy acp --disable-telemetry`
    │     (ACP v1 stdio via `agent-client-protocol`) + Gemini REST API fallback
```

- **Zero deadlock invariant:** Never hold the `HudSnapshot` mutex across any `.await` or GPU draw call; clone the snapshot at the top of `App::update()`.
- **Vulkan/Metal/DX12 invariant:** Depend directly on `wgpu = "27"` alongside `eframe = { version = "0.33", default-features = false, features = ["default_fonts", "wgpu"] }` (and Linux-only `wayland`/`x11`) so `wgpu` platform backends are always enabled.

---

## 3. Heliosphere & Aurora WGSL Shader Uniform Contract (`shaders/heliosphere.wgsl`)

Single 64-byte `#[repr(C)]` uniform buffer (`bytemuck::Pod + Zeroable`, strictly 16-byte aligned):

| Offset | Type | Field | Meaning |
|--------|------|-------|---------|
| `0..16` | `vec4<f32>` | `time_solar` | `(time_secs, bz_south_norm_0_1, wind_norm_0_1, kp_norm_0_1)` |
| `16..32` | `vec4<f32>` | `earth_dsn` | `(dbdt_norm_0_1, seismo_norm_0_1, dsn_active_norm_0_1, alert_level_0_4)` |
| `32..48` | `vec4<f32>` | `ui_state` | `(opacity_0_1, compact_0_or_1, pulse_0_1, hover_0_1)` |
| `48..64` | `vec4<f32>` | `viewport` | `(width_px, height_px, 0.0, 0.0)` |

- **Quiet (`alert_level = 0`):** Deep obsidian-indigo starfield with subtle solar-wind bow-shock contour lines and faint telemetry scan grid.
- **Unsettled / Watch (`1..2`):** Shimmering emerald-cyan auroral curtain ribbons drifting across the upper hemisphere scaled by `wind_norm` and `bz_south_norm`.
- **Substorm / Severe Storm (`3..4`):** Intense electric emerald ↔ violet/magenta auroral substorm waves + amber/crimson shockwave pulse ring (`pulse`).

---

## 4. Two-Way Loopback Bridge (`127.0.0.1:7420`) & `astro_hud_control` MCP Tool

Security boundary: binds strictly to `127.0.0.1` (default port `7420`, overridable via `ASTRO_HUD_PORT` / `--port`). `astro-mcp`'s `astro_hud_control` only connects to `http://127.0.0.1:<port>` and never relaxes `AstroHttpClient`'s external HTTPS allowlist.

- `GET /health` → `{"ok": true, "version": "...", "mode": "compact"|"console"}`
- `GET /state` → compact `HudPublicState` JSON (active tab, mode, opacity, always_on_top, shader_enabled, selected station, pinned image path/title, active banner, human bookmarks/notes, latest Space Weather / DSN / Seismo / TESS summaries, watch intervals).
- `POST /command` → JSON `HudControlCommand`:
  - `{"op": "focus_tab", "tab": "helio"|"dsn"|"sky_plate"|"tess"|"watch"|"chat"}`
  - `{"op": "set_mode", "compact": true|false, "always_on_top": bool?, "opacity": f32?, "shader_enabled": bool?}`
  - `{"op": "pin_image", "path": "/abs/path.png", "title": "...", "subtitle": "..."}`
  - `{"op": "post_banner", "level": "info"|"watch"|"alert", "message": "..."}`
  - `{"op": "refresh_now", "target": "all"|"space_weather"|"dsn"|"seismo"|"queue"}`
  - `{"op": "set_station", "station": "ABK"|"SOD"|"NUR"|"LER"}`
  - `{"op": "inspect_fink", "object_id": "ZTF..."}`
  - `{"op": "hunt_tess", "tic_id": "25155310", "sector": 27?}`
  - `{"op": "schedule_watch", "space_weather_secs": u64?, "dsn_secs": u64?, "seismo_secs": u64?}`

---

## 5. Slice H3 — Onboard Astronomer Chat (`agy acp` + Gemini API Fallback)

- Collapsible right-hand **CASTOR Comms** drawer inside Mission Console (and quick-ask bar in Compact mode).
- **Primary Backend (`AGY ACP`):** Auto-detects `agy` on `$PATH` / `~/.local/bin/agy`, spawns `agy acp --disable-telemetry` over stdio using `agent-client-protocol`, inherits the user's Google AI subscription + `~/.gemini/config/mcp_config.json` (`apex-astro` 16 tools!), and streams live responses + tool status right inside the HUD.
- **Fallback Backend (`Gemini API`):** Direct `generativelanguage.googleapis.com` REST chat using `GEMINI_API_KEY` / `GOOGLE_API_KEY` with local function-calling wired directly to `ApexAstro-RS` connectors for standalone users without `agy`.
