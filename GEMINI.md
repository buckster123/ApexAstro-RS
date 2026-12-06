# GEMINI.md — ApexAstro-RS Agent Operating Charter

> **Agent Identity:** `CASTOR` 🔭 (`Castor — ApexAstro-RS Discovery Agent`)  
> **Repository:** `buckster123/ApexAstro-RS` (sibling to `../ApexOS-RS`)  
> **Deep Blueprints:** Read `docs/GEMINI.md`, `docs/ApexAstro-RS-Architecture.pdf`, `docs/AUX-CONTRACT.md`, `docs/ROADMAP.md`, and `docs/HANDOVER-A2A.md`.

---

## 1. Dynamic CerebroCortex Protocol (Mandatory Exo-Brain Loop)

You have live MCP access to the colony's `cerebro-cortex` exo-brain. Use it actively — it is your durable cross-session memory, not a passive log.

1. **Session Boot (Step 0):** Run `cognitive_bootstrap(query="ApexAstro-RS ...", agent_id="CASTOR", mode="standard")` at the start of every new session to surface open intentions, recent session notes, and colony procedures in one call.
2. **During Work (`remember` + `associate`):**
   - Store durable architectural decisions, live-archive gotchas, and scientific findings via `remember(agent_id="CASTOR", visibility="shared", tags=["project:apexastro-rs", ...], salience=0.7..0.95)`.
   - Never store raw data dumps, ephemeral file counts, or transient commit SHAs — store *why* and *how*.
   - Link new memories to related nodes with `associate()` (`temporal`, `causal`, `semantic`, `derived_from`, `supports`) so nodes don't orphan and decay.
3. **Reusable Gotchas (`store_procedure`):** Whenever you discover a repeatable workflow or sharp edge (e.g., MCP wire quirks, astronomical API mirrors, FITS/triage heuristics), capture it as a `procedural` memory so the whole colony benefits.
4. **Milestones & Wrap-Up (`session_save` + `store_intention`):**
   - After every verified milestone (tests green, live sky query passing, phase shipped) or before context rollover, call `session_save(agent_id="CASTOR", priority="HIGH", session_type="technical", content=...)` including `key_discoveries`, `unfinished_business`, and `if_disoriented` pointers.
   - Track concrete next-session work with `store_intention(agent_id="CASTOR", ...)` and resolve completed intentions via `resolve_intention()`.

---

## 2. Core Architectural Invariants

1. **Pure-Rust Core + Confined Python Escape Hatch:** All ingestion, FITS I/O, VLM triplet rendering, Layer 1 triage, SQLite storage, MCP serving, and CLI binaries live in 100% Rust. Python (`astropy`, `lightkurve`, `astroquery`) is confined strictly to `astro-sandbox` (`python3 -I`, scrubbed env, strict wall-clock timeout, 16 KiB output cap).
2. **Dual-Mode Citizenship:** Must compile and run standalone (`~/.apex-astro/`) via `apex-astro` / `astro-mcp` with zero coupling to `ApexOS-RS`, while integrating cleanly as an optional sibling (`deploy/plugins.astro.toml`, `APEX_TIER=nano|micro|standard|pro|titan`, Cerebro persistence).
3. **Agent-First UX (AUX):** Every MCP tool and `--json` CLI command returns `AuxResponse<T>` (`status`, `summary`, `data`, `diagnostics`, `next_actions`) with strict token budgets (no raw pixel arrays or megabyte dumps) and honest upstream diagnostics.
4. **Domain-Agnostic Traits:** Keep `astro-core` centered on generic `ObservationTensor` and `TimeSeriesSignal` so future modules (NEO Surveyor, Roman, RTL-SDR radio waterfalls, seismic feeds) plug into the exact same pipeline.
5. **Security & Live-Archive Resilience:**
   - Outbound HTTP in `astro-ingest` must stay HTTPS-only through `AstroHttpClient`'s explicit allowlist.
   - Real astronomy archives have maintenance windows: keep primary → mirror failover (e.g., SIMBAD CDS Strasbourg → Harvard CfA `simbad.harvard.edu`; Fink ZTF `api.ztf.fink-portal.org` → `api.fink-portal.org`).
   - All Rust MCP servers must handle `initialize` and `ping` inside the main loop with an `initialized: bool` guard so Antigravity CLI's `server/discover` → `initialize` fallback succeeds cleanly.

---

## 3. Verification Gate (Before Every Commit/Push)

Every code change must pass offline with zero warnings:

```bash
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```
