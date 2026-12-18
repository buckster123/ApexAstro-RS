//! JSON-RPC dispatch and AUX tool handlers for `astro-mcp`.

use std::sync::Arc;

use astro_core::fits::{bin_timeseries, read_fits_2d};
use astro_core::{
    build_morning_digest, dedupe_latest_by_source, export_candidates_jsonl,
    policy_to_cerebro_procedure, render_cutout_png, render_triplet_png, render_waterfall_png,
    AuxResponse, CandidateFilter, CandidatePacket, CandidateStore, DomainTag, Epoch,
    HonestDiagnostic, NextAction, SignalModality, SkyCoord, Spectrogram, TimeSeries,
    TripletOptions,
};
use astro_ingest::{
    assess_taurid_swarm, crossmatch_all, fetch_archival_fits_batch, ArchivalCutoutSurvey,
    FdsnSeismoConnector, FinkTransientConnector, MastTessConnector, MpcNeocpConnector,
    NoveltyVerdict, SeismoReport, SpaceWeatherConnector, SpacecraftTelemetryConnector,
};
use astro_sandbox::{
    render_tess_pld_single_transit_script, run_python_script, SandboxConfig, TessPldRequest,
};
use astro_triage::{
    evaluate_policy, resolve_cutout_embedder, score_cutout_pair, score_difference_cutout,
    score_timeseries, score_waterfall, CutoutAnomalyMiner, CutoutSample, OnnxModelConfig,
    PolicyStore, TriagePolicy,
};
use serde_json::{json, Value};

use crate::{tools, AstroMcpContext};

pub fn handle_initialize(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": {
            "protocolVersion": "2024-11-05",
            "capabilities": { "tools": {} },
            "serverInfo": {
                "name": "astro-mcp",
                "version": env!("CARGO_PKG_VERSION")
            }
        }
    })
}

pub fn handle_ping(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": {}
    })
}

pub fn tools_list(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "result": { "tools": tools::all_tool_schemas() }
    })
}

pub fn method_not_found(req: &Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": req["id"],
        "error": { "code": -32601, "message": "method not found" }
    })
}

pub fn parse_error() -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": Value::Null,
        "error": { "code": -32700, "message": "parse error" }
    })
}

struct ToolReply {
    payload: Value,
    inline_image_path: Option<String>,
}

impl ToolReply {
    fn json(payload: Value) -> Self {
        Self {
            payload,
            inline_image_path: None,
        }
    }

    fn with_inline_image(payload: Value, path: Option<String>) -> Self {
        Self {
            payload,
            inline_image_path: path,
        }
    }
}

/// Zero-dependency RFC 4648 base64 encoder for optional inline MCP image blocks.
fn encode_base64(bytes: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = *chunk.get(1).unwrap_or(&0) as u32;
        let b2 = *chunk.get(2).unwrap_or(&0) as u32;
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Panic-isolated MCP tool dispatcher.
pub async fn dispatch_tool(msg: Value, ctx: Arc<AstroMcpContext>) -> Value {
    let id = msg["id"].clone();
    let handle = tokio::spawn(async move {
        let params = &msg["params"];
        let name = params["name"].as_str().unwrap_or("").to_string();
        let args = params["arguments"].clone();
        route(&name, &args, ctx).await
    });

    match handle.await {
        Ok(Ok(mut reply)) => {
            let mut content = Vec::new();
            let mut inline_b64: Option<String> = None;
            if let Some(img_path) = reply.inline_image_path.take() {
                if let Ok(bytes) = std::fs::read(&img_path) {
                    inline_b64 = Some(encode_base64(&bytes));
                    let aux_caption = serde_json::to_string_pretty(&reply.payload)
                        .unwrap_or_else(|_| "{}".to_string());
                    if let Some(obj) = reply.payload.as_object_mut() {
                        // Also attach the vision path sentinel so hosts like ApexOS-RS
                        // shim and forward the image + full AUX text natively.
                        obj.insert("vision".to_string(), json!({ "path": img_path }));
                        obj.insert("text".to_string(), Value::String(aux_caption));
                    }
                }
            }
            let text =
                serde_json::to_string_pretty(&reply.payload).unwrap_or_else(|_| "{}".to_string());
            content.push(json!({ "type": "text", "text": text }));
            if let Some(b64) = inline_b64 {
                content.push(json!({
                    "type": "image",
                    "data": b64,
                    "mimeType": "image/png"
                }));
            }
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "result": {
                    "content": content
                }
            })
        }
        Ok(Err((code, message))) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message }
        }),
        Err(join_err) => json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": {
                "code": -32603,
                "message": format!("tool handler panicked (isolated): {join_err}")
            }
        }),
    }
}

async fn route(
    name: &str,
    args: &Value,
    ctx: Arc<AstroMcpContext>,
) -> Result<ToolReply, (i32, String)> {
    match name {
        "astro_poll_candidates" => tool_poll_candidates(args, &ctx).map(ToolReply::json),
        "astro_crossmatch_all" => tool_crossmatch_all(args, &ctx).await.map(ToolReply::json),
        "astro_inspect_timeseries" => tool_inspect_timeseries(args, &ctx).map(ToolReply::json),
        "astro_render_triplet" => tool_render_triplet(args, &ctx),
        "astro_run_sandbox_script" => tool_run_sandbox_script(args, &ctx)
            .await
            .map(ToolReply::json),
        "astro_register_detector" => tool_register_detector(args, &ctx).map(ToolReply::json),
        "astro_inspect_fink_object" => tool_inspect_fink_object(args, &ctx).await,
        "astro_scan_mpc_neocp" => tool_scan_mpc_neocp(args, &ctx).await.map(ToolReply::json),
        "astro_mine_cutouts" => tool_mine_cutouts(args, &ctx).await.map(ToolReply::json),
        "astro_morning_digest" => tool_morning_digest(args, &ctx).map(ToolReply::json),
        "astro_inspect_waterfall" => tool_inspect_waterfall(args, &ctx),
        "astro_space_weather" => tool_space_weather(args, &ctx).await.map(ToolReply::json),
        "astro_spacecraft_telemetry" => tool_spacecraft_telemetry(args, &ctx)
            .await
            .map(ToolReply::json),
        "astro_hunt_tess_lightcurve" => tool_hunt_tess_lightcurve(args, &ctx)
            .await
            .map(ToolReply::json),
        "astro_correlate_seismo" => tool_correlate_seismo(args, &ctx).await.map(ToolReply::json),
        "astro_hud_control" => tool_hud_control(args).await.map(ToolReply::json),
        other => Err((-32601, format!("unknown tool: {other}"))),
    }
}

fn tool_poll_candidates(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let requested_limit = args["limit"].as_u64().unwrap_or(10).clamp(1, 50) as usize;
    let dedupe = args["dedupe"].as_bool().unwrap_or(true);
    let filter = CandidateFilter {
        limit: Some(if dedupe { 500 } else { requested_limit }),
        min_surprise: args["min_surprise"].as_f64(),
        domain: args["domain"].as_str().map(|s| s.to_string()),
        source: args["source"].as_str().map(|s| s.to_string()),
    };
    let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
    let raw = store.poll(&filter).map_err(|e| (-32603, e.to_string()))?;
    let mut candidates = if dedupe {
        dedupe_latest_by_source(raw)
    } else {
        raw
    };
    candidates.truncate(requested_limit);

    let mut next_actions = Vec::new();
    if let Some(first) = candidates.first() {
        if let Some(coord) = first.coord {
            next_actions.push(NextAction::new(
                "astro_crossmatch_all",
                json!({ "ra_deg": coord.ra_deg, "dec_deg": coord.dec_deg, "radius_arcsec": 10.0 }),
                format!(
                    "Cross-match top candidate {} against SIMBAD & Gaia DR3",
                    first.source_id
                ),
            ));
        }
    } else {
        next_actions.push(NextAction::new(
            "astro_register_detector",
            json!({ "name": "default_v1", "min_surprise_emit": 0.5 }),
            "Configure or verify Layer 1 detector policy, or ingest candidates via `apex-astro triage-demo` / `apex-astro scan`",
        ));
    }

    let env = AuxResponse::ok(
        format!(
            "Returned {} candidate(s) from local triage queue",
            candidates.len()
        ),
        json!({ "count": candidates.len(), "candidates": candidates }),
        next_actions,
    );
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_crossmatch_all(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let ra = args["ra_deg"]
        .as_f64()
        .ok_or_else(|| (-32602, "ra_deg (number) is required".to_string()))?;
    let dec = args["dec_deg"]
        .as_f64()
        .ok_or_else(|| (-32602, "dec_deg (number) is required".to_string()))?;
    let radius = args["radius_arcsec"].as_f64().unwrap_or(10.0);
    let coord = SkyCoord::new(ra, dec).map_err(|e| (-32602, e.to_string()))?;

    let mut report = crossmatch_all(&ctx.http, coord, radius).await;
    let mut next_actions = Vec::new();
    match report.verdict {
        NoveltyVerdict::UnmatchedHighNovelty => {
            next_actions.push(NextAction::new(
                "astro_scan_mpc_neocp",
                json!({ "limit": 10 }),
                "Unmatched in SIMBAD/Gaia DR3 — check MPC NEOCP for moving solar system objects.",
            ));
        }
        NoveltyVerdict::HostGalaxyCandidate => {
            next_actions.push(NextAction::new(
                "astro_poll_candidates",
                json!({ "limit": 5, "domain": "optical_transient" }),
                "Candidate sits near a cataloged host galaxy (strong extragalactic transient / supernova signature) — inspect its VLM triplet.",
            ));
        }
        NoveltyVerdict::PossibleHostOrBlend | NoveltyVerdict::KnownCatalogObject => {
            next_actions.push(NextAction::new(
                "astro_poll_candidates",
                json!({ "limit": 5, "min_surprise": 0.6 }),
                "Review next highest-surprise candidate in the triage queue.",
            ));
        }
        NoveltyVerdict::InconclusiveUpstreamBlocked => {}
    }

    let taurid = assess_taurid_swarm(coord, astro_core::Epoch::now());
    let include_taurid_in_summary = matches!(
        report.verdict,
        NoveltyVerdict::UnmatchedHighNovelty | NoveltyVerdict::InconclusiveUpstreamBlocked
    ) || (taurid.in_season_window && taurid.near_taurid_radiant);

    let summary = if include_taurid_in_summary {
        format!(
            "Crossmatch at {} (r={:.1}\"): {:?} ({} match(es) across {}/{} catalogs; {})",
            coord.to_sexagesimal(),
            report.radius_arcsec,
            report.verdict,
            report.matches.len(),
            report.catalogs_succeeded.len(),
            report.catalogs_queried.len(),
            taurid.note
        )
    } else {
        format!(
            "Crossmatch at {} (r={:.1}\"): {:?} ({} match(es) across {}/{} catalogs)",
            coord.to_sexagesimal(),
            report.radius_arcsec,
            report.verdict,
            report.matches.len(),
            report.catalogs_succeeded.len(),
            report.catalogs_queried.len(),
        )
    };

    // Lift diagnostics strictly to top-level AuxResponse.diagnostics (no duplication in data).
    let diags = std::mem::take(&mut report.diagnostics);
    let data = json!({
        "query_coord": report.query_coord,
        "radius_arcsec": report.radius_arcsec,
        "catalogs_queried": report.catalogs_queried,
        "catalogs_succeeded": report.catalogs_succeeded,
        "verdict": report.verdict,
        "matches": report.matches,
        "taurid_assessment": taurid,
    });

    let env = if diags.is_empty() {
        AuxResponse::ok(summary, data, next_actions)
    } else if !report.catalogs_succeeded.is_empty() {
        AuxResponse::partial(summary, data, diags, next_actions)
    } else {
        let first_diag = diags.into_iter().next().unwrap_or(HonestDiagnostic {
            upstream: "crossmatch_all".into(),
            http_status: None,
            root_cause: "all upstream catalogs unreachable".into(),
            retry_after_secs: Some(30),
            fallback_hint: None,
        });
        AuxResponse::blocked(summary, data, first_diag, next_actions)
    };
    Ok(serde_json::to_value(env).unwrap_or_default())
}

fn tool_inspect_timeseries(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let ts: Vec<f64> = args["timestamps"]
        .as_array()
        .ok_or_else(|| (-32602, "timestamps (number[]) is required".to_string()))?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let vals: Vec<f64> = args["values"]
        .as_array()
        .ok_or_else(|| (-32602, "values (number[]) is required".to_string()))?
        .iter()
        .filter_map(Value::as_f64)
        .collect();
    let series = TimeSeries::new(ts, vals).map_err(|e| (-32602, e.to_string()))?;

    let policy = args["policy_name"]
        .as_str()
        .and_then(|name| PolicyStore::new(ctx.policies_dir()).load(name).ok())
        .unwrap_or_default();

    let result = score_timeseries(&series, &policy);
    let summary = format!(
        "Inspected {} cadences: {} single-transit dip(s), surprise={:.3}, SNR={:.2}",
        result.n_points,
        result.single_transit_dips.len(),
        result.score.surprise,
        result.score.snr
    );
    let mut next_actions = Vec::new();
    if !result.single_transit_dips.is_empty() {
        next_actions.push(NextAction::new(
            "astro_run_sandbox_script",
            json!({ "script": "# Detrend with lightkurve PLD and verify centroid shift during dip" }),
            "Single-transit dip detected — check centroid offset to rule out background eclipsing binary.",
        ));
    }
    let env = AuxResponse::ok(summary, result, next_actions);
    Ok(serde_json::to_value(env).unwrap_or_default())
}

fn tool_render_triplet(args: &Value, ctx: &AstroMcpContext) -> Result<ToolReply, (i32, String)> {
    let sci_path = args["science_fits"]
        .as_str()
        .ok_or_else(|| (-32602, "science_fits (path) is required".to_string()))?;
    let ref_path = args["reference_fits"]
        .as_str()
        .ok_or_else(|| (-32602, "reference_fits (path) is required".to_string()))?;
    let inline_image = args["inline_image"].as_bool().unwrap_or(false);

    let sci = read_fits_2d(sci_path).map_err(|e| (-32602, e.to_string()))?;
    let reference = read_fits_2d(ref_path).map_err(|e| (-32602, e.to_string()))?;
    let diff_fits = match args["difference_fits"].as_str() {
        Some(p) => Some(read_fits_2d(p).map_err(|e| (-32602, e.to_string()))?),
        None => None,
    };

    let mut opts = TripletOptions::default();
    if let Some(sz) = args["panel_size"].as_u64() {
        opts.panel_size = (sz as u32).clamp(64, 512);
    }

    let raw_name = args["output_name"].as_str().unwrap_or("triplet.png");
    let safe_name: String = raw_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-' || *c == '.')
        .collect();
    let filename = if safe_name.ends_with(".png") {
        safe_name
    } else {
        format!("{safe_name}.png")
    };
    let out_path = ctx.artifacts_dir().join(filename);

    let meta = render_triplet_png(
        &sci.image,
        &reference.image,
        diff_fits.as_ref().map(|d| &d.image),
        &out_path,
        &opts,
    )
    .map_err(|e| (-32603, e.to_string()))?;

    let triage = match &diff_fits {
        Some(d) => score_difference_cutout(&d.image, &TriagePolicy::default(), Some(8))
            .map_err(|e| (-32603, e.to_string()))?,
        None => score_cutout_pair(&sci.image, &reference.image, &TriagePolicy::default())
            .map_err(|e| (-32603, e.to_string()))?,
    };

    let mut next_actions = Vec::new();
    if let Some(coord) = sci.header.center_coord {
        next_actions.push(NextAction::new(
            "astro_crossmatch_all",
            json!({ "ra_deg": coord.ra_deg, "dec_deg": coord.dec_deg, "radius_arcsec": 10.0 }),
            "Cross-match WCS center of Science FITS against SIMBAD & Gaia DR3.",
        ));
    }

    let img_path = if inline_image {
        Some(meta.path.clone())
    } else {
        None
    };
    let summary = format!(
        "Rendered [Science | Reference | Difference] triplet to {} (peak SNR={:.2}, cosmic_ray={})",
        meta.path, triage.peak_snr, triage.likely_cosmic_ray
    );
    let env = AuxResponse::ok(
        summary,
        json!({ "triplet": meta, "triage": triage }),
        next_actions,
    );
    Ok(ToolReply::with_inline_image(
        serde_json::to_value(env).unwrap_or_default(),
        img_path,
    ))
}

async fn tool_run_sandbox_script(
    args: &Value,
    ctx: &AstroMcpContext,
) -> Result<Value, (i32, String)> {
    let script = if let Some(template_name) = args["template"].as_str() {
        match template_name {
            "tess_pld_single_transit" => {
                let t_args = args
                    .get("template_args")
                    .cloned()
                    .unwrap_or_else(|| json!({}));
                let req: TessPldRequest = serde_json::from_value(t_args).map_err(|e| {
                    (
                        -32602,
                        format!(
                            "invalid template_args for 'tess_pld_single_transit' (requires at least {{ \"target\": \"TIC ...\" }}): {e}"
                        ),
                    )
                })?;
                render_tess_pld_single_transit_script(&req).map_err(|e| (-32602, e.to_string()))?
            }
            other => {
                return Err((
                    -32602,
                    format!(
                        "unknown sandbox template '{other}' (supported: tess_pld_single_transit)"
                    ),
                ))
            }
        }
    } else {
        args["script"]
            .as_str()
            .ok_or_else(|| {
                (
                    -32602,
                    "either 'script' (string) or 'template' ('tess_pld_single_transit') is required"
                        .to_string(),
                )
            })?
            .to_string()
    };

    let mut cfg = SandboxConfig {
        data_dir: Some(ctx.data_dir.clone()),
        ..Default::default()
    };
    if let Some(t) = args["timeout_secs"].as_u64() {
        cfg.timeout_secs = t.clamp(1, 120);
    }

    match run_python_script(&cfg, &script).await {
        Ok(out) => {
            let summary = format!(
                "Sandbox exited with code {} in {}ms",
                out.exit_code, out.duration_ms
            );
            let env = AuxResponse::ok(summary, out, Vec::new());
            Ok(serde_json::to_value(env).unwrap_or_default())
        }
        Err(diag) => {
            let env = AuxResponse::blocked(
                format!("Sandbox execution blocked: {}", diag.root_cause),
                json!({ "python_bin": cfg.python_bin.display().to_string() }),
                diag,
                Vec::new(),
            );
            Ok(serde_json::to_value(env).unwrap_or_default())
        }
    }
}

fn tool_register_detector(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let name = args["name"]
        .as_str()
        .ok_or_else(|| (-32602, "name (string) is required".to_string()))?
        .to_string();
    let defaults = TriagePolicy::default();
    let policy = TriagePolicy {
        name,
        version: args["version"]
            .as_str()
            .unwrap_or(&defaults.version)
            .to_string(),
        min_cutout_snr: args["min_cutout_snr"]
            .as_f64()
            .unwrap_or(defaults.min_cutout_snr),
        max_cosmic_ray_sharpness: args["max_cosmic_ray_sharpness"]
            .as_f64()
            .unwrap_or(defaults.max_cosmic_ray_sharpness),
        min_transit_dip_sigma: args["min_transit_dip_sigma"]
            .as_f64()
            .unwrap_or(defaults.min_transit_dip_sigma),
        min_transit_points: args["min_transit_points"]
            .as_u64()
            .map(|v| v as usize)
            .unwrap_or(defaults.min_transit_points),
        min_surprise_emit: args["min_surprise_emit"]
            .as_f64()
            .unwrap_or(defaults.min_surprise_emit),
        enable_local_onnx: args["enable_local_onnx"]
            .as_bool()
            .unwrap_or(defaults.enable_local_onnx),
    };

    let min_prec = args["min_precision_gate"]
        .as_f64()
        .unwrap_or(0.75)
        .clamp(0.0, 1.0);
    let min_rec = args["min_recall_gate"]
        .as_f64()
        .unwrap_or(0.75)
        .clamp(0.0, 1.0);
    let dry_run = args["dry_run"].as_bool().unwrap_or(false);

    policy.validate().map_err(|e| (-32602, e.to_string()))?;
    let bench = evaluate_policy(&policy, min_prec, min_rec);
    let onnx_active = policy.onnx_active_for_tier(ctx.tier);

    if !bench.passed_gate {
        let diag = HonestDiagnostic {
            upstream: "policy_benchmark_gate".into(),
            http_status: None,
            root_cause: format!(
                "detector policy '{}' failed validation gate: precision={:.3} (min {:.2}), recall={:.3} (min {:.2}), FP={}, FN={}",
                policy.name, bench.precision, min_prec, bench.recall, min_rec, bench.false_positives, bench.false_negatives
            ),
            retry_after_secs: None,
            fallback_hint: Some(
                "Tune min_cutout_snr, max_cosmic_ray_sharpness, or min_transit_points and re-test with dry_run=true."
                    .into(),
            ),
        };
        let env = AuxResponse::blocked(
            format!(
                "Rejected detector policy '{}': failed precision/recall gate (P={:.2}, R={:.2}, F1={:.2})",
                policy.name, bench.precision, bench.recall, bench.f1_score
            ),
            json!({ "policy": policy, "benchmark": bench, "promoted": false }),
            diag,
            Vec::new(),
        );
        return Ok(serde_json::to_value(env).unwrap_or_default());
    }

    let saved_path = if dry_run {
        None
    } else {
        let store = PolicyStore::new(ctx.policies_dir());
        let path = store.save(&policy).map_err(|e| (-32602, e.to_string()))?;
        Some(path.display().to_string())
    };
    let policy_toml = toml::to_string_pretty(&policy).unwrap_or_default();
    let cerebro_handoff = policy_to_cerebro_procedure(
        &policy.name,
        &policy_toml,
        bench.precision,
        bench.recall,
        bench.f1_score,
        "CASTOR",
    );

    let env =
        AuxResponse::ok(
            format!(
            "{} Layer 1 detector policy '{}' (P={:.2}, R={:.2}, F1={:.2}, tier={}, onnx_active={})",
            if dry_run { "Validated (dry-run)" } else { "Promoted" },
            policy.name,
            bench.precision,
            bench.recall,
            bench.f1_score,
            ctx.tier.as_str(),
            onnx_active
        ),
            json!({
                "policy": policy,
                "benchmark": bench,
                "promoted": !dry_run,
                "path": saved_path,
                "tier": ctx.tier.as_str(),
                "onnx_active": onnx_active,
                "cerebro_handoff": cerebro_handoff,
            }),
            vec![NextAction::new(
                "astro_poll_candidates",
                json!({ "min_surprise": policy.min_surprise_emit }),
                "Poll candidates meeting the validated detector policy threshold.",
            )],
        );
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_inspect_fink_object(
    args: &Value,
    ctx: &AstroMcpContext,
) -> Result<ToolReply, (i32, String)> {
    let object_id = args["object_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, "object_id (string) is required".to_string()))?;
    let persist = args["persist"].as_bool().unwrap_or(true);
    let inline_image = args["inline_image"].as_bool().unwrap_or(false);

    let safe_id: String = object_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    if safe_id.is_empty() {
        return Err((-32602, "invalid object_id".to_string()));
    }

    let connector = FinkTransientConnector::new(ctx.http.clone(), "Anomaly");
    let cutout = match connector.fetch_triplet_cutout(object_id).await {
        Ok(c) => c,
        Err(diag) => {
            let env = AuxResponse::blocked(
                format!(
                    "Failed fetching Fink cutouts for {object_id}: {}",
                    diag.root_cause
                ),
                json!({ "object_id": object_id }),
                diag,
                Vec::new(),
            );
            return Ok(ToolReply::json(
                serde_json::to_value(env).unwrap_or_default(),
            ));
        }
    };

    let mut opts = TripletOptions::default();
    if let Some(sz) = args["panel_size"].as_u64() {
        opts.panel_size = (sz as u32).clamp(64, 512);
    }
    let out_path = ctx.artifacts_dir().join(format!("{safe_id}_triplet.png"));
    let meta = render_triplet_png(
        &cutout.science,
        &cutout.reference,
        Some(&cutout.difference),
        &out_path,
        &opts,
    )
    .map_err(|e| (-32603, e.to_string()))?;

    let triage = score_difference_cutout(&cutout.difference, &TriagePolicy::default(), Some(8))
        .map_err(|e| (-32603, e.to_string()))?;

    let coord = cutout.meta.as_ref().and_then(|m| m.coord);
    let epoch = cutout
        .meta
        .as_ref()
        .and_then(|m| m.latest_jd)
        .map(Epoch::from_jd)
        .unwrap_or_else(Epoch::now);

    let summary = format!(
        "Fetched live Fink cutouts for {} ({}x{}), rendered triplet to {} (PSF-diff ROI SNR={:.2}, cosmic_ray={})",
        object_id,
        cutout.science.width,
        cutout.science.height,
        meta.path,
        triage.peak_snr,
        triage.likely_cosmic_ray
    );

    if persist {
        let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
        let mut pkt = CandidatePacket::new(
            object_id.to_string(),
            "rubin_fink",
            DomainTag::OpticalTransient,
            SignalModality::Image2d,
            epoch,
            triage.score.clone(),
            format!(
                "Fink live triplet {} (diff-ROI SNR={:.2}, sharpness={:.2}, cosmic_ray={})",
                object_id, triage.peak_snr, triage.sharpness_ratio, triage.likely_cosmic_ray
            ),
        )
        .with_coord(coord);
        pkt.artifact_paths = vec![meta.path.clone()];
        pkt.metrics = json!({
            "triage_source": "upstream_difference_roi",
            "triage_peak_snr": triage.peak_snr,
            "difference_peak_snr": meta.difference_peak_snr,
            "sharpness_ratio": triage.sharpness_ratio,
            "likely_cosmic_ray": triage.likely_cosmic_ray,
            "object_meta": cutout.meta,
        });
        store.upsert(&pkt).map_err(|e| (-32603, e.to_string()))?;
    }

    let img_path = if inline_image {
        Some(meta.path.clone())
    } else {
        None
    };
    let mut next_actions = Vec::new();
    if let Some(c) = coord {
        next_actions.push(NextAction::new(
            "astro_crossmatch_all",
            json!({ "ra_deg": c.ra_deg, "dec_deg": c.dec_deg, "radius_arcsec": 15.0 }),
            format!("Cross-match {object_id} against SIMBAD, Gaia DR3, and NED (redshift z)."),
        ));
    }
    next_actions.push(NextAction::new(
        "astro_poll_candidates",
        json!({ "source": "rubin_fink", "limit": 5 }),
        "Review persisted Fink transient candidates in the local triage queue.",
    ));
    if !inline_image {
        next_actions.push(NextAction::new(
            "astro_inspect_fink_object",
            json!({ "object_id": object_id, "inline_image": true }),
            "Re-fetch or inspect triplet with inline_image=true for direct visual VLM vetting.",
        ));
    }

    let env = AuxResponse::ok(
        summary,
        json!({
            "object_id": object_id,
            "coord": coord,
            "object_meta": cutout.meta,
            "persisted": persist,
            "triplet": meta,
            "triage": triage,
            "snr_note": "triage.peak_snr scores Fink's upstream PSF-matched Difference stamp inside an r=8px central target ROI using full-stamp robust MAD sigma (preventing edge field-star residuals from hijacking the transient)."
        }),
        next_actions,
    );
    Ok(ToolReply::with_inline_image(
        serde_json::to_value(env).unwrap_or_default(),
        img_path,
    ))
}

async fn tool_scan_mpc_neocp(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let limit = args["limit"].as_u64().unwrap_or(10).clamp(1, 50) as usize;
    let persist = args["persist"].as_bool().unwrap_or(true);
    let connector = MpcNeocpConnector::new(ctx.http.clone());

    let entries = match connector.fetch_entries().await {
        Ok(e) => e,
        Err(diag) => {
            let env = AuxResponse::blocked(
                format!("MPC NEOCP unreachable: {}", diag.root_cause),
                json!({ "count": 0 }),
                diag,
                Vec::new(),
            );
            return Ok(serde_json::to_value(env).unwrap_or_default());
        }
    };
    let total_live = entries.len();
    let taurid_hits = entries
        .iter()
        .filter(|e| e.taurid_assessment.in_season_window && e.taurid_assessment.near_taurid_radiant)
        .count();

    // Score and rank ALL live entries by surprise DESC BEFORE persisting & slicing.
    let all_ranked = MpcNeocpConnector::entries_to_candidates(entries, usize::MAX);
    let persisted_count = if persist {
        let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
        for c in &all_ranked {
            store.upsert(c).map_err(|e| (-32603, e.to_string()))?;
        }
        all_ranked.len()
    } else {
        0
    };
    let candidates: Vec<CandidatePacket> = all_ranked.into_iter().take(limit).collect();

    let summary = format!(
        "Scanned live MPC NEOCP ({total_live} active unconfirmed NEOs, {taurid_hits} Taurid-corridor aligned); persisted {persisted_count}, returned top {} by surprise",
        candidates.len()
    );
    let env = AuxResponse::ok(
        summary,
        json!({
            "total_live_neocp": total_live,
            "taurid_aligned_count": taurid_hits,
            "persisted": persist,
            "persisted_count": persisted_count,
            "candidates": candidates,
        }),
        vec![NextAction::new(
            "astro_poll_candidates",
            json!({ "domain": "taurid_swarm", "limit": 10 }),
            "Inspect Taurid-stream aligned NEO candidates.",
        )],
    );
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_mine_cutouts(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let raw_targets = args["targets"].as_array().ok_or_else(|| {
        (
            -32602,
            "targets (array of {id?, ra_deg, dec_deg}) is required".to_string(),
        )
    })?;
    if raw_targets.is_empty() {
        return Err((-32602, "targets array must not be empty".to_string()));
    }

    let mut targets = Vec::with_capacity(raw_targets.len().min(32));
    for (idx, item) in raw_targets.iter().take(32).enumerate() {
        let ra = item["ra_deg"]
            .as_f64()
            .ok_or_else(|| (-32602, format!("target[{idx}] missing ra_deg")))?;
        let dec = item["dec_deg"]
            .as_f64()
            .ok_or_else(|| (-32602, format!("target[{idx}] missing dec_deg")))?;
        let coord = SkyCoord::new(ra, dec).map_err(|e| (-32602, e.to_string()))?;
        let label = item["id"]
            .as_str()
            .map(str::to_string)
            .unwrap_or_else(|| format!("DESI-{:02}", idx + 1));
        targets.push((label, coord));
    }

    let size_px = args["size_px"].as_u64().unwrap_or(96).clamp(32, 256) as u32;
    let render_top = args["render_top"].as_u64().unwrap_or(3).min(10) as usize;
    let persist = args["persist"].as_bool().unwrap_or(true);
    let survey = ArchivalCutoutSurvey::parse_str(args["survey"].as_str().unwrap_or("auto"))
        .map_err(|e| (-32602, e.to_string()))?;

    let (fetched, diagnostics) =
        fetch_archival_fits_batch(&ctx.http, &targets, size_px, 0.262, survey).await;
    if fetched.is_empty() {
        let first = diagnostics.first().cloned().unwrap_or(HonestDiagnostic {
            upstream: "archival_cutout_miner".into(),
            http_status: None,
            root_cause: "no archival cutouts could be fetched from DESI Legacy or Pan-STARRS PS1"
                .into(),
            retry_after_secs: Some(30),
            fallback_hint: None,
        });
        let env = AuxResponse::blocked(
            "Archival cutout mining blocked: no cutouts fetched",
            json!({ "requested": targets.len(), "fetched": 0, "survey": survey.as_str() }),
            first,
            Vec::new(),
        );
        return Ok(serde_json::to_value(env).unwrap_or_default());
    }

    let survey_by_id: std::collections::BTreeMap<String, String> = fetched
        .iter()
        .map(|f| (f.label.clone(), f.survey.clone()))
        .collect();

    let samples: Vec<CutoutSample> = fetched
        .iter()
        .map(|item| CutoutSample {
            id: item.label.clone(),
            coord: Some(item.coord),
            image: item.fits.image.clone(),
        })
        .collect();

    let onnx_cfg = OnnxModelConfig::default_clip_path(&ctx.data_dir);
    let (embedder, selection) = resolve_cutout_embedder(ctx.tier, Some(&onnx_cfg));
    let miner = CutoutAnomalyMiner::new(embedder.as_ref());
    let ranked = miner
        .mine_batch(&samples)
        .map_err(|e| (-32603, e.to_string()))?;

    let mut rendered_paths = Vec::new();
    let store = if persist {
        Some(CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?)
    } else {
        None
    };

    for (idx, item) in ranked.iter().enumerate() {
        let mut artifact_paths = Vec::new();
        if idx < render_top {
            if let Some(sample) = samples.iter().find(|s| s.id == item.id) {
                let safe: String = item
                    .id
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                    .collect();
                let out_path = ctx.artifacts_dir().join(format!("{safe}_cutout.png"));
                if let Ok(meta) =
                    render_cutout_png(&sample.image, &out_path, &TripletOptions::default())
                {
                    rendered_paths.push(meta.path.clone());
                    artifact_paths.push(meta.path);
                }
            }
        }
        if let Some(st) = &store {
            let src_survey = survey_by_id
                .get(&item.id)
                .map(String::as_str)
                .unwrap_or("desi_dr10");
            let source_key = if src_survey == "panstarrs_ps1" {
                "panstarrs_ps1_miner"
            } else {
                "desi_legacy_miner"
            };
            let survey_tag = if src_survey == "panstarrs_ps1" {
                "PS1"
            } else {
                "DESI"
            };
            let mut pkt = CandidatePacket::new(
                item.id.clone(),
                source_key,
                DomainTag::ArchivalCutoutAnomaly,
                SignalModality::Image2d,
                Epoch::now(),
                item.score.clone(),
                format!(
                    "{survey_tag} cutout {} (A={:.2}, G={:.2}, e={:.2}, dist={:.3}, flags={:?})",
                    item.id,
                    item.morphology.asymmetry,
                    item.morphology.gini,
                    item.morphology.ellipticity,
                    item.cosine_distance_to_centroid,
                    item.score.flags
                ),
            )
            .with_coord(item.coord);
            pkt.artifact_paths = artifact_paths;
            let mut metrics_val = serde_json::to_value(&item.morphology).unwrap_or_default();
            if let Some(obj) = metrics_val.as_object_mut() {
                obj.insert("survey".to_string(), Value::String(src_survey.to_string()));
            }
            pkt.metrics = metrics_val;
            st.upsert(&pkt).map_err(|e| (-32603, e.to_string()))?;
        }
    }

    let mut next_actions = Vec::new();
    if let Some(top) = ranked.first() {
        if let Some(coord) = top.coord {
            next_actions.push(NextAction::new(
                "astro_crossmatch_all",
                json!({ "ra_deg": coord.ra_deg, "dec_deg": coord.dec_deg, "radius_arcsec": 15.0 }),
                format!(
                    "Cross-match top archival morphology outlier {} against SIMBAD, Gaia DR3, and NED.",
                    top.id
                ),
            ));
        }
    }

    let summary = format!(
        "Mined {}/{} archival cutouts (survey={}) via '{}' (top outlier: {}, surprise={:.3})",
        fetched.len(),
        targets.len(),
        survey.as_str(),
        selection.active_backend,
        ranked.first().map(|r| r.id.as_str()).unwrap_or("none"),
        ranked.first().map(|r| r.score.surprise).unwrap_or(0.0)
    );
    let data = json!({
        "survey": survey.as_str(),
        "survey_provenance": survey_by_id,
        "embedder": selection,
        "mined": ranked,
        "rendered_artifacts": rendered_paths,
        "persisted": persist,
    });
    let env = if diagnostics.is_empty() {
        AuxResponse::ok(summary, data, next_actions)
    } else {
        AuxResponse::partial(summary, data, diagnostics, next_actions)
    };
    Ok(serde_json::to_value(env).unwrap_or_default())
}

fn tool_morning_digest(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let min_surprise = args["min_surprise"].as_f64().unwrap_or(0.45);
    let per_domain_limit = args["per_domain_limit"].as_u64().unwrap_or(5).clamp(1, 20) as usize;
    let save = args["save"].as_bool().unwrap_or(true);
    let include_raw = args["include_raw"].as_bool().unwrap_or(false);

    let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
    let cands = store
        .poll(&CandidateFilter {
            limit: Some(500),
            min_surprise: Some(min_surprise),
            domain: None,
            source: None,
        })
        .map_err(|e| (-32603, e.to_string()))?;

    let mut report = build_morning_digest(cands.clone(), min_surprise, per_domain_limit);
    let mut jsonl_path = None;
    if save {
        let day = chrono::Utc::now().format("%Y-%m-%d").to_string();
        let digest_dir = ctx.data_dir.join("digests");
        std::fs::create_dir_all(&digest_dir).map_err(|e| (-32603, e.to_string()))?;
        let md_path = digest_dir.join(format!("digest-{day}.md"));
        std::fs::write(&md_path, &report.markdown).map_err(|e| (-32603, e.to_string()))?;
        report.saved_path = Some(md_path.display().to_string());

        let export_path = ctx
            .data_dir
            .join("exports")
            .join(format!("candidates-{day}.jsonl"));
        if export_candidates_jsonl(&cands, &export_path).is_ok() {
            jsonl_path = Some(export_path.display().to_string());
        }
    }

    let summary = format!(
        "Morning Discovery Digest generated: {} candidate(s) across {} domain section(s)",
        report.total_candidates,
        report.sections.len()
    );
    let data = if include_raw {
        json!({ "digest": report, "jsonl_export": jsonl_path })
    } else {
        let compact_sections: Vec<Value> = report
            .sections
            .iter()
            .map(|sec| {
                let top: Vec<Value> = sec
                    .top_candidates
                    .iter()
                    .map(|c| {
                        json!({
                            "source_id": c.source_id,
                            "surprise": c.score.surprise,
                            "snr": c.score.snr,
                            "coord": c.coord,
                            "artifact": c.artifact_paths.first(),
                        })
                    })
                    .collect();
                json!({
                    "domain": sec.domain,
                    "label": sec.label,
                    "count": sec.count,
                    "top": top,
                })
            })
            .collect();
        json!({
            "generated_at": report.generated_at,
            "total_candidates": report.total_candidates,
            "min_surprise": report.min_surprise,
            "saved_path": report.saved_path,
            "jsonl_export": jsonl_path,
            "sections": compact_sections,
            "markdown": report.markdown,
        })
    };
    let env = AuxResponse::ok(summary, data, Vec::new());
    Ok(serde_json::to_value(env).unwrap_or_default())
}

fn tool_inspect_waterfall(args: &Value, ctx: &AstroMcpContext) -> Result<ToolReply, (i32, String)> {
    let rows = args["power_db"].as_array().ok_or_else(|| {
        (
            -32602,
            "power_db (2D number array [n_time][n_freq]) is required".into(),
        )
    })?;
    let inline_image = args["inline_image"].as_bool().unwrap_or(false);
    let n_time = rows.len();
    if n_time < 4 {
        return Err((-32602, "power_db must have at least 4 time rows".into()));
    }
    let n_freq = rows[0].as_array().map(Vec::len).unwrap_or(0);
    if n_freq < 4 {
        return Err((
            -32602,
            "power_db must have at least 4 frequency bins".into(),
        ));
    }
    let mut flat = Vec::with_capacity(n_time * n_freq);
    for r in rows {
        let cols = r
            .as_array()
            .ok_or_else(|| (-32602, "each row in power_db must be an array".into()))?;
        if cols.len() != n_freq {
            return Err((-32602, "inconsistent row width in power_db".into()));
        }
        for c in cols {
            flat.push(c.as_f64().unwrap_or(f64::NAN));
        }
    }

    let freq_start = args["freq_start_mhz"].as_f64().unwrap_or(143.0);
    let freq_step = args["freq_step_mhz"].as_f64().unwrap_or(0.005);
    let time_step = args["time_step_secs"].as_f64().unwrap_or(0.25);
    let spec = Spectrogram::new(n_time, n_freq, freq_start, freq_step, time_step, flat)
        .map_err(|e| (-32602, e.to_string()))?;

    let triage =
        score_waterfall(&spec, &TriagePolicy::default()).map_err(|e| (-32603, e.to_string()))?;

    let raw_name = args["output_name"].as_str().unwrap_or("waterfall.png");
    let safe: String = raw_name
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-' || *c == '.')
        .collect();
    let filename = if safe.ends_with(".png") {
        safe
    } else {
        format!("{safe}.png")
    };
    let out_path = ctx.artifacts_dir().join(filename);
    let png =
        render_waterfall_png(&spec, &out_path, 512, 320).map_err(|e| (-32603, e.to_string()))?;

    let mut next_actions = Vec::new();
    if triage.peak_snr >= 5.0 {
        if (142.5..=144.0).contains(&triage.peak_freq_mhz) {
            next_actions.push(NextAction::new(
                "astro_scan_mpc_neocp",
                json!({ "limit": 10 }),
                "Strong 143 MHz GRAVES-band meteor-scatter ping — check active Taurid/NEO swarm activity.",
            ));
        }
        if !inline_image {
            next_actions.push(NextAction::new(
                "astro_inspect_waterfall",
                json!({ "inline_image": true }),
                "Re-run with inline_image=true to visually inspect the rendered spectrogram PNG.",
            ));
        }
    }

    let img_path = if inline_image {
        Some(png.path.clone())
    } else {
        None
    };
    let summary = format!(
        "Inspected {}x{} waterfall: peak {:.2}σ at {:.4} MHz (t={:.2}s), {} RFI ch suppressed, surprise={:.3}",
        n_time,
        n_freq,
        triage.peak_snr,
        triage.peak_freq_mhz,
        triage.peak_time_sec,
        triage.persistent_rfi_channels,
        triage.score.surprise
    );
    let env = AuxResponse::ok(
        summary,
        json!({ "waterfall": png, "triage": triage }),
        next_actions,
    );
    Ok(ToolReply::with_inline_image(
        serde_json::to_value(env).unwrap_or_default(),
        img_path,
    ))
}

async fn tool_space_weather(args: &Value, ctx: &AstroMcpContext) -> Result<Value, (i32, String)> {
    let station = args["station"].as_str().unwrap_or("ABK");
    let persist = args["persist"].as_bool().unwrap_or(true);

    let connector = SpaceWeatherConnector::new(ctx.http.clone());
    let mut report = connector
        .fetch_nowcast(station)
        .await
        .map_err(|e| (-32602, e.to_string()))?;

    if report.feeds_succeeded.is_empty() {
        let first = report
            .diagnostics
            .first()
            .cloned()
            .unwrap_or(HonestDiagnostic {
                upstream: "space_weather".into(),
                http_status: None,
                root_cause: "all Space Weather & INTERMAGNET feeds unreachable".into(),
                retry_after_secs: Some(30),
                fallback_hint: None,
            });
        let env = AuxResponse::blocked(
            "Space Weather nowcast blocked: all upstream feeds unreachable",
            json!({ "station": station }),
            first,
            Vec::new(),
        );
        return Ok(serde_json::to_value(env).unwrap_or_default());
    }

    if persist {
        let pkt = SpaceWeatherConnector::to_candidate_packet(&report);
        let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
        store.upsert(&pkt).map_err(|e| (-32603, e.to_string()))?;
    }

    let bz_txt = report
        .latest_mag
        .as_ref()
        .map(|m| format!("Bz={:+.1}nT", m.bz_gsm_nt))
        .unwrap_or_else(|| "Bz=n/a".into());
    let v_txt = report
        .latest_plasma
        .as_ref()
        .map(|p| format!("V={:.0}km/s", p.speed_kms))
        .unwrap_or_else(|| "V=n/a".into());
    let mag_txt = report
        .magnetometer
        .as_ref()
        .map(|m| {
            format!(
                "{}: max|dB/dt|={:.1}nT/min (ΔH={:+.0}nT)",
                m.station, m.max_abs_db_dt_60m_nt_min, m.delta_h_nt
            )
        })
        .unwrap_or_else(|| "ground_mag=n/a".into());

    let summary = format!(
        "Space Weather [{}]: {} · {} · {} ({} feeds ok, kiosk_alert={})",
        report.alert_level.as_str(),
        bz_txt,
        v_txt,
        mag_txt,
        report.feeds_succeeded.len(),
        report.kiosk_alert_recommended
    );

    let diags = std::mem::take(&mut report.diagnostics);
    let next_actions = vec![NextAction::new(
        "astro_morning_digest",
        json!({ "min_surprise": 0.35, "save": true }),
        "Refresh Morning Discovery Digest with latest space weather nowcast.",
    )];
    let env = if diags.is_empty() {
        AuxResponse::ok(summary, report, next_actions)
    } else {
        AuxResponse::partial(summary, report, diags, next_actions)
    };
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_spacecraft_telemetry(
    args: &Value,
    ctx: &AstroMcpContext,
) -> Result<Value, (i32, String)> {
    let include_dsn = args["include_dsn"].as_bool().unwrap_or(true);
    let include_satnogs = args["include_satnogs"].as_bool().unwrap_or(true);
    let norad_id = args["norad_id"].as_u64();
    let satnogs_limit = args["satnogs_limit"].as_u64().unwrap_or(5).clamp(1, 25) as usize;
    let persist = args["persist"].as_bool().unwrap_or(true);

    if !include_dsn && !include_satnogs {
        return Err((
            -32602,
            "at least one of include_dsn or include_satnogs must be true".into(),
        ));
    }

    let connector = SpacecraftTelemetryConnector::new(ctx.http.clone());
    let mut report = connector
        .fetch_report(include_dsn, include_satnogs, norad_id, satnogs_limit)
        .await;

    if report.feeds_succeeded.is_empty() {
        let first = report
            .diagnostics
            .first()
            .cloned()
            .unwrap_or(HonestDiagnostic {
                upstream: "spacecraft_telemetry".into(),
                http_status: None,
                root_cause: "NASA DSN and SatNOGS feeds unreachable".into(),
                retry_after_secs: Some(30),
                fallback_hint: None,
            });
        let env = AuxResponse::blocked(
            "Spacecraft telemetry blocked: all requested feeds unreachable",
            json!({ "include_dsn": include_dsn, "include_satnogs": include_satnogs }),
            first,
            Vec::new(),
        );
        return Ok(serde_json::to_value(env).unwrap_or_default());
    }

    let mut persisted_count = 0usize;
    if persist {
        let pkts = SpacecraftTelemetryConnector::to_candidate_packets(&report);
        let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
        for pkt in &pkts {
            store.upsert(pkt).map_err(|e| (-32603, e.to_string()))?;
            persisted_count += 1;
        }
    }

    let dsn_links = report
        .dsn
        .as_ref()
        .map(|d| d.active_links.len())
        .unwrap_or(0);
    let sat_count = report.satnogs.len();
    let summary = format!(
        "Spacecraft telemetry: {} active NASA DSN link(s), {} SatNOGS obs ({} persisted)",
        dsn_links, sat_count, persisted_count
    );

    let diags = std::mem::take(&mut report.diagnostics);
    let data = json!({
        "generated_at_utc": report.generated_at_utc,
        "feeds_succeeded": report.feeds_succeeded,
        "persisted_count": persisted_count,
        "dsn": report.dsn,
        "satnogs": report.satnogs,
    });
    let next_actions = vec![NextAction::new(
        "astro_poll_candidates",
        json!({ "domain": "spacecraft_telemetry", "limit": 10 }),
        "Review persisted DSN / SatNOGS telemetry candidates in local queue.",
    )];
    let env = if diags.is_empty() {
        AuxResponse::ok(summary, data, next_actions)
    } else {
        AuxResponse::partial(summary, data, diags, next_actions)
    };
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_hunt_tess_lightcurve(
    args: &Value,
    ctx: &AstroMcpContext,
) -> Result<Value, (i32, String)> {
    let tic_id = args["tic_id"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, "tic_id (string) is required".to_string()))?;
    let sector = args["sector"].as_u64().map(|v| v as u32);
    let bin_minutes = args["bin_minutes"].as_f64().unwrap_or(15.0);
    let persist = args["persist"].as_bool().unwrap_or(true);

    let policy = args["policy_name"]
        .as_str()
        .and_then(|name| PolicyStore::new(ctx.policies_dir()).load(name).ok())
        .unwrap_or_default();

    let connector = MastTessConnector::new(ctx.http.clone());
    let (product, raw_lc) = match connector.fetch_tess_lightcurve(tic_id, sector).await {
        Ok(res) => res,
        Err(diag) => {
            let env = AuxResponse::blocked(
                format!(
                    "Failed fetching MAST TESS light curve for {tic_id}: {}",
                    diag.root_cause
                ),
                json!({ "tic_id": tic_id, "sector": sector }),
                diag,
                Vec::new(),
            );
            return Ok(serde_json::to_value(env).unwrap_or_default());
        }
    };

    let n_raw_cadences = raw_lc.timestamps.len();
    let series = if bin_minutes.is_finite() && bin_minutes > 0.0 {
        bin_timeseries(&raw_lc, bin_minutes).map_err(|e| (-32603, e.to_string()))?
    } else {
        raw_lc
    };

    let triage = score_timeseries(&series, &policy);
    if persist {
        let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
        let sec_label = product
            .sector
            .map(|s| format!("S{s:02}"))
            .unwrap_or_else(|| "S??".into());
        let mut pkt = CandidatePacket::new(
            format!("{}-{}", product.tic_id.replace(' ', ""), sec_label),
            "mast_tess_fits",
            DomainTag::SingleTransitExoplanet,
            SignalModality::TimeSeries,
            Epoch::now(),
            triage.score.clone(),
            format!(
                "MAST TESS {} ({}, {} raw -> {} pts): {} dip(s), surprise={:.3}, SNR={:.2}",
                product.tic_id,
                sec_label,
                n_raw_cadences,
                triage.n_points,
                triage.single_transit_dips.len(),
                triage.score.surprise,
                triage.score.snr
            ),
        );
        pkt.metrics = json!({
            "product": product,
            "n_raw_cadences": n_raw_cadences,
            "bin_minutes": bin_minutes,
            "dip_count": triage.single_transit_dips.len(),
            "dips": triage.single_transit_dips,
        });
        store.upsert(&pkt).map_err(|e| (-32603, e.to_string()))?;
    }

    let mut next_actions = Vec::new();
    if !triage.single_transit_dips.is_empty() {
        next_actions.push(NextAction::new(
            "astro_run_sandbox_script",
            json!({
                "template": "tess_pld_single_transit",
                "template_args": {
                    "target": product.tic_id,
                    "sector": product.sector,
                    "bin_minutes": if bin_minutes > 0.0 { bin_minutes } else { 15.0 }
                }
            }),
            "Transit dip(s) flagged in pure Rust — run lightkurve PLD centroid-shift vetting to rule out background eclipsing binaries.",
        ));
    }

    let summary = format!(
        "Hunted {} (sector {:?}, {} raw -> {} pts): {} single-transit dip(s), surprise={:.3}, SNR={:.2}",
        product.tic_id,
        product.sector,
        n_raw_cadences,
        triage.n_points,
        triage.single_transit_dips.len(),
        triage.score.surprise,
        triage.score.snr
    );
    let env = AuxResponse::ok(
        summary,
        json!({
            "product": product,
            "n_raw_cadences": n_raw_cadences,
            "bin_minutes": bin_minutes,
            "persisted": persist,
            "triage": triage,
        }),
        next_actions,
    );
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_correlate_seismo(
    args: &Value,
    ctx: &AstroMcpContext,
) -> Result<Value, (i32, String)> {
    let include_events = args["include_events"].as_bool().unwrap_or(true);
    let include_waveform = args["include_waveform"].as_bool().unwrap_or(true);
    let nordic_only = args["nordic_only"].as_bool().unwrap_or(true);
    let min_mag = args["min_magnitude"].as_f64().unwrap_or(2.5);
    let event_limit = args["event_limit"].as_u64().unwrap_or(5).clamp(1, 25) as usize;
    let network = args["network"].as_str().unwrap_or("IU");
    let station = args["station"].as_str().unwrap_or("KONO");
    let location = args["location"].as_str().unwrap_or("00");
    let channel = args["channel"].as_str().unwrap_or("BHZ");
    let start_utc = args["start_utc"].as_str();
    let duration_secs = args["duration_secs"].as_u64().unwrap_or(60).clamp(15, 300);
    let persist = args["persist"].as_bool().unwrap_or(true);

    if !include_events && !include_waveform {
        return Err((
            -32602,
            "at least one of include_events or include_waveform must be true".into(),
        ));
    }

    let connector = FdsnSeismoConnector::new(ctx.http.clone());
    let mut events = Vec::new();
    let mut feeds_succeeded = Vec::new();
    let mut diagnostics = Vec::new();

    let ev_fut = async {
        if include_events {
            Some(
                connector
                    .fetch_events(nordic_only, min_mag, event_limit)
                    .await,
            )
        } else {
            None
        }
    };
    let wf_fut = async {
        if include_waveform {
            Some(
                connector
                    .fetch_and_score_waveform(
                        network,
                        station,
                        location,
                        channel,
                        start_utc,
                        duration_secs,
                    )
                    .await,
            )
        } else {
            None
        }
    };

    let (ev_out, wf_out) = tokio::join!(ev_fut, wf_fut);
    if let Some((evs, ok_feeds, diags)) = ev_out {
        events = evs;
        feeds_succeeded.extend(ok_feeds);
        diagnostics.extend(diags);
    }
    let waveform = match wf_out {
        Some(Ok(w)) => {
            feeds_succeeded.push(format!("FDSN_MINISEED_{}.{}", w.network, w.station));
            Some(w)
        }
        Some(Err(d)) => {
            diagnostics.push(d);
            None
        }
        None => None,
    };

    if feeds_succeeded.is_empty() {
        let first = diagnostics.first().cloned().unwrap_or(HonestDiagnostic {
            upstream: "fdsn_seismo".into(),
            http_status: None,
            root_cause: "all FDSN seismology endpoints unreachable".into(),
            retry_after_secs: Some(30),
            fallback_hint: None,
        });
        let env = AuxResponse::blocked(
            "FDSN seismology query blocked: all endpoints unreachable",
            json!({ "station": format!("{network}.{station}.{location}.{channel}") }),
            first,
            Vec::new(),
        );
        return Ok(serde_json::to_value(env).unwrap_or_default());
    }

    if persist {
        if let Some(w) = &waveform {
            let pkt = FdsnSeismoConnector::waveform_to_candidate(w);
            let store = CandidateStore::open(ctx.db_path()).map_err(|e| (-32603, e.to_string()))?;
            store.upsert(&pkt).map_err(|e| (-32603, e.to_string()))?;
        }
    }

    let report = SeismoReport {
        generated_at_utc: chrono::Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
        region: if nordic_only {
            "Nordic/Fennoscandia".into()
        } else {
            "Global".into()
        },
        events,
        waveform,
        feeds_succeeded,
        diagnostics: Vec::new(),
    };

    let wf_note = report
        .waveform
        .as_ref()
        .map(|w| {
            format!(
                "{}.{}.{} ({} samples @ {:.0}Hz, peak={:.1}σ, STA/LTA={:.2}, shockwave={})",
                w.network,
                w.station,
                w.channel,
                w.n_samples,
                w.sample_rate_hz,
                w.peak_sigma,
                w.max_sta_lta_ratio,
                w.shockwave_detected
            )
        })
        .unwrap_or_else(|| "no waveform".into());
    let summary = format!(
        "FDSN Seismo ({}): {} event(s) | {}",
        report.region,
        report.events.len(),
        wf_note
    );

    let next_actions = vec![NextAction::new(
        "astro_poll_candidates",
        json!({ "domain": "terrestrial_sensor", "limit": 10 }),
        "Review persisted FDSN seismic/infrasound waveform candidates.",
    )];
    let env = if diagnostics.is_empty() {
        AuxResponse::ok(summary, report, next_actions)
    } else {
        AuxResponse::partial(summary, report, diagnostics, next_actions)
    };
    Ok(serde_json::to_value(env).unwrap_or_default())
}

async fn tool_hud_control(args: &Value) -> Result<Value, (i32, String)> {
    let action = args["action"]
        .as_str()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| (-32602, "action (string) is required".to_string()))?;
    let port = args["port"]
        .as_u64()
        .map(|p| p.clamp(1024, 65535) as u16)
        .or_else(|| {
            std::env::var("ASTRO_HUD_PORT")
                .ok()
                .and_then(|s| s.parse::<u16>().ok())
        })
        .unwrap_or(7420);

    // Strictly loopback-only client; never relaxes AstroHttpClient's external HTTPS allowlist.
    let client = reqwest::Client::builder()
        .timeout(std::time::Duration::from_secs(5))
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .map_err(|e| (-32603, e.to_string()))?;

    let offline_diag = |cause: String| HonestDiagnostic {
        upstream: format!("astro_hud_loopback_127.0.0.1:{port}"),
        http_status: None,
        root_cause: cause,
        retry_after_secs: Some(3),
        fallback_hint: Some(
            "Launch the native GPU HUD with `astro-hud` (or `astro-hud --compact`) and retry."
                .into(),
        ),
    };

    if action == "get_state" {
        let url = format!("http://127.0.0.1:{port}/state");
        match client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                let state: Value = resp.json().await.unwrap_or_default();
                let env = AuxResponse::ok(
                    format!("Fetched live astro-hud state from 127.0.0.1:{port}"),
                    state,
                    Vec::new(),
                );
                return Ok(serde_json::to_value(env).unwrap_or_default());
            }
            Ok(resp) => {
                let status = resp.status().as_u16();
                let diag = HonestDiagnostic {
                    upstream: format!("astro_hud_loopback_127.0.0.1:{port}"),
                    http_status: Some(status),
                    root_cause: format!("astro-hud returned HTTP {status}"),
                    retry_after_secs: None,
                    fallback_hint: None,
                };
                let env = AuxResponse::blocked(
                    format!("astro-hud bridge returned HTTP {status}"),
                    json!({ "port": port }),
                    diag,
                    Vec::new(),
                );
                return Ok(serde_json::to_value(env).unwrap_or_default());
            }
            Err(e) => {
                let env = AuxResponse::blocked(
                    format!("astro-hud not reachable on 127.0.0.1:{port}"),
                    json!({ "port": port, "running": false }),
                    offline_diag(format!("connection failed: {e}")),
                    Vec::new(),
                );
                return Ok(serde_json::to_value(env).unwrap_or_default());
            }
        }
    }

    // Map `action` -> `HudControlCommand` JSON payload with `op = action`
    let mut cmd_map = args.as_object().cloned().unwrap_or_default();
    cmd_map.remove("action");
    cmd_map.remove("port");
    cmd_map.insert("op".to_string(), Value::String(action.to_string()));
    let payload = Value::Object(cmd_map);

    let url = format!("http://127.0.0.1:{port}/command");
    match client.post(&url).json(&payload).send().await {
        Ok(resp) => {
            let status = resp.status();
            let body: Value = resp.json().await.unwrap_or_default();
            if status.is_success() {
                let env = AuxResponse::ok(
                    format!("Dispatched HUD command '{action}' to 127.0.0.1:{port}"),
                    body,
                    vec![NextAction::new(
                        "astro_hud_control",
                        json!({ "action": "get_state", "port": port }),
                        "Read back updated live HUD state and human notes.",
                    )],
                );
                Ok(serde_json::to_value(env).unwrap_or_default())
            } else {
                let diag = HonestDiagnostic {
                    upstream: format!("astro_hud_loopback_127.0.0.1:{port}"),
                    http_status: Some(status.as_u16()),
                    root_cause: body["error"]
                        .as_str()
                        .unwrap_or("HUD command rejected")
                        .to_string(),
                    retry_after_secs: None,
                    fallback_hint: Some(
                        "Verify required arguments for the chosen HUD action.".into(),
                    ),
                };
                let env = AuxResponse::blocked(
                    format!(
                        "astro-hud rejected command '{action}' (HTTP {})",
                        status.as_u16()
                    ),
                    body,
                    diag,
                    Vec::new(),
                );
                Ok(serde_json::to_value(env).unwrap_or_default())
            }
        }
        Err(e) => {
            let env = AuxResponse::blocked(
                format!("astro-hud not reachable on 127.0.0.1:{port}"),
                json!({ "port": port, "running": false }),
                offline_diag(format!("connection failed: {e}")),
                Vec::new(),
            );
            Ok(serde_json::to_value(env).unwrap_or_default())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[tokio::test]
    async fn mcp_handshake_and_timeseries_tool_work() {
        let init = handle_initialize(&json!({"jsonrpc":"2.0","id":2,"method":"initialize"}));
        assert_eq!(init["id"], 2);
        assert_eq!(init["result"]["serverInfo"]["name"], "astro-mcp");

        let ping = handle_ping(&json!({"jsonrpc":"2.0","id":3,"method":"ping"}));
        assert_eq!(ping["id"], 3);
        assert!(ping["result"].is_object());

        let list = tools_list(&json!({"jsonrpc":"2.0","id":4,"method":"tools/list"}));
        assert_eq!(list["result"]["tools"].as_array().unwrap().len(), 16);

        let dir = tempdir().unwrap();
        let ctx = Arc::new(AstroMcpContext::with_data_dir(dir.path().to_path_buf()).unwrap());
        let call = json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "astro_register_detector",
                "arguments": { "name": "tess_single_v1", "min_transit_dip_sigma": 3.5 }
            }
        });
        let resp = dispatch_tool(call, ctx).await;
        assert!(resp["error"].is_null());
        let text = resp["result"]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("tess_single_v1"));
    }

    #[test]
    fn base64_encoder_matches_rfc4648() {
        assert_eq!(encode_base64(b""), "");
        assert_eq!(encode_base64(b"f"), "Zg==");
        assert_eq!(encode_base64(b"fo"), "Zm8=");
        assert_eq!(encode_base64(b"foo"), "Zm9v");
        assert_eq!(encode_base64(b"foobar"), "Zm9vYmFy");
    }

    #[tokio::test]
    async fn waterfall_inline_image_emits_mcp_image_and_vision_sentinel() {
        let dir = tempdir().unwrap();
        let ctx = Arc::new(AstroMcpContext::with_data_dir(dir.path().to_path_buf()).unwrap());
        let mut grid = vec![vec![-100.0_f64; 16]; 16];
        // Persistent RFI carrier + strong meteor ping at 143.05 MHz
        for row in &mut grid {
            row[2] = -70.0;
        }
        grid[8][10] = -40.0;

        let call = json!({
            "jsonrpc": "2.0",
            "id": 9,
            "method": "tools/call",
            "params": {
                "name": "astro_inspect_waterfall",
                "arguments": {
                    "power_db": grid,
                    "freq_start_mhz": 143.0,
                    "freq_step_mhz": 0.005,
                    "inline_image": true
                }
            }
        });
        let resp = dispatch_tool(call, ctx).await;
        assert!(resp["error"].is_null());
        let content = resp["result"]["content"].as_array().unwrap();
        assert_eq!(content.len(), 2);
        assert_eq!(content[0]["type"], "text");
        assert_eq!(content[1]["type"], "image");
        assert_eq!(content[1]["mimeType"], "image/png");
        assert!(!content[1]["data"].as_str().unwrap().is_empty());

        let parsed: Value = serde_json::from_str(content[0]["text"].as_str().unwrap()).unwrap();
        assert!(parsed["vision"]["path"].as_str().unwrap().ends_with(".png"));
        assert!(!parsed["next_actions"].as_array().unwrap().is_empty());
    }
}
