//! `apex-astro` — Standalone CLI & MCP entrypoint for ApexAstro-RS.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use astro_core::fits::encode_fits_f32;
use astro_core::{
    render_triplet_png, AuxResponse, CandidateFilter, CandidatePacket, CandidateStore, DomainTag,
    Epoch, HardwareTier, Image2D, NextAction, SignalModality, SkyCoord, TimeSeries, TripletOptions,
};
use astro_ingest::{
    assess_taurid_swarm, crossmatch_all, parse_lightcurve_csv, AstroHttpClient,
    FinkTransientConnector, IngestSource, MastTessConnector, MpcNeocpConnector,
};
use astro_mcp::{serve_stdio, AstroMcpContext};
use astro_sandbox::{probe_sandbox, SandboxConfig};
use astro_triage::{score_cutout_pair, score_timeseries, TriagePolicy};
use clap::{Parser, Subcommand};
use serde_json::json;

#[derive(Parser)]
#[command(
    name = "apex-astro",
    version,
    about = "Agent-First (AUX) astronomical & scientific anomaly discovery engine"
)]
struct Cli {
    /// Override data directory (defaults to APEX_ASTRO_DATA_DIR or ~/.apex-astro)
    #[arg(long, global = true, env = "APEX_ASTRO_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Emit deterministic AUX JSON output
    #[arg(long, global = true)]
    json: bool,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Show hardware tier, local store counts, and Python sandbox availability
    Status,
    /// Launch the `astro-mcp` Model Context Protocol server over stdio
    Mcp {
        /// Run over stdio (default MCP transport)
        #[arg(long, default_value_t = true)]
        stdio: bool,
    },
    /// Run an offline end-to-end demo: synthetic FITS transient + TESS single-transit -> triage -> SQLite -> PNG triplet
    TriageDemo {
        /// Output directory for generated FITS and triplet PNG artifacts
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Poll ranked anomaly candidates from the local SQLite triage queue
    Poll {
        #[arg(long, default_value_t = 10)]
        limit: usize,
        #[arg(long, default_value_t = 0.0)]
        min_surprise: f64,
        #[arg(long)]
        domain: Option<String>,
    },
    /// Parallel cone-search across SIMBAD and VizieR Gaia DR3
    Crossmatch {
        #[arg(long)]
        ra: f64,
        #[arg(long)]
        dec: f64,
        #[arg(long, default_value_t = 10.0)]
        radius_arcsec: f64,
    },
    /// Ingest live public candidates from Fink broker or MPC NEOCP into the local SQLite queue
    Scan {
        /// Source connector: `fink` (ZTF/Rubin transients) or `mpc` (Minor Planet Center NEOCP + Taurid sentinel)
        #[arg(long, default_value = "fink")]
        source: String,
        /// Alert class for Fink broker (e.g. "Early SN Ia candidate", "Anomaly", "Unknown")
        #[arg(long, default_value = "Early SN Ia candidate")]
        fink_class: String,
        #[arg(long, default_value_t = 10)]
        limit: usize,
    },
    /// Fetch live Science/Template/Difference cutouts for a Fink ZTF objectId, run Layer 1 triage, and render a real VLM triplet PNG
    InspectFink {
        /// ZTF objectId (e.g. ZTF26acibmps)
        #[arg(long)]
        object: String,
        /// Optional output directory for the rendered PNG triplet
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Cone-search the NASA MAST TESS Input Catalog (TIC) around RA/Dec
    Tic {
        #[arg(long)]
        ra: f64,
        #[arg(long)]
        dec: f64,
        #[arg(long, default_value_t = 30.0)]
        radius_arcsec: f64,
        #[arg(long, default_value_t = 5)]
        limit: usize,
    },
    /// Run Layer 1 single-transit & Haar-wavelet triage on a local CSV light curve (time,flux[,flux_err])
    InspectLc {
        #[arg(long)]
        csv: PathBuf,
    },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let cli = Cli::parse();
    let data_dir = cli
        .data_dir
        .unwrap_or_else(astro_core::tier::default_data_dir);

    match cli.command {
        Commands::Status => cmd_status(&data_dir, cli.json).await,
        Commands::Mcp { stdio: _ } => {
            let ctx = Arc::new(AstroMcpContext::with_data_dir(data_dir)?);
            serve_stdio(ctx).await
        }
        Commands::TriageDemo { out_dir } => cmd_triage_demo(&data_dir, out_dir, cli.json),
        Commands::Poll {
            limit,
            min_surprise,
            domain,
        } => cmd_poll(&data_dir, limit, min_surprise, domain, cli.json),
        Commands::Crossmatch {
            ra,
            dec,
            radius_arcsec,
        } => cmd_crossmatch(ra, dec, radius_arcsec, cli.json).await,
        Commands::Scan {
            source,
            fink_class,
            limit,
        } => cmd_scan(&data_dir, &source, &fink_class, limit, cli.json).await,
        Commands::InspectFink { object, out_dir } => {
            cmd_inspect_fink(&data_dir, &object, out_dir, cli.json).await
        }
        Commands::Tic {
            ra,
            dec,
            radius_arcsec,
            limit,
        } => cmd_tic(ra, dec, radius_arcsec, limit, cli.json).await,
        Commands::InspectLc { csv } => cmd_inspect_lc(&csv, cli.json),
    }
}

async fn cmd_status(data_dir: &Path, as_json: bool) -> Result<()> {
    let tier = HardwareTier::from_env();
    let db_path = data_dir.join("candidates.db");
    let candidate_count = if db_path.exists() {
        CandidateStore::open(&db_path)?.count()?
    } else {
        0
    };
    let sb_cfg = SandboxConfig {
        data_dir: Some(data_dir.to_path_buf()),
        ..Default::default()
    };
    let sandbox = probe_sandbox(&sb_cfg).await;

    let payload = json!({
        "tier": tier.as_str(),
        "local_onnx_allowed": tier.allows_local_onnx(),
        "local_vlm_allowed": tier.allows_local_vlm(),
        "data_dir": data_dir.display().to_string(),
        "candidate_count": candidate_count,
        "sandbox": sandbox,
    });

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "ApexAstro-RS ready (tier={}, candidates={}, python={})",
                tier.as_str(),
                candidate_count,
                sandbox.python_available
            ),
            payload,
            vec![NextAction::new(
                "astro_poll_candidates",
                json!({ "limit": 10 }),
                "Inspect ranked candidates in the local triage queue.",
            )],
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!("ApexAstro-RS status");
        println!(
            "  tier            : {} (onnx={}, vlm={})",
            tier.as_str(),
            tier.allows_local_onnx(),
            tier.allows_local_vlm()
        );
        println!("  data_dir        : {}", data_dir.display());
        println!("  candidates      : {candidate_count}");
        println!(
            "  python sandbox  : {} (astropy={}, lightkurve={}, astroquery={}, numpy={})",
            sandbox.python_bin,
            sandbox.astropy,
            sandbox.lightkurve,
            sandbox.astroquery,
            sandbox.numpy
        );
    }
    Ok(())
}

fn cmd_triage_demo(data_dir: &Path, out_dir: Option<PathBuf>, as_json: bool) -> Result<()> {
    let artifacts = out_dir.unwrap_or_else(|| data_dir.join("artifacts"));
    std::fs::create_dir_all(&artifacts)?;

    // 1. Build a synthetic 48x48 transient cutout pair (background star + new PSF transient)
    let sz = 48usize;
    let mut ref_px = Vec::with_capacity(sz * sz);
    let mut sci_px = Vec::with_capacity(sz * sz);
    for y in 0..sz {
        for x in 0..sz {
            let noise_ref = synthetic_sky_noise(x as u64, y as u64, 0xA570_0001) * 2.2;
            let noise_sci = synthetic_sky_noise(x as u64, y as u64, 0xA570_0002) * 2.2;
            let star_r2 = (x as f64 - 14.0).powi(2) + (y as f64 - 16.0).powi(2);
            let host = 280.0 * (-star_r2 / 6.0).exp();
            let tr_r2 = (x as f64 - 24.0).powi(2) + (y as f64 - 24.0).powi(2);
            let transient = 65.0 * (-tr_r2 / 4.2).exp();
            ref_px.push(100.0 + noise_ref + host);
            sci_px.push(100.0 + noise_sci + host + transient);
        }
    }
    let coord = SkyCoord::new(150.119166, 2.205833)?;
    let sci = Image2D::new(sz, sz, sci_px)?;
    let reference = Image2D::new(sz, sz, ref_px)?;

    let sci_fits_path = artifacts.join("demo_science.fits");
    let ref_fits_path = artifacts.join("demo_reference.fits");
    std::fs::write(&sci_fits_path, encode_fits_f32(&sci, Some(coord)))?;
    std::fs::write(&ref_fits_path, encode_fits_f32(&reference, Some(coord)))?;

    let policy = TriagePolicy::default();
    let cutout_triage = score_cutout_pair(&sci, &reference, &policy)?;
    let triplet_path = artifacts.join("demo_triplet.png");
    let triplet_meta = render_triplet_png(
        &sci,
        &reference,
        None,
        &triplet_path,
        &TripletOptions::default(),
    )?;

    // 2. Build a synthetic TESS single-transit light curve
    let mut ts = Vec::with_capacity(180);
    let mut flux = Vec::with_capacity(180);
    for i in 0..180 {
        let t = 2461380.0 + i as f64 * 0.02;
        let ripple = ((i as f64 * 1.37).sin()) * 0.0007;
        let dip = if (86..93).contains(&i) { -0.014 } else { 0.0 };
        ts.push(t);
        flux.push(1.0 + ripple + dip);
    }
    let lc = TimeSeries::new(ts, flux)?;
    let lc_triage = score_timeseries(&lc, &policy);

    // 3. Persist both high-surprise candidates into SQLite
    let store = CandidateStore::open(data_dir.join("candidates.db"))?;

    let mut c_transient = CandidatePacket::new(
        "DEMO-TRANS-001",
        "synthetic_demo",
        DomainTag::OpticalTransient,
        SignalModality::Image2d,
        Epoch::now(),
        cutout_triage.score.clone(),
        format!(
            "Synthetic PSF transient at {} (peak SNR={:.1}, cosmic_ray={})",
            coord.to_sexagesimal(),
            cutout_triage.peak_snr,
            cutout_triage.likely_cosmic_ray
        ),
    )
    .with_coord(Some(coord));
    c_transient.artifact_paths = vec![
        triplet_meta.path.clone(),
        sci_fits_path.display().to_string(),
        ref_fits_path.display().to_string(),
    ];
    c_transient.metrics = json!({
        "peak_x": cutout_triage.peak_x,
        "peak_y": cutout_triage.peak_y,
        "sharpness_ratio": cutout_triage.sharpness_ratio
    });
    store.upsert(&c_transient)?;

    let c_transit = CandidatePacket::new(
        "DEMO-TESS-001",
        "synthetic_demo",
        DomainTag::SingleTransitExoplanet,
        SignalModality::TimeSeries,
        Epoch::now(),
        lc_triage.score.clone(),
        format!(
            "Synthetic TESS single-transit dip ({} cadences, depth={:.2}%)",
            lc_triage
                .single_transit_dips
                .first()
                .map(|d| d.num_points)
                .unwrap_or(0),
            lc_triage
                .single_transit_dips
                .first()
                .map(|d| d.depth_fraction * 100.0)
                .unwrap_or(0.0)
        ),
    )
    .with_coord(Some(SkyCoord::new(68.98016, 16.50930)?));
    store.upsert(&c_transit)?;

    let env = AuxResponse::ok(
        "Offline end-to-end triage demo complete: 2 candidates stored + VLM triplet rendered",
        json!({
            "triplet": triplet_meta,
            "cutout_triage": cutout_triage,
            "timeseries_triage": lc_triage,
            "stored_ids": [c_transient.id, c_transit.id],
        }),
        vec![
            NextAction::new(
                "astro_crossmatch_all",
                json!({ "ra_deg": coord.ra_deg, "dec_deg": coord.dec_deg, "radius_arcsec": 10.0 }),
                "Cross-match the synthetic COSMOS-field coordinate against SIMBAD & Gaia DR3.",
            ),
            NextAction::new(
                "astro_poll_candidates",
                json!({ "limit": 5 }),
                "Verify candidates are ranked in the SQLite queue.",
            ),
        ],
    );

    if as_json {
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!("{}", env.summary);
        println!("  Triplet PNG : {}", triplet_meta.path);
        println!(
            "  Cutout      : peak_snr={:.2}, surprise={:.3}, cosmic_ray={}",
            cutout_triage.peak_snr, cutout_triage.score.surprise, cutout_triage.likely_cosmic_ray
        );
        println!(
            "  Lightcurve  : dips={}, surprise={:.3}, snr={:.2}",
            lc_triage.single_transit_dips.len(),
            lc_triage.score.surprise,
            lc_triage.score.snr
        );
    }
    Ok(())
}

fn cmd_poll(
    data_dir: &Path,
    limit: usize,
    min_surprise: f64,
    domain: Option<String>,
    as_json: bool,
) -> Result<()> {
    let store = CandidateStore::open(data_dir.join("candidates.db"))?;
    let cands = store.poll(&CandidateFilter {
        limit: Some(limit),
        min_surprise: Some(min_surprise),
        domain,
        source: None,
    })?;
    if as_json {
        let env = AuxResponse::ok(
            format!("Polled {} candidate(s)", cands.len()),
            json!({ "candidates": cands }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else if cands.is_empty() {
        println!("No candidates in queue (try `apex-astro triage-demo` or `apex-astro scan`).");
    } else {
        for c in cands {
            println!(
                "[surprise={:.3} snr={:.1}] {} ({}) — {}",
                c.score.surprise,
                c.score.snr,
                c.source_id,
                c.domain.as_str(),
                c.summary
            );
        }
    }
    Ok(())
}

async fn cmd_crossmatch(ra: f64, dec: f64, radius_arcsec: f64, as_json: bool) -> Result<()> {
    let coord = SkyCoord::new(ra, dec)?;
    let client = AstroHttpClient::new(12)?;
    let report = crossmatch_all(&client, coord, radius_arcsec).await;
    if as_json {
        let env = AuxResponse::ok(
            format!("Crossmatch verdict: {:?}", report.verdict),
            report,
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        let taurid = assess_taurid_swarm(coord, Epoch::now());
        println!(
            "Crossmatch {} (r={:.1}\"): {:?}",
            coord.to_sexagesimal(),
            report.radius_arcsec,
            report.verdict
        );
        println!("  [taurid] {}", taurid.note);
        for m in &report.matches {
            println!(
                "  [{:>14}] {:24} ({:<14}) sep={:.2}\"",
                m.catalog, m.identifier, m.object_type, m.separation_arcsec
            );
        }
        for d in &report.diagnostics {
            println!("  [diag {}] {}", d.upstream, d.root_cause);
        }
    }
    Ok(())
}

async fn cmd_scan(
    data_dir: &Path,
    source: &str,
    fink_class: &str,
    limit: usize,
    as_json: bool,
) -> Result<()> {
    let client = AstroHttpClient::new(25)?;
    let (label, source_key, cands) = match source.to_ascii_lowercase().as_str() {
        "fink" | "rubin" | "ztf" => {
            let connector = FinkTransientConnector::new(client, fink_class);
            let cands = connector.fetch_candidates(limit).await?;
            (format!("Fink '{fink_class}'"), "rubin_fink", cands)
        }
        "mpc" | "neocp" | "neo" | "taurid" => {
            let connector = MpcNeocpConnector::new(client);
            let cands = connector.fetch_candidates(limit).await?;
            ("MPC NEOCP".to_string(), "mpc_neocp", cands)
        }
        other => anyhow::bail!("unknown scan source '{other}' (expected 'fink' or 'mpc')"),
    };

    let store = CandidateStore::open(data_dir.join("candidates.db"))?;
    for c in &cands {
        store.upsert(c)?;
    }
    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Ingested {} {} alert(s) into local triage queue",
                cands.len(),
                label
            ),
            json!({ "source": source_key, "count": cands.len(), "candidates": cands }),
            vec![NextAction::new(
                "astro_poll_candidates",
                json!({ "limit": limit, "source": source_key }),
                "Review newly ingested candidates in the local triage queue.",
            )],
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Ingested {} {} candidate(s) into {}",
            cands.len(),
            label,
            data_dir.join("candidates.db").display()
        );
        for c in &cands {
            println!(
                "  [surprise={:.3}] {} ({}) — {}",
                c.score.surprise,
                c.source_id,
                c.domain.as_str(),
                c.summary
            );
        }
    }
    Ok(())
}

async fn cmd_inspect_fink(
    data_dir: &Path,
    object_id: &str,
    out_dir: Option<PathBuf>,
    as_json: bool,
) -> Result<()> {
    let client = AstroHttpClient::new(25)?;
    let connector = FinkTransientConnector::new(client, "Early SN Ia candidate");
    let cutout = connector
        .fetch_triplet_cutout(object_id)
        .await
        .map_err(|d| {
            anyhow::anyhow!(
                "{} (http={:?}): {}",
                d.upstream,
                d.http_status,
                d.root_cause
            )
        })?;

    let artifacts = out_dir.unwrap_or_else(|| data_dir.join("artifacts"));
    std::fs::create_dir_all(&artifacts)?;
    let safe_id: String = object_id
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .collect();
    let out_path = artifacts.join(format!("{safe_id}_triplet.png"));

    let meta = render_triplet_png(
        &cutout.science,
        &cutout.reference,
        Some(&cutout.difference),
        &out_path,
        &TripletOptions::default(),
    )?;
    let triage = score_cutout_pair(&cutout.science, &cutout.reference, &TriagePolicy::default())?;

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Rendered live Fink triplet for {object_id} ({}x{}, peak SNR={:.2}, cosmic_ray={})",
                cutout.science.width,
                cutout.science.height,
                triage.peak_snr,
                triage.likely_cosmic_ray
            ),
            json!({ "object_id": object_id, "triplet": meta, "triage": triage }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Live Fink triplet rendered for {object_id} ({}x{}):",
            cutout.science.width, cutout.science.height
        );
        println!("  Triplet PNG : {}", meta.path);
        println!(
            "  Triage      : peak_snr={:.2}, surprise={:.3}, sharpness={:.2}, cosmic_ray={}",
            triage.peak_snr,
            triage.score.surprise,
            triage.sharpness_ratio,
            triage.likely_cosmic_ray
        );
    }
    Ok(())
}

async fn cmd_tic(ra: f64, dec: f64, radius_arcsec: f64, limit: usize, as_json: bool) -> Result<()> {
    let coord = SkyCoord::new(ra, dec)?;
    let client = AstroHttpClient::new(20)?;
    let mast = MastTessConnector::new(client);
    let hits = mast
        .cone_search_tic(coord, radius_arcsec, limit)
        .await
        .map_err(|d| {
            anyhow::anyhow!(
                "{} (http={:?}): {}",
                d.upstream,
                d.http_status,
                d.root_cause
            )
        })?;

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Found {} TIC target(s) within {:.1}\"",
                hits.len(),
                radius_arcsec
            ),
            json!({ "query": coord, "targets": hits }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "MAST TESS Input Catalog around {} (r={:.1}\"): {} target(s)",
            coord.to_sexagesimal(),
            radius_arcsec,
            hits.len()
        );
        for t in hits {
            println!(
                "  {:16} ({:<6}) Tmag={} sep={:.2}\"",
                t.tic_id,
                t.obj_type,
                t.t_mag
                    .map(|m| format!("{m:.2}"))
                    .unwrap_or_else(|| "?".into()),
                t.separation_arcsec
            );
        }
    }
    Ok(())
}

fn cmd_inspect_lc(csv_path: &Path, as_json: bool) -> Result<()> {
    let raw = std::fs::read_to_string(csv_path)?;
    let series = parse_lightcurve_csv(&raw)?;
    let triage = score_timeseries(&series, &TriagePolicy::default());
    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Inspected {} cadences from {}: {} single-transit dip(s), surprise={:.3}",
                triage.n_points,
                csv_path.display(),
                triage.single_transit_dips.len(),
                triage.score.surprise
            ),
            triage,
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Light curve {} ({} points): dips={}, surprise={:.3}, snr={:.2}",
            csv_path.display(),
            triage.n_points,
            triage.single_transit_dips.len(),
            triage.score.surprise,
            triage.score.snr
        );
        for d in &triage.single_transit_dips {
            println!(
                "  dip: t=[{:.4}..{:.4}] dur={:.4}d depth={:.2}% peak={:.1}σ ({} pts)",
                d.start_time,
                d.end_time,
                d.duration_days,
                d.depth_fraction * 100.0,
                d.peak_sigma,
                d.num_points
            );
        }
    }
    Ok(())
}

/// Deterministic zero-mean pseudo-Gaussian sky noise (`~N(0, 1)`) via SplitMix64.
fn synthetic_sky_noise(x: u64, y: u64, seed: u64) -> f64 {
    let mut sum = 0.0;
    for k in 0..4u64 {
        let mut z = x
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(y.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .wrapping_add(seed.wrapping_mul(0x94D0_49BB_1331_11EB))
            .wrapping_add(k.wrapping_mul(0x2545_F491_4F6C_DD1D));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        sum += u;
    }
    (sum - 2.0) * 1.7320508075688772
}
