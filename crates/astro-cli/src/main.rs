//! `apex-astro` — Standalone CLI & MCP entrypoint for ApexAstro-RS.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::Result;
use astro_core::fits::{bin_timeseries, encode_fits_f32};
use astro_core::{
    build_morning_digest, candidate_to_cerebro_memory, export_candidates_jsonl, render_cutout_png,
    render_triplet_png, render_waterfall_png, AuxResponse, CandidateFilter, CandidatePacket,
    CandidateStore, DomainTag, Epoch, HardwareTier, Image2D, NextAction, SignalModality, SkyCoord,
    Spectrogram, TimeSeries, TripletOptions,
};
use astro_ingest::{
    assess_taurid_swarm, crossmatch_all, fetch_archival_fits_batch, parse_lightcurve_csv,
    ArchivalCutoutSurvey, AstroHttpClient, FdsnSeismoConnector, FinkTransientConnector,
    IngestSource, MastTessConnector, MpcNeocpConnector, SpaceWeatherConnector,
    SpacecraftTelemetryConnector,
};
use astro_mcp::{serve_stdio, AstroMcpContext};
use astro_sandbox::{
    probe_sandbox, render_tess_pld_single_transit_script, run_python_script, SandboxConfig,
    TessPldRequest,
};
use astro_triage::{
    evaluate_policy, resolve_cutout_embedder, score_cutout_pair, score_difference_cutout,
    score_timeseries, score_waterfall, CutoutAnomalyMiner, CutoutSample, OnnxModelConfig,
    TriagePolicy,
};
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
    /// Parallel cone-search across SIMBAD, Gaia DR3, and NED Extragalactic TAP (with redshift z)
    Crossmatch {
        #[arg(long)]
        ra: f64,
        #[arg(long, allow_hyphen_values = true)]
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
        #[arg(long, allow_hyphen_values = true)]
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
    /// Mine archival DESI Legacy / Pan-STARRS PS1 cutouts with Layer 1 morphology / ONNX embeddings to surface mergers & lenses
    MineDesi {
        /// Semicolon-separated list of `label:ra,dec` or `ra,dec` targets (defaults to a curated galaxy/merger test field)
        #[arg(long)]
        coords: Option<String>,
        /// Archival survey: `auto` (DESI DR10 -> Pan-STARRS PS1 fallback), `desi`, or `panstarrs`
        #[arg(long, default_value = "auto")]
        survey: String,
        /// Cutout pixel width/height (default 96)
        #[arg(long, default_value_t = 96)]
        size: u32,
        /// Number of top anomalies to render as PNG cutouts
        #[arg(long, default_value_t = 3)]
        render_top: usize,
    },
    /// Emit or execute the confined `lightkurve` TESS PLD detrending + single-transit worker template
    PldTemplate {
        /// TESS target identifier (e.g. "TIC 25155310", "Pi Mensae")
        #[arg(long)]
        target: String,
        /// Optional TESS sector number
        #[arg(long)]
        sector: Option<u32>,
        /// Minimum negative dip significance in robust MAD sigma
        #[arg(long, default_value_t = 4.5)]
        dip_sigma: f64,
        /// Time binning in minutes before MAD dip search (set 0 for raw cadence)
        #[arg(long, default_value_t = 15.0)]
        bin_minutes: f64,
        /// Execute immediately inside `astro-sandbox` instead of printing the script
        #[arg(long, default_value_t = false)]
        run: bool,
    },
    /// Generate a Morning Discovery Digest (Markdown + JSONL export) from the local SQLite triage queue
    Digest {
        #[arg(long, default_value_t = 0.45)]
        min_surprise: f64,
        #[arg(long, default_value_t = 5)]
        per_domain: usize,
        /// Optional output Markdown path (defaults to <data_dir>/digests/digest-YYYY-MM-DD.md)
        #[arg(long)]
        out: Option<PathBuf>,
    },
    /// Run the offline self-evolution precision/recall/F1 benchmark gate on a triage policy
    Bench {
        /// Optional path to a TOML TriagePolicy file (defaults to TriagePolicy::default())
        #[arg(long)]
        policy: Option<PathBuf>,
        #[arg(long, default_value_t = 0.80)]
        min_precision: f64,
        #[arg(long, default_value_t = 0.80)]
        min_recall: f64,
    },
    /// Run a domain-agnostic RTL-SDR meteor-scatter radio waterfall demo (RFI rejection + plasma PNG + Cerebro handoff)
    WaterfallDemo {
        #[arg(long)]
        out_dir: Option<PathBuf>,
    },
    /// Live Space Weather & Fennoscandian Magnetometer Nowcaster (NOAA SWPC L1 + Nordic INTERMAGNET)
    SpaceWeather {
        /// Nordic INTERMAGNET observatory code (`ABK`, `SOD`, `NUR`, `LER`)
        #[arg(long, default_value = "ABK")]
        station: String,
    },
    /// Live NASA Deep Space Network (DSN Now) & optional SatNOGS ground-station telemetry monitor
    Dsn {
        /// Also query recent SatNOGS ground-station observations
        #[arg(long, default_value_t = false)]
        satnogs: bool,
        /// Optional NORAD catalog ID filter for SatNOGS
        #[arg(long)]
        norad: Option<u64>,
        /// Max SatNOGS observations to return
        #[arg(long, default_value_t = 5)]
        satnogs_limit: usize,
    },
    /// Pure-Rust NASA MAST TESS PDCSAP_FLUX light-curve hunter (downloads FITS BINTABLE directly & runs Layer 1 dip triage)
    HuntTess {
        /// TESS Input Catalog ID (e.g. "25155310" or "TIC 25155310")
        #[arg(long)]
        tic: String,
        /// Optional TESS sector number
        #[arg(long)]
        sector: Option<u32>,
        /// Pure-Rust median binning window in minutes (0 keeps raw 2-min cadence)
        #[arg(long, default_value_t = 15.0)]
        bin_minutes: f64,
    },
    /// Open Seismology & Infrasound Bolide Correlator (live FDSN events + pure-Rust miniSEED STA/LTA)
    Seismo {
        /// Query global earthquakes instead of Nordic/Fennoscandia bounding box
        #[arg(long, default_value_t = false)]
        global: bool,
        /// Minimum event magnitude
        #[arg(long, default_value_t = 2.5)]
        min_mag: f64,
        /// FDSN network code for live miniSEED waveform (default `IU`)
        #[arg(long, default_value = "IU")]
        net: String,
        /// FDSN station code (default `KONO` — Kongsberg, Norway)
        #[arg(long, default_value = "KONO")]
        sta: String,
        /// FDSN location code (default `00`)
        #[arg(long, default_value = "00")]
        loc: String,
        /// FDSN channel code (default `BHZ`)
        #[arg(long, default_value = "BHZ")]
        cha: String,
        /// Waveform duration in seconds (default 60)
        #[arg(long, default_value_t = 60)]
        duration_secs: u64,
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
        Commands::MineDesi {
            coords,
            survey,
            size,
            render_top,
        } => {
            cmd_mine_desi(
                &data_dir,
                coords.as_deref(),
                &survey,
                size,
                render_top,
                cli.json,
            )
            .await
        }
        Commands::PldTemplate {
            target,
            sector,
            dip_sigma,
            bin_minutes,
            run,
        } => {
            cmd_pld_template(
                &data_dir,
                &target,
                sector,
                dip_sigma,
                bin_minutes,
                run,
                cli.json,
            )
            .await
        }
        Commands::Digest {
            min_surprise,
            per_domain,
            out,
        } => cmd_digest(&data_dir, min_surprise, per_domain, out, cli.json),
        Commands::Bench {
            policy,
            min_precision,
            min_recall,
        } => cmd_bench(policy.as_deref(), min_precision, min_recall, cli.json),
        Commands::WaterfallDemo { out_dir } => cmd_waterfall_demo(&data_dir, out_dir, cli.json),
        Commands::SpaceWeather { station } => {
            cmd_space_weather(&data_dir, &station, cli.json).await
        }
        Commands::Dsn {
            satnogs,
            norad,
            satnogs_limit,
        } => cmd_dsn(&data_dir, satnogs, norad, satnogs_limit, cli.json).await,
        Commands::HuntTess {
            tic,
            sector,
            bin_minutes,
        } => cmd_hunt_tess(&data_dir, &tic, sector, bin_minutes, cli.json).await,
        Commands::Seismo {
            global,
            min_mag,
            net,
            sta,
            loc,
            cha,
            duration_secs,
        } => {
            cmd_seismo(
                &data_dir,
                !global,
                min_mag,
                &net,
                &sta,
                &loc,
                &cha,
                duration_secs,
                cli.json,
            )
            .await
        }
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
            let z_str = m.redshift.map(|z| format!(" z={z:.5}")).unwrap_or_default();
            println!(
                "  [{:>14}] {:24} ({:<14}) sep={:.2}\"{}",
                m.catalog, m.identifier, m.object_type, m.separation_arcsec, z_str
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
    let triage = score_difference_cutout(&cutout.difference, &TriagePolicy::default(), Some(8))?;

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Rendered live Fink triplet for {object_id} ({}x{}, diff-ROI SNR={:.2}, cosmic_ray={})",
                cutout.science.width,
                cutout.science.height,
                triage.peak_snr,
                triage.likely_cosmic_ray
            ),
            json!({
                "object_id": object_id,
                "coord": cutout.meta.as_ref().and_then(|m| m.coord),
                "object_meta": cutout.meta,
                "triplet": meta,
                "triage": triage
            }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Live Fink triplet rendered for {object_id} ({}x{}):",
            cutout.science.width, cutout.science.height
        );
        if let Some(m) = &cutout.meta {
            if let Some(c) = m.coord {
                println!(
                    "  Coord/Meta  : {} | epochs={} | mag={}",
                    c.to_sexagesimal(),
                    m.n_epochs,
                    m.latest_magpsf
                        .map(|v| format!("{v:.2}"))
                        .unwrap_or_else(|| "?".into())
                );
            }
        }
        println!("  Triplet PNG : {}", meta.path);
        println!(
            "  Triage      : diff_roi_snr={:.2}, peak=({},{}), val={:.2}, surprise={:.3}, sharpness={:.2}, cosmic_ray={}",
            triage.peak_snr,
            triage.peak_x,
            triage.peak_y,
            triage.peak_value,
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

async fn cmd_mine_desi(
    data_dir: &Path,
    coords_arg: Option<&str>,
    survey_arg: &str,
    size_px: u32,
    render_top: usize,
    as_json: bool,
) -> Result<()> {
    let survey = ArchivalCutoutSurvey::parse_str(survey_arg)?;
    // Curated public DESI DR10 test field if --coords is omitted:
    // mix of regular elliptical/spiral galaxies + iconic interacting merger pair (Arp 240 / NGC 5257-58)
    let targets: Vec<(String, SkyCoord)> = match coords_arg {
        Some(spec) => {
            let mut out = Vec::new();
            for (i, part) in spec
                .split(';')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .enumerate()
            {
                let (label, pair) = match part.split_once(':') {
                    Some((lbl, rest)) => (lbl.trim().to_string(), rest.trim()),
                    None => (format!("DESI-{:02}", i + 1), part),
                };
                let (ra_s, dec_s) = pair
                    .split_once(',')
                    .ok_or_else(|| anyhow::anyhow!("invalid coord '{part}' (expected ra,dec)"))?;
                let coord = SkyCoord::new(ra_s.trim().parse()?, dec_s.trim().parse()?)?;
                out.push((label, coord));
            }
            out
        }
        None => vec![
            (
                "SDSS-Host-ZTF26acibmps".into(),
                SkyCoord::new(120.75171, 25.48065)?,
            ),
            ("M87-Core".into(), SkyCoord::new(187.70593, 12.39112)?),
            (
                "Arp240-NGC5257-Merger".into(),
                SkyCoord::new(204.9706, 0.8400)?,
            ),
            (
                "NGC4486A-Elliptical".into(),
                SkyCoord::new(187.7405, 12.2203)?,
            ),
            ("COSMOS-Field-Ref".into(), SkyCoord::new(150.1191, 2.2058)?),
        ],
    };

    let client = AstroHttpClient::new(25)?;
    let (fetched, diagnostics) =
        fetch_archival_fits_batch(&client, &targets, size_px, 0.262, survey).await;
    anyhow::ensure!(
        !fetched.is_empty(),
        "failed to fetch any archival cutouts ({} diagnostic(s))",
        diagnostics.len()
    );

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

    let tier = HardwareTier::from_env();
    let onnx_cfg = OnnxModelConfig::default_clip_path(data_dir);
    let (embedder, selection) = resolve_cutout_embedder(tier, Some(&onnx_cfg));
    let miner = CutoutAnomalyMiner::new(embedder.as_ref());
    let ranked = miner.mine_batch(&samples)?;

    let store = CandidateStore::open(data_dir.join("candidates.db"))?;
    let artifacts_dir = data_dir.join("artifacts");
    let mut rendered = Vec::new();

    for (idx, item) in ranked.iter().enumerate() {
        let mut arts = Vec::new();
        if idx < render_top {
            if let Some(sample) = samples.iter().find(|s| s.id == item.id) {
                let safe: String = item
                    .id
                    .chars()
                    .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                    .collect();
                let out_path = artifacts_dir.join(format!("{safe}_cutout.png"));
                let meta = render_cutout_png(&sample.image, &out_path, &TripletOptions::default())?;
                rendered.push(meta.path.clone());
                arts.push(meta.path);
            }
        }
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
        pkt.artifact_paths = arts;
        let mut mval = serde_json::to_value(&item.morphology)?;
        if let Some(obj) = mval.as_object_mut() {
            obj.insert("survey".to_string(), json!(src_survey));
        }
        pkt.metrics = mval;
        store.upsert(&pkt)?;
    }

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Mined {}/{} archival cutouts (survey={}) via {}",
                fetched.len(),
                targets.len(),
                survey.as_str(),
                selection.active_backend
            ),
            json!({
                "survey": survey.as_str(),
                "survey_provenance": survey_by_id,
                "embedder": selection,
                "mined": ranked,
                "rendered_artifacts": rendered,
                "diagnostics": diagnostics,
            }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Archival Cutout Miner ({}/{} fetched, survey={}, backend={}):",
            fetched.len(),
            targets.len(),
            survey.as_str(),
            selection.active_backend
        );
        println!("  Note: {}", selection.note);
        for item in &ranked {
            let prov = survey_by_id
                .get(&item.id)
                .map(String::as_str)
                .unwrap_or("desi_dr10");
            println!(
                "  [surprise={:.3} dist={:.3} {:13}] {:24} A={:.2} G={:.2} e={:.2} m1={:.2} {:?}",
                item.score.surprise,
                item.cosine_distance_to_centroid,
                prov,
                item.id,
                item.morphology.asymmetry,
                item.morphology.gini,
                item.morphology.ellipticity,
                item.morphology.fourier_m1,
                item.score.flags
            );
        }
        for p in &rendered {
            println!("  Rendered PNG: {p}");
        }
    }
    Ok(())
}

async fn cmd_pld_template(
    data_dir: &Path,
    target: &str,
    sector: Option<u32>,
    dip_sigma: f64,
    bin_minutes: f64,
    run: bool,
    as_json: bool,
) -> Result<()> {
    let req = TessPldRequest {
        target: target.to_string(),
        sector,
        dip_sigma,
        min_points: 3,
        pld_components: 5,
        bin_minutes: if bin_minutes > 0.0 {
            Some(bin_minutes)
        } else {
            None
        },
        merge_gap_days: 0.06,
    };
    let script = render_tess_pld_single_transit_script(&req)?;
    if !run {
        if as_json {
            let env = AuxResponse::ok(
                format!("Generated TESS PLD single-transit sandbox template for {target}"),
                json!({ "template": "tess_pld_single_transit", "request": req, "script": script }),
                Vec::new(),
            );
            println!("{}", serde_json::to_string_pretty(&env)?);
        } else {
            println!("{script}");
        }
        return Ok(());
    }

    let cfg = SandboxConfig {
        data_dir: Some(data_dir.to_path_buf()),
        timeout_secs: 60,
        ..Default::default()
    };
    let out = run_python_script(&cfg, &script)
        .await
        .map_err(|d| anyhow::anyhow!("{}: {}", d.upstream, d.root_cause))?;
    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Ran TESS PLD template for {target} (exit={} in {}ms)",
                out.exit_code, out.duration_ms
            ),
            out,
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!("{}", out.stdout.trim());
        if !out.stderr.trim().is_empty() {
            eprintln!("{}", out.stderr.trim());
        }
    }
    Ok(())
}

fn cmd_digest(
    data_dir: &Path,
    min_surprise: f64,
    per_domain: usize,
    out: Option<PathBuf>,
    as_json: bool,
) -> Result<()> {
    let store = CandidateStore::open(data_dir.join("candidates.db"))?;
    let cands = store.poll(&CandidateFilter {
        limit: Some(100),
        min_surprise: Some(min_surprise),
        domain: None,
        source: None,
    })?;
    let mut report = build_morning_digest(cands.clone(), min_surprise, per_domain);

    let day = chrono::Utc::now().format("%Y-%m-%d").to_string();
    let md_path = out.unwrap_or_else(|| data_dir.join("digests").join(format!("digest-{day}.md")));
    if let Some(parent) = md_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    std::fs::write(&md_path, &report.markdown)?;
    report.saved_path = Some(md_path.display().to_string());

    let export_path = data_dir
        .join("exports")
        .join(format!("candidates-{day}.jsonl"));
    export_candidates_jsonl(&cands, &export_path)?;

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Morning Discovery Digest written to {} ({} candidates, {} sections)",
                md_path.display(),
                report.total_candidates,
                report.sections.len()
            ),
            json!({
                "digest": report,
                "jsonl_export": export_path.display().to_string(),
            }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!("{}", report.markdown);
        println!("Saved digest : {}", md_path.display());
        println!("JSONL export : {}", export_path.display());
    }
    Ok(())
}

fn cmd_bench(
    policy_path: Option<&Path>,
    min_precision: f64,
    min_recall: f64,
    as_json: bool,
) -> Result<()> {
    let policy: TriagePolicy = match policy_path {
        Some(p) => {
            let raw = std::fs::read_to_string(p)?;
            toml::from_str(&raw)?
        }
        None => TriagePolicy::default(),
    };
    policy.validate()?;
    let report = evaluate_policy(&policy, min_precision, min_recall);

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Policy '{}' benchmark: passed={} (P={:.3}, R={:.3}, F1={:.3})",
                report.policy_name,
                report.passed_gate,
                report.precision,
                report.recall,
                report.f1_score
            ),
            report,
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Detector Benchmark '{}' ({} cases): {}",
            report.policy_name,
            report.total_cases,
            if report.passed_gate { "PASS" } else { "FAIL" }
        );
        println!(
            "  Precision : {:.3} (gate >= {:.2}) | TP={} FP={}",
            report.precision,
            report.min_precision_gate,
            report.true_positives,
            report.false_positives
        );
        println!(
            "  Recall    : {:.3} (gate >= {:.2}) | TN={} FN={}",
            report.recall, report.min_recall_gate, report.true_negatives, report.false_negatives
        );
        println!("  F1 Score  : {:.3}", report.f1_score);
        for f in &report.failed_cases {
            println!(
                "  [FAIL] {} ({}) expected={} predicted={} snr={:.2} surprise={:.3}",
                f.case_id, f.modality, f.expected_positive, f.predicted_positive, f.snr, f.surprise
            );
        }
    }
    Ok(())
}

fn cmd_waterfall_demo(data_dir: &Path, out_dir: Option<PathBuf>, as_json: bool) -> Result<()> {
    let nt = 60usize;
    let nf = 96usize;
    let mut power = Vec::with_capacity(nt * nf);
    for t in 0..nt {
        for f in 0..nf {
            let noise = synthetic_sky_noise(f as u64, t as u64, 0x5D80_0001) * 1.1;
            // Two persistent terrestrial RFI carriers (ch 18 and ch 74)
            let rfi = if f == 18 || f == 74 { 21.0 } else { 0.0 };
            // Transient GRAVES 143.05 MHz meteor-scatter echo ping around t=28..33, f=48..50
            let dt = (t as f64 - 30.0) / 2.2;
            let df = (f as f64 - 49.0) / 1.1;
            let ping = 24.0 * (-(dt * dt + df * df)).exp();
            power.push(-88.0 + noise + rfi + ping);
        }
    }
    let spec = Spectrogram::new(nt, nf, 143.0, 0.001, 0.2, power)?;
    let triage = score_waterfall(&spec, &TriagePolicy::default())?;

    let artifacts = out_dir.unwrap_or_else(|| data_dir.join("artifacts"));
    let png_path = artifacts.join("demo_meteor_waterfall.png");
    let png = render_waterfall_png(&spec, &png_path, 576, 360)?;

    let mut pkt = CandidatePacket::new(
        "DEMO-SDR-METEOR-001",
        "rtlsdr_graves_demo",
        DomainTag::RadioWaterfall,
        SignalModality::Spectrogram,
        Epoch::now(),
        triage.score.clone(),
        format!(
            "GRAVES 143.05 MHz meteor-scatter ping at {:.4} MHz (t={:.2}s, peak {:.1}σ, {} RFI ch suppressed)",
            triage.peak_freq_mhz,
            triage.peak_time_sec,
            triage.peak_snr,
            triage.persistent_rfi_channels
        ),
    );
    pkt.artifact_paths = vec![png.path.clone()];
    pkt.metrics = serde_json::to_value(&triage)?;

    let store = CandidateStore::open(data_dir.join("candidates.db"))?;
    store.upsert(&pkt)?;
    let cerebro_handoff = candidate_to_cerebro_memory(&pkt, "CASTOR");

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Radio waterfall demo complete: detected {:.1}σ ping at {:.4} MHz ({} RFI ch suppressed)",
                triage.peak_snr, triage.peak_freq_mhz, triage.persistent_rfi_channels
            ),
            json!({
                "waterfall": png,
                "triage": triage,
                "candidate_id": pkt.id,
                "cerebro_handoff": cerebro_handoff,
            }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!("Radio / SDR Waterfall Demo (GRAVES 143.05 MHz meteor-scatter):");
        println!("  Waterfall PNG : {}", png.path);
        println!(
            "  Detection     : {:.4} MHz @ t={:.2}s | peak_snr={:.2} | surprise={:.3} | RFI suppressed={}",
            triage.peak_freq_mhz,
            triage.peak_time_sec,
            triage.peak_snr,
            triage.score.surprise,
            triage.persistent_rfi_channels
        );
        println!("  Flags         : {:?}", triage.score.flags);
    }
    Ok(())
}

async fn cmd_space_weather(data_dir: &Path, station: &str, as_json: bool) -> Result<()> {
    let client = AstroHttpClient::new(20)?;
    let connector = SpaceWeatherConnector::new(client);
    let report = connector.fetch_nowcast(station).await?;
    if !report.feeds_succeeded.is_empty() {
        let store = CandidateStore::open(data_dir.join("candidates.db"))?;
        store.upsert(&SpaceWeatherConnector::to_candidate_packet(&report))?;
    }

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Space Weather [{}]: {} feeds ok, kiosk_alert={}",
                report.alert_level.as_str(),
                report.feeds_succeeded.len(),
                report.kiosk_alert_recommended
            ),
            report,
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Space Weather & Fennoscandian Aurora Nowcast [{}] (surprise={:.3}, kiosk_alert={}):",
            report.alert_level.as_str(),
            report.surprise,
            report.kiosk_alert_recommended
        );
        if let Some(m) = &report.latest_mag {
            println!(
                "  L1 IMF ({}) : Bt={:.2} nT | Bz={:+.2} nT (60m min={:+.2} nT) @ {}",
                m.source,
                m.bt_nt,
                m.bz_gsm_nt,
                report.min_bz_60m_nt.unwrap_or(m.bz_gsm_nt),
                m.time_tag
            );
        }
        if let Some(p) = &report.latest_plasma {
            println!(
                "  Solar Wind  : V={:.1} km/s | n={} p/cm³ @ {}",
                p.speed_kms,
                p.density_pcm3
                    .map(|d| format!("{d:.2}"))
                    .unwrap_or_else(|| "?".into()),
                p.time_tag
            );
        }
        if let Some(kp) = &report.latest_kp {
            println!("  Planetary Kp: {:.2} @ {}", kp.kp, kp.time_tag);
        }
        if let Some(g) = &report.magnetometer {
            println!(
                "  Ground Mag  : {} ({}, {:.2}°N) | H={:.1} nT (ΔH={:+.1} nT) | max|dB/dt|={:.2} nT/min @ {}",
                g.station,
                g.station_name,
                g.latitude_deg,
                g.latest_h_nt,
                g.delta_h_nt,
                g.max_abs_db_dt_60m_nt_min,
                g.latest_time_utc
            );
        }
        if !report.flags.is_empty() {
            println!("  Flags       : {:?}", report.flags);
        }
        for d in &report.diagnostics {
            println!("  [diag {}] {}", d.upstream, d.root_cause);
        }
    }
    Ok(())
}

async fn cmd_dsn(
    data_dir: &Path,
    include_satnogs: bool,
    norad: Option<u64>,
    satnogs_limit: usize,
    as_json: bool,
) -> Result<()> {
    let client = AstroHttpClient::new(20)?;
    let connector = SpacecraftTelemetryConnector::new(client);
    let report = connector
        .fetch_report(true, include_satnogs, norad, satnogs_limit)
        .await;
    let pkts = SpacecraftTelemetryConnector::to_candidate_packets(&report);
    if !pkts.is_empty() {
        let store = CandidateStore::open(data_dir.join("candidates.db"))?;
        for pkt in &pkts {
            store.upsert(pkt)?;
        }
    }

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "DSN active links={}, SatNOGS obs={}",
                report
                    .dsn
                    .as_ref()
                    .map(|d| d.active_links.len())
                    .unwrap_or(0),
                report.satnogs.len()
            ),
            report,
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        if let Some(dsn) = &report.dsn {
            println!(
                "NASA Deep Space Network Now ({} dishes across {:?}, {} active signal locks):",
                dsn.total_dishes,
                dsn.stations_seen,
                dsn.active_links.len()
            );
            for l in &dsn.active_links {
                let rate = l
                    .data_rate_bps
                    .map(|r| {
                        if r < 1000.0 {
                            format!("{r:.0} bps")
                        } else {
                            format!("{:.1} kbps", r / 1000.0)
                        }
                    })
                    .unwrap_or_else(|| "n/a".into());
                let pwr = l
                    .power_dbm
                    .map(|p| format!("{p:.0} dBm"))
                    .unwrap_or_else(|| "n/a".into());
                println!(
                    "  [{:9} {:5}] {:6} {:8} {}-band | {:>11} | {:>9} {:?}",
                    l.station, l.dish, l.spacecraft, l.direction, l.band, rate, pwr, l.flags
                );
            }
            if !dsn.standby_targets.is_empty() {
                println!("  Standby/Pre-lock targets: {:?}", dsn.standby_targets);
            }
        }
        if !report.satnogs.is_empty() {
            println!("SatNOGS Recent Observations ({}):", report.satnogs.len());
            for o in &report.satnogs {
                println!(
                    "  obs={} NORAD={:?} st={} status={} max_el={:?}° tx={:?} {:?}",
                    o.id,
                    o.norad_cat_id,
                    o.station_name,
                    o.status,
                    o.max_altitude_deg,
                    o.transmitter,
                    o.flags
                );
            }
        }
        for d in &report.diagnostics {
            println!("  [diag {}] {}", d.upstream, d.root_cause);
        }
    }
    Ok(())
}

async fn cmd_hunt_tess(
    data_dir: &Path,
    tic: &str,
    sector: Option<u32>,
    bin_minutes: f64,
    as_json: bool,
) -> Result<()> {
    let client = AstroHttpClient::new(30)?;
    let connector = MastTessConnector::new(client);
    let (product, raw_lc) = connector
        .fetch_tess_lightcurve(tic, sector)
        .await
        .map_err(|d| {
            anyhow::anyhow!(
                "{} (http={:?}): {}",
                d.upstream,
                d.http_status,
                d.root_cause
            )
        })?;

    let n_raw = raw_lc.timestamps.len();
    let series = if bin_minutes.is_finite() && bin_minutes > 0.0 {
        bin_timeseries(&raw_lc, bin_minutes)?
    } else {
        raw_lc
    };
    let triage = score_timeseries(&series, &TriagePolicy::default());

    let sec_label = product
        .sector
        .map(|s| format!("S{s:02}"))
        .unwrap_or_else(|| "S??".into());
    let store = CandidateStore::open(data_dir.join("candidates.db"))?;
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
            n_raw,
            triage.n_points,
            triage.single_transit_dips.len(),
            triage.score.surprise,
            triage.score.snr
        ),
    );
    pkt.metrics = json!({
        "product": product,
        "n_raw_cadences": n_raw,
        "bin_minutes": bin_minutes,
        "dips": triage.single_transit_dips,
    });
    store.upsert(&pkt)?;

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "Hunted {} ({}): {} dip(s), surprise={:.3}, SNR={:.2}",
                product.tic_id,
                sec_label,
                triage.single_transit_dips.len(),
                triage.score.surprise,
                triage.score.snr
            ),
            json!({
                "product": product,
                "n_raw_cadences": n_raw,
                "bin_minutes": bin_minutes,
                "triage": triage,
            }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "Pure-Rust MAST TESS Hunter: {} ({}, obs={})",
            product.tic_id, sec_label, product.obs_id
        );
        println!(
            "  Cadences : {} raw -> {} binned ({:.0}m) | robust_sigma={:.1} ppm",
            n_raw,
            triage.n_points,
            bin_minutes,
            triage.robust_sigma * 1e6
        );
        println!(
            "  Triage   : {} dip(s) | surprise={:.3} | peak_snr={:.2} | passes={}",
            triage.single_transit_dips.len(),
            triage.score.surprise,
            triage.score.snr,
            triage.passes_threshold
        );
        for d in &triage.single_transit_dips {
            println!(
                "    dip: BTJD [{:.4}..{:.4}] dur={:.4}d depth={:.0} ppm peak={:.2}σ ({} pts)",
                d.start_time,
                d.end_time,
                d.duration_days,
                d.depth_fraction * 1e6,
                d.peak_sigma,
                d.num_points
            );
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn cmd_seismo(
    data_dir: &Path,
    nordic_only: bool,
    min_mag: f64,
    net: &str,
    sta: &str,
    loc: &str,
    cha: &str,
    duration_secs: u64,
    as_json: bool,
) -> Result<()> {
    let client = AstroHttpClient::new(25)?;
    let connector = FdsnSeismoConnector::new(client);
    let ((events, mut feeds_ok, mut diags), wf_res) = tokio::join!(
        connector.fetch_events(nordic_only, min_mag, 5),
        connector.fetch_and_score_waveform(net, sta, loc, cha, None, duration_secs),
    );
    let waveform = match wf_res {
        Ok(w) => {
            feeds_ok.push(format!("FDSN_MINISEED_{}.{}", w.network, w.station));
            let store = CandidateStore::open(data_dir.join("candidates.db"))?;
            store.upsert(&FdsnSeismoConnector::waveform_to_candidate(&w))?;
            Some(w)
        }
        Err(d) => {
            diags.push(d);
            None
        }
    };

    if as_json {
        let env = AuxResponse::ok(
            format!(
                "FDSN Seismo: {} event(s), {} feeds ok",
                events.len(),
                feeds_ok.len()
            ),
            json!({
                "region": if nordic_only { "Nordic/Fennoscandia" } else { "Global" },
                "events": events,
                "waveform": waveform,
                "feeds_succeeded": feeds_ok,
                "diagnostics": diags,
            }),
            Vec::new(),
        );
        println!("{}", serde_json::to_string_pretty(&env)?);
    } else {
        println!(
            "FDSN Seismology & Bolide Correlator ({}, {} recent event(s)):",
            if nordic_only {
                "Nordic/Fennoscandia"
            } else {
                "Global"
            },
            events.len()
        );
        for e in &events {
            println!(
                "  [{:>6}] {} | M={} ({}) | {} ({:.2}°, {:.2}°, {})",
                e.catalog,
                e.time_utc,
                e.magnitude
                    .map(|m| format!("{m:.2}"))
                    .unwrap_or_else(|| "?".into()),
                e.event_type,
                e.location_name,
                e.latitude_deg,
                e.longitude_deg,
                e.depth_km
                    .map(|d| format!("{d:.1}km"))
                    .unwrap_or_else(|| "?km".into())
            );
        }
        if let Some(w) = &waveform {
            println!(
                "  Live Waveform {}.{}.{}.{} (enc={}, {} recs, {} samples @ {:.0}Hz, start={}):",
                w.network,
                w.station,
                w.location,
                w.channel,
                w.encoding,
                w.n_records,
                w.n_samples,
                w.sample_rate_hz,
                w.start_utc
            );
            println!(
                "    peak={:.2}σ @ +{:.1}s | max STA/LTA={:.2} | shockwave={} | surprise={:.3} {:?}",
                w.peak_sigma,
                w.peak_offset_secs,
                w.max_sta_lta_ratio,
                w.shockwave_detected,
                w.surprise,
                w.flags
            );
        }
        for d in &diags {
            println!("  [diag {}] {}", d.upstream, d.root_cause);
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
