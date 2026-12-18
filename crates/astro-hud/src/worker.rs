//! Background Tokio telemetry worker & Auto-Watch scheduler for `astro-hud`.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use astro_core::fits::bin_timeseries;
use astro_core::miniseed::parse_miniseed;
use astro_core::{
    dedupe_latest_by_source, render_triplet_png, CandidateFilter, CandidatePacket, CandidateStore,
    DomainTag, Epoch, SignalModality, SkyCoord, TripletOptions,
};
use astro_ingest::{
    crossmatch_all, resolve_nordic_station, score_miniseed_shockwave, AstroHttpClient,
    FdsnSeismoConnector, FinkTransientConnector, MastTessConnector, SeismoReport,
    SpaceWeatherConnector, SpacecraftTelemetryConnector,
};
use astro_triage::{score_difference_cutout, score_timeseries, TriagePolicy};
use chrono::Utc;
use tokio::sync::mpsc;

use crate::state::{
    BannerMessage, HudAction, HudControlCommand, HudSnapshot, HudTab, PinnedPlate, TessHuntView,
};

/// Spawn the background telemetry & command loop on the Tokio runtime.
pub fn spawn_hud_worker(
    data_dir: PathBuf,
    snapshot: Arc<Mutex<HudSnapshot>>,
    mut action_rx: mpsc::Receiver<HudAction>,
    action_tx: mpsc::Sender<HudAction>,
) {
    let http = AstroHttpClient::new(25).expect("AstroHttpClient TLS init");

    // Initial boot refresh (fast SQLite queue + parallel live Space Weather, DSN, Seismo)
    let boot_tx = action_tx.clone();
    tokio::spawn(async move {
        let _ = boot_tx.send(HudAction::RefreshQueue).await;
        let _ = boot_tx.send(HudAction::RefreshAll).await;
    });

    // Auto-Watch periodic scheduler
    let sched_snap = Arc::clone(&snapshot);
    let sched_tx = action_tx.clone();
    tokio::spawn(async move {
        let mut last_sw = Instant::now();
        let mut last_dsn = Instant::now();
        let mut last_seismo = Instant::now();
        let mut last_queue = Instant::now();
        let mut ticker = tokio::time::interval(Duration::from_secs(5));
        loop {
            ticker.tick().await;
            let watch = {
                let g = sched_snap.lock().unwrap();
                g.watch.clone()
            };
            if watch.space_weather_secs > 0
                && last_sw.elapsed() >= Duration::from_secs(watch.space_weather_secs)
            {
                last_sw = Instant::now();
                let _ = sched_tx.send(HudAction::RefreshSpaceWeather).await;
            }
            if watch.dsn_secs > 0 && last_dsn.elapsed() >= Duration::from_secs(watch.dsn_secs) {
                last_dsn = Instant::now();
                let _ = sched_tx.send(HudAction::RefreshDsn).await;
            }
            if watch.seismo_secs > 0
                && last_seismo.elapsed() >= Duration::from_secs(watch.seismo_secs)
            {
                last_seismo = Instant::now();
                let _ = sched_tx.send(HudAction::RefreshSeismo).await;
            }
            if watch.queue_secs > 0 && last_queue.elapsed() >= Duration::from_secs(watch.queue_secs)
            {
                last_queue = Instant::now();
                let _ = sched_tx.send(HudAction::RefreshQueue).await;
            }
        }
    });

    tokio::spawn(async move {
        while let Some(action) = action_rx.recv().await {
            match action {
                HudAction::Quit => break,
                HudAction::RefreshAll => {
                    let s1 = Arc::clone(&snapshot);
                    let h1 = http.clone();
                    let d1 = data_dir.clone();
                    let s2 = Arc::clone(&snapshot);
                    let h2 = http.clone();
                    let s3 = Arc::clone(&snapshot);
                    let h3 = http.clone();
                    let s4 = Arc::clone(&snapshot);
                    let d4 = data_dir.clone();
                    tokio::join!(
                        refresh_space_weather(&h1, &d1, &s1),
                        refresh_dsn(&h2, &s2),
                        refresh_seismo(&h3, &s3),
                        async { refresh_queue(&d4, &s4) },
                    );
                }
                HudAction::RefreshSpaceWeather => {
                    refresh_space_weather(&http, &data_dir, &snapshot).await;
                }
                HudAction::RefreshDsn => {
                    refresh_dsn(&http, &snapshot).await;
                }
                HudAction::RefreshSeismo => {
                    refresh_seismo(&http, &snapshot).await;
                }
                HudAction::RefreshQueue => {
                    refresh_queue(&data_dir, &snapshot);
                }
                HudAction::SetStation(st) => {
                    if resolve_nordic_station(&st).is_ok() {
                        {
                            let mut g = snapshot.lock().unwrap();
                            let upper = st.trim().to_ascii_uppercase();
                            g.nordic_station = upper.clone();
                            g.push_log(format!("Switched Nordic magnetometer -> {upper}"));
                        }
                        refresh_space_weather(&http, &data_dir, &snapshot).await;
                    }
                }
                HudAction::InspectFink(object_id) => {
                    run_inspect_fink(&http, &data_dir, &object_id, &snapshot).await;
                }
                HudAction::HuntTess {
                    tic_id,
                    sector,
                    bin_minutes,
                } => {
                    run_hunt_tess(&http, &data_dir, &tic_id, sector, bin_minutes, &snapshot).await;
                }
                HudAction::Crossmatch {
                    ra_deg,
                    dec_deg,
                    radius_arcsec,
                } => {
                    run_crossmatch(&http, ra_deg, dec_deg, radius_arcsec, &snapshot).await;
                }
                HudAction::ApplyCommand(cmd) => {
                    handle_control_command(cmd, &http, &data_dir, &snapshot, &action_tx).await;
                }
            }
        }
    });
}

async fn handle_control_command(
    cmd: HudControlCommand,
    http: &AstroHttpClient,
    data_dir: &Path,
    snapshot: &Arc<Mutex<HudSnapshot>>,
    action_tx: &mpsc::Sender<HudAction>,
) {
    match cmd {
        HudControlCommand::FocusTab { tab } => {
            if tab.trim().eq_ignore_ascii_case("chat") || tab.trim().eq_ignore_ascii_case("castor")
            {
                let mut g = snapshot.lock().unwrap();
                g.compact_mode = false;
                g.chat_open = true;
                g.push_log("Agent opened CASTOR Comms drawer");
            } else if let Some(parsed) = HudTab::parse_str(&tab) {
                let mut g = snapshot.lock().unwrap();
                g.active_tab = parsed;
                g.compact_mode = false;
                g.push_log(format!("Agent switched HUD tab -> {}", parsed.label()));
            }
        }
        HudControlCommand::SetMode {
            compact,
            always_on_top,
            opacity,
            shader_enabled,
            chat_open,
            ui_scale,
        } => {
            let mut g = snapshot.lock().unwrap();
            if let Some(c) = compact {
                g.compact_mode = c;
            }
            if let Some(t) = always_on_top {
                g.always_on_top = t;
            }
            if let Some(o) = opacity {
                g.opacity = o.clamp(0.35, 1.0);
            }
            if let Some(s) = shader_enabled {
                g.shader_enabled = s;
            }
            if let Some(co) = chat_open {
                g.chat_open = co;
            }
            if let Some(sc) = ui_scale {
                g.ui_scale = sc.clamp(0.85, 1.50);
            }
            g.push_log("Agent updated HUD display mode/settings");
        }
        HudControlCommand::PinImage {
            path,
            title,
            subtitle,
        } => {
            let mut g = snapshot.lock().unwrap();
            let t = title.unwrap_or_else(|| {
                std::path::Path::new(&path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("Sky Plate")
                    .to_string()
            });
            g.pinned_plate = Some(PinnedPlate {
                path: path.clone(),
                title: t.clone(),
                subtitle: subtitle.unwrap_or_else(|| "Pinned via astro_hud_control".into()),
                pinned_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
            });
            g.active_tab = HudTab::SkyPlate;
            g.compact_mode = false;
            g.alert_pulse_rev = g.alert_pulse_rev.wrapping_add(1);
            g.push_log(format!("Agent pinned sky plate: {t}"));
        }
        HudControlCommand::PostBanner { level, message } => {
            let mut g = snapshot.lock().unwrap();
            let lvl = level.unwrap_or_else(|| "info".into());
            g.banner = Some(BannerMessage {
                level: lvl.clone(),
                message: message.clone(),
                posted_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
            });
            if lvl == "watch" || lvl == "alert" {
                g.alert_pulse_rev = g.alert_pulse_rev.wrapping_add(1);
            }
            g.push_log(format!("Agent banner [{lvl}]: {message}"));
        }
        HudControlCommand::ClearBanner => {
            let mut g = snapshot.lock().unwrap();
            g.banner = None;
            g.push_log("Cleared HUD banner");
        }
        HudControlCommand::RefreshNow { target } => {
            let t = target.unwrap_or_else(|| "all".into()).to_ascii_lowercase();
            let act = match t.as_str() {
                "space_weather" | "helio" => HudAction::RefreshSpaceWeather,
                "dsn" | "sats" => HudAction::RefreshDsn,
                "seismo" => HudAction::RefreshSeismo,
                "queue" => HudAction::RefreshQueue,
                _ => HudAction::RefreshAll,
            };
            let _ = action_tx.send(act).await;
        }
        HudControlCommand::SetStation { station } => {
            let _ = action_tx.send(HudAction::SetStation(station)).await;
        }
        HudControlCommand::InspectFink { object_id } => {
            run_inspect_fink(http, data_dir, &object_id, snapshot).await;
        }
        HudControlCommand::HuntTess {
            tic_id,
            sector,
            bin_minutes,
        } => {
            run_hunt_tess(
                http,
                data_dir,
                &tic_id,
                sector,
                bin_minutes.unwrap_or(15.0),
                snapshot,
            )
            .await;
        }
        HudControlCommand::Crossmatch {
            ra_deg,
            dec_deg,
            radius_arcsec,
        } => {
            run_crossmatch(
                http,
                ra_deg,
                dec_deg,
                radius_arcsec.unwrap_or(15.0),
                snapshot,
            )
            .await;
        }
        HudControlCommand::ScheduleWatch {
            space_weather_secs,
            dsn_secs,
            seismo_secs,
        } => {
            let mut g = snapshot.lock().unwrap();
            if let Some(s) = space_weather_secs {
                g.watch.space_weather_secs = s.clamp(0, 3600);
            }
            if let Some(s) = dsn_secs {
                g.watch.dsn_secs = s.clamp(0, 3600);
            }
            if let Some(s) = seismo_secs {
                g.watch.seismo_secs = s.clamp(0, 3600);
            }
            let msg = format!(
                "Updated auto-watch: SW={}s DSN={}s SEISMO={}s",
                g.watch.space_weather_secs, g.watch.dsn_secs, g.watch.seismo_secs
            );
            g.push_log(msg);
        }
    }
}

async fn refresh_space_weather(
    http: &AstroHttpClient,
    data_dir: &Path,
    snapshot: &Arc<Mutex<HudSnapshot>>,
) {
    let station = {
        let mut g = snapshot.lock().unwrap();
        g.busy_status = Some("Polling NOAA SWPC & Nordic Mag...".into());
        g.nordic_station.clone()
    };
    let conn = SpaceWeatherConnector::new(http.clone());
    match conn.fetch_nowcast(&station).await {
        Ok(report) => {
            if !report.feeds_succeeded.is_empty() {
                if let Ok(store) = CandidateStore::open(data_dir.join("candidates.db")) {
                    let _ = store.upsert(&SpaceWeatherConnector::to_candidate_packet(&report));
                }
            }
            let mut g = snapshot.lock().unwrap();
            if report.kiosk_alert_recommended {
                g.alert_pulse_rev = g.alert_pulse_rev.wrapping_add(1);
                g.banner = Some(BannerMessage {
                    level: "watch".into(),
                    message: format!(
                        "AURORA / SUBSTORM WATCH [{}] — Bz={:?} nT, {} max|dB/dt|={:?} nT/m",
                        report.alert_level.as_str(),
                        report.latest_mag.as_ref().map(|m| m.bz_gsm_nt),
                        station,
                        report
                            .magnetometer
                            .as_ref()
                            .map(|m| m.max_abs_db_dt_60m_nt_min)
                    ),
                    posted_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
                });
            }
            g.push_log(format!(
                "Space Weather [{}] ({} feeds ok, station={station})",
                report.alert_level.as_str(),
                report.feeds_succeeded.len()
            ));
            g.space_weather = Some(report);
            g.busy_status = None;
        }
        Err(e) => {
            let mut g = snapshot.lock().unwrap();
            g.push_log(format!("Space Weather error: {e}"));
            g.busy_status = None;
        }
    }
}

async fn refresh_dsn(http: &AstroHttpClient, snapshot: &Arc<Mutex<HudSnapshot>>) {
    let conn = SpacecraftTelemetryConnector::new(http.clone());
    let report = conn.fetch_report(true, true, None, 6).await;
    let mut g = snapshot.lock().unwrap();
    let active = report
        .dsn
        .as_ref()
        .map(|d| d.active_links.len())
        .unwrap_or(0);
    g.push_log(format!(
        "NASA DSN + SatNOGS: {active} active dish locks, {} SatNOGS obs",
        report.satnogs.len()
    ));
    g.telemetry = Some(report);
}

async fn refresh_seismo(http: &AstroHttpClient, snapshot: &Arc<Mutex<HudSnapshot>>) {
    let conn = FdsnSeismoConnector::new(http.clone());
    let end = Utc::now() - chrono::Duration::minutes(15);
    let start = end - chrono::Duration::seconds(60);
    let qs = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("net", "IU")
        .append_pair("sta", "KONO")
        .append_pair("loc", "00")
        .append_pair("cha", "BHZ")
        .append_pair("starttime", &start.format("%Y-%m-%dT%H:%M:%S").to_string())
        .append_pair("endtime", &end.format("%Y-%m-%dT%H:%M:%S").to_string())
        .finish();
    let url = format!("https://service.earthscope.org/fdsnws/dataselect/1/query?{qs}");

    let ((events, mut feeds_ok, mut diags), raw_mseed) = tokio::join!(
        conn.fetch_events(true, 2.5, 6),
        http.get_bytes(
            "earthscope_fdsn_dataselect",
            &url,
            "EarthScope Kongsberg miniSEED unavailable",
        ),
    );

    let mut waveform = None;
    let mut trace_pts: Vec<(f64, f64)> = Vec::new();
    match raw_mseed {
        Ok(bytes) if bytes.len() >= 128 => match parse_miniseed(&bytes) {
            Ok(trace) => {
                let scored = score_miniseed_shockwave(&trace);
                trace_pts = downsample_waveform(
                    &trace.samples,
                    trace.sample_rate_hz,
                    scored.baseline_median,
                    scored.robust_sigma,
                    240,
                );
                feeds_ok.push("FDSN_MINISEED_IU.KONO".into());
                waveform = Some(scored);
            }
            Err(e) => {
                let mut g = snapshot.lock().unwrap();
                g.push_log(format!("miniSEED decode error: {e}"));
            }
        },
        Ok(_) => {}
        Err(d) => diags.push(d),
    }

    let report = SeismoReport {
        generated_at_utc: Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
        region: "Nordic/Fennoscandia".into(),
        events,
        waveform,
        feeds_succeeded: feeds_ok,
        diagnostics: diags,
    };

    let mut g = snapshot.lock().unwrap();
    if let Some(w) = &report.waveform {
        if w.shockwave_detected {
            g.alert_pulse_rev = g.alert_pulse_rev.wrapping_add(1);
            g.banner = Some(BannerMessage {
                level: "alert".into(),
                message: format!(
                    "SEISMIC SHOCKWAVE TRIGGER on {}.{} (peak={:.1}σ, STA/LTA={:.2})",
                    w.network, w.station, w.peak_sigma, w.max_sta_lta_ratio
                ),
                posted_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
            });
        }
        g.push_log(format!(
            "Kongsberg IU.KONO: {} samples @ {:.0}Hz | peak={:.2}σ STA/LTA={:.2}",
            w.n_samples, w.sample_rate_hz, w.peak_sigma, w.max_sta_lta_ratio
        ));
    }
    g.seismo = Some(report);
    if !trace_pts.is_empty() {
        g.seismo_trace = trace_pts;
    }
}

fn refresh_queue(data_dir: &Path, snapshot: &Arc<Mutex<HudSnapshot>>) {
    let db_path = data_dir.join("candidates.db");
    if !db_path.exists() {
        return;
    }
    if let Ok(store) = CandidateStore::open(&db_path) {
        if let Ok(raw) = store.poll(&CandidateFilter {
            limit: Some(250),
            min_surprise: None,
            domain: None,
            source: None,
        }) {
            let deduped = dedupe_latest_by_source(raw);
            let mut g = snapshot.lock().unwrap();
            // Auto-pin the highest-surprise artifact on first boot if none pinned yet
            if g.pinned_plate.is_none() {
                if let Some(first_art) = deduped.iter().find(|c| !c.artifact_paths.is_empty()) {
                    let p = first_art.artifact_paths[0].clone();
                    if std::path::Path::new(&p).exists() {
                        g.pinned_plate = Some(PinnedPlate {
                            path: p,
                            title: first_art.source_id.clone(),
                            subtitle: first_art.summary.clone(),
                            pinned_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
                        });
                    }
                }
            }
            g.candidates = deduped;
        }
    }
}

async fn run_inspect_fink(
    http: &AstroHttpClient,
    data_dir: &Path,
    object_id: &str,
    snapshot: &Arc<Mutex<HudSnapshot>>,
) {
    {
        let mut g = snapshot.lock().unwrap();
        g.busy_status = Some(format!("Fetching live Fink triplet {object_id}..."));
    }
    let conn = FinkTransientConnector::new(http.clone(), "Anomaly");
    match conn.fetch_triplet_cutout(object_id).await {
        Ok(cutout) => {
            let safe_id: String = object_id
                .chars()
                .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
                .collect();
            let artifacts = data_dir.join("artifacts");
            let _ = std::fs::create_dir_all(&artifacts);
            let out_path = artifacts.join(format!("{safe_id}_triplet.png"));
            if let Ok(meta) = render_triplet_png(
                &cutout.science,
                &cutout.reference,
                Some(&cutout.difference),
                &out_path,
                &TripletOptions::default(),
            ) {
                let triage =
                    score_difference_cutout(&cutout.difference, &TriagePolicy::default(), Some(8))
                        .ok();
                let coord = cutout.meta.as_ref().and_then(|m| m.coord);
                let subtitle = match &triage {
                    Some(t) => format!(
                        "diff-ROI SNR={:.2} | peak=({},{}) val={:+.1} | sharpness={:.2} | CR={}",
                        t.peak_snr,
                        t.peak_x,
                        t.peak_y,
                        t.peak_value,
                        t.sharpness_ratio,
                        t.likely_cosmic_ray
                    ),
                    None => "Live Fink [Science | Reference | Difference]".into(),
                };
                if let Some(t) = &triage {
                    if let Ok(store) = CandidateStore::open(data_dir.join("candidates.db")) {
                        let mut pkt = CandidatePacket::new(
                            object_id.to_string(),
                            "rubin_fink",
                            DomainTag::OpticalTransient,
                            SignalModality::Image2d,
                            Epoch::now(),
                            t.score.clone(),
                            format!("Fink live triplet {object_id} ({subtitle})"),
                        )
                        .with_coord(coord);
                        pkt.artifact_paths = vec![meta.path.clone()];
                        let _ = store.upsert(&pkt);
                    }
                }
                {
                    let mut g = snapshot.lock().unwrap();
                    g.pinned_plate = Some(PinnedPlate {
                        path: meta.path,
                        title: object_id.to_string(),
                        subtitle,
                        pinned_at_utc: Utc::now().format("%H:%M:%S UTC").to_string(),
                    });
                    g.active_tab = HudTab::SkyPlate;
                    g.compact_mode = false;
                    g.busy_status = None;
                    g.push_log(format!("Inspected live Fink triplet: {object_id}"));
                }
                refresh_queue(data_dir, snapshot);
            }
        }
        Err(diag) => {
            let mut g = snapshot.lock().unwrap();
            g.busy_status = None;
            g.push_log(format!(
                "Fink inspect {object_id} failed: {}",
                diag.root_cause
            ));
        }
    }
}

async fn run_hunt_tess(
    http: &AstroHttpClient,
    data_dir: &Path,
    tic_id: &str,
    sector: Option<u32>,
    bin_minutes: f64,
    snapshot: &Arc<Mutex<HudSnapshot>>,
) {
    {
        let mut g = snapshot.lock().unwrap();
        g.busy_status = Some(format!("Hunting MAST TESS FITS for {tic_id}..."));
    }
    let conn = MastTessConnector::new(http.clone());
    match conn.fetch_tess_lightcurve(tic_id, sector).await {
        Ok((product, raw_lc)) => {
            let n_raw = raw_lc.timestamps.len();
            let series = if bin_minutes.is_finite() && bin_minutes > 0.0 {
                bin_timeseries(&raw_lc, bin_minutes).unwrap_or(raw_lc)
            } else {
                raw_lc
            };
            let triage = score_timeseries(&series, &TriagePolicy::default());
            let plot_points = downsample_xy(&series.timestamps, &series.values, 360);

            if let Ok(store) = CandidateStore::open(data_dir.join("candidates.db")) {
                let sec = product
                    .sector
                    .map(|s| format!("S{s:02}"))
                    .unwrap_or_else(|| "S??".into());
                let pkt = CandidatePacket::new(
                    format!("{}-{}", product.tic_id.replace(' ', ""), sec),
                    "mast_tess_fits",
                    DomainTag::SingleTransitExoplanet,
                    SignalModality::TimeSeries,
                    Epoch::now(),
                    triage.score.clone(),
                    format!(
                        "MAST TESS {} ({sec}): {} dip(s), surprise={:.3}, SNR={:.2}",
                        product.tic_id,
                        triage.single_transit_dips.len(),
                        triage.score.surprise,
                        triage.score.snr
                    ),
                );
                let _ = store.upsert(&pkt);
            }

            {
                let mut g = snapshot.lock().unwrap();
                g.push_log(format!(
                    "TESS {} (S{:?}): {} dip(s), SNR={:.2}, sigma={:.0} ppm",
                    product.tic_id,
                    product.sector,
                    triage.single_transit_dips.len(),
                    triage.score.snr,
                    triage.robust_sigma * 1e6
                ));
                g.tess_hunt = Some(TessHuntView {
                    product,
                    n_raw_cadences: n_raw,
                    bin_minutes,
                    triage,
                    plot_points,
                });
                g.active_tab = HudTab::Tess;
                g.compact_mode = false;
                g.busy_status = None;
            }
            refresh_queue(data_dir, snapshot);
        }
        Err(diag) => {
            let mut g = snapshot.lock().unwrap();
            g.busy_status = None;
            g.push_log(format!("TESS hunt {tic_id} failed: {}", diag.root_cause));
        }
    }
}

async fn run_crossmatch(
    http: &AstroHttpClient,
    ra_deg: f64,
    dec_deg: f64,
    radius_arcsec: f64,
    snapshot: &Arc<Mutex<HudSnapshot>>,
) {
    let Ok(coord) = SkyCoord::new(ra_deg, dec_deg) else {
        return;
    };
    {
        let mut g = snapshot.lock().unwrap();
        g.busy_status = Some(format!(
            "Crossmatching {} (SIMBAD+Gaia+NED)...",
            coord.to_sexagesimal()
        ));
    }
    let report = crossmatch_all(http, coord, radius_arcsec).await;
    let mut g = snapshot.lock().unwrap();
    g.push_log(format!(
        "Crossmatch {}: {:?} ({} match(es))",
        coord.to_sexagesimal(),
        report.verdict,
        report.matches.len()
    ));
    g.last_crossmatch = Some(report);
    g.busy_status = None;
}

fn downsample_waveform(
    samples: &[f64],
    sr_hz: f64,
    median: f64,
    sigma: f64,
    max_pts: usize,
) -> Vec<(f64, f64)> {
    if samples.is_empty() || max_pts == 0 {
        return Vec::new();
    }
    let step = (samples.len() / max_pts).max(1);
    let inv_sig = 1.0 / sigma.max(1e-6);
    let mut out = Vec::with_capacity(max_pts);
    for (chunk_idx, chunk) in samples.chunks(step).enumerate() {
        // Keep peak deviation inside each bin so transient shockwaves never vanish on downsample
        let mut extreme = 0.0_f64;
        for &v in chunk {
            let z = (v - median) * inv_sig;
            if z.abs() > extreme.abs() {
                extreme = z;
            }
        }
        let t_sec = (chunk_idx * step) as f64 / sr_hz.max(0.1);
        out.push((t_sec, extreme.clamp(-12.0, 12.0)));
    }
    out
}

fn downsample_xy(xs: &[f64], ys: &[f64], max_pts: usize) -> Vec<(f64, f64)> {
    let n = xs.len().min(ys.len());
    if n == 0 || max_pts == 0 {
        return Vec::new();
    }
    let step = (n / max_pts).max(1);
    let mut out = Vec::with_capacity(max_pts);
    for i in (0..n).step_by(step) {
        let end = (i + step).min(n);
        // Preserve minimum flux inside each bucket so sharp transit dips stay razor-visible
        let mut min_idx = i;
        let mut min_v = ys[i];
        for (j, &val) in ys.iter().enumerate().take(end).skip(i) {
            if val < min_v {
                min_v = val;
                min_idx = j;
            }
        }
        out.push((xs[min_idx], min_v));
    }
    out
}
