//! Open Seismology & Infrasound Bolide Correlator (Phase 5 Module E).
//!
//! Queries standard FDSN (`fdsnws/event/1` and `fdsnws/dataselect/1`) endpoints across
//! EarthScope (`service.earthscope.org`), GEOFON (`geofon.gfz-potsdam.de`), USGS
//! (`earthquake.usgs.gov`), and UIB Norway EIDA (`eida.geo.uib.no`), decoding miniSEED
//! waveforms in 100% pure Rust and scoring impulsive seismic/infrasound shockwaves via
//! STA/LTA ratio and robust MAD burst amplitude.

use astro_core::miniseed::{parse_miniseed, MiniSeedTrace};
use astro_core::{
    AnomalyScore, CandidatePacket, DomainTag, Epoch, HonestDiagnostic, SignalModality,
};
use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::client::AstroHttpClient;

/// Parsed FDSN seismic/explosion/bolide event row (`format=text`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FdsnEvent {
    pub event_id: String,
    pub catalog: String,
    pub time_utc: String,
    pub latitude_deg: f64,
    pub longitude_deg: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub depth_km: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mag_type: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<f64>,
    pub location_name: String,
    pub event_type: String,
}

/// Shockwave / impulsive burst analysis over a decoded FDSN miniSEED waveform.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaveformShockwaveSummary {
    pub network: String,
    pub station: String,
    pub location: String,
    pub channel: String,
    pub start_utc: String,
    pub sample_rate_hz: f64,
    pub encoding: u8,
    pub n_records: usize,
    pub n_samples: usize,
    pub duration_secs: f64,
    pub baseline_median: f64,
    pub robust_sigma: f64,
    pub peak_sigma: f64,
    pub peak_offset_secs: f64,
    pub max_sta_lta_ratio: f64,
    pub shockwave_detected: bool,
    pub surprise: f64,
    pub flags: Vec<String>,
}

/// Combined FDSN Seismology & Bolide Correlator report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SeismoReport {
    pub generated_at_utc: String,
    pub region: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub events: Vec<FdsnEvent>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub waveform: Option<WaveformShockwaveSummary>,
    pub feeds_succeeded: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<HonestDiagnostic>,
}

/// Acoustic airburst travel-time window (in seconds) for a bolide at `distance_km`
/// (stratospheric/tropospheric celerity `0.28 – 0.34 km/s`, nominal `0.31 km/s`).
pub fn acoustic_bolide_arrival_window_secs(distance_km: f64) -> (f64, f64) {
    let d = distance_km.max(0.0);
    let fast = d / 0.34;
    let slow = d / 0.28;
    ((fast * 10.0).round() / 10.0, (slow * 10.0).round() / 10.0)
}

/// Connector for public FDSN event catalogs and miniSEED waveform dataselect servers.
#[derive(Debug, Clone)]
pub struct FdsnSeismoConnector {
    client: AstroHttpClient,
}

impl FdsnSeismoConnector {
    pub fn new(client: AstroHttpClient) -> Self {
        Self { client }
    }

    /// Fetch recent seismic/explosion events from GEOFON (Nordic/Europe) and/or USGS (global).
    pub async fn fetch_events(
        &self,
        nordic_only: bool,
        min_magnitude: f64,
        limit: usize,
    ) -> (Vec<FdsnEvent>, Vec<String>, Vec<HonestDiagnostic>) {
        let cap = limit.clamp(1, 25);
        let min_mag = min_magnitude.clamp(0.0, 9.0);

        let geofon_url = if nordic_only {
            format!(
                "https://geofon.gfz-potsdam.de/fdsnws/event/1/query?minlatitude=55&maxlatitude=72&minlongitude=0&maxlongitude=32&minmagnitude={min_mag:.1}&limit={cap}&format=text"
            )
        } else {
            format!(
                "https://geofon.gfz-potsdam.de/fdsnws/event/1/query?minmagnitude={min_mag:.1}&limit={cap}&format=text"
            )
        };

        let usgs_url = if nordic_only {
            format!(
                "https://earthquake.usgs.gov/fdsnws/event/1/query?minlatitude=55&maxlatitude=72&minlongitude=0&maxlongitude=32&minmagnitude={min_mag:.1}&limit={cap}&format=text"
            )
        } else {
            format!(
                "https://earthquake.usgs.gov/fdsnws/event/1/query?minmagnitude={min_mag:.1}&limit={cap}&format=text"
            )
        };

        let (gfz_res, usgs_res) = tokio::join!(
            self.client.get_text(
                "geofon_fdsn_event",
                &geofon_url,
                "GEOFON FDSN event service unavailable; USGS FDSN runs independently.",
            ),
            self.client.get_text(
                "usgs_fdsn_event",
                &usgs_url,
                "USGS FDSN event service unavailable; GEOFON FDSN runs independently.",
            ),
        );

        let mut events = Vec::new();
        let mut succeeded = Vec::new();
        let mut diags = Vec::new();

        match gfz_res {
            Ok(txt) => {
                succeeded.push("GEOFON_FDSN".to_string());
                events.extend(Self::parse_fdsn_event_text(&txt, "GEOFON"));
            }
            Err(d) if d.http_status == Some(204) => {
                // FDSN returns HTTP 204 No Content when zero events match the filter
                succeeded.push("GEOFON_FDSN".to_string());
            }
            Err(d) => diags.push(d),
        }

        match usgs_res {
            Ok(txt) => {
                succeeded.push("USGS_FDSN".to_string());
                events.extend(Self::parse_fdsn_event_text(&txt, "USGS"));
            }
            Err(d) if d.http_status == Some(204) => {
                succeeded.push("USGS_FDSN".to_string());
            }
            Err(d) => diags.push(d),
        }

        events.sort_by(|a, b| b.time_utc.cmp(&a.time_utc));
        events.truncate(cap);
        (events, succeeded, diags)
    }

    /// Fetch and decode a live FDSN miniSEED waveform (defaults to EarthScope `IU.KONO.00.BHZ`
    /// in Kongsberg, Norway — 70 km west of Oslo) and score for impulsive shockwaves.
    pub async fn fetch_and_score_waveform(
        &self,
        network: &str,
        station: &str,
        location: &str,
        channel: &str,
        start_utc: Option<&str>,
        duration_secs: u64,
    ) -> Result<WaveformShockwaveSummary, HonestDiagnostic> {
        let dur = duration_secs.clamp(15, 300);
        let (start_s, end_s) = match start_utc {
            Some(s) if !s.trim().is_empty() => {
                let parsed = chrono::DateTime::parse_from_rfc3339(s.trim())
                    .or_else(|_| chrono::DateTime::parse_from_rfc3339(&format!("{}Z", s.trim())))
                    .map_err(|e| HonestDiagnostic {
                        upstream: "fdsn_dataselect".into(),
                        http_status: None,
                        root_cause: format!("invalid start_utc '{s}': {e}"),
                        retry_after_secs: None,
                        fallback_hint: Some("Use ISO-8601 UTC like '2026-12-18T01:00:00Z'.".into()),
                    })?;
                let end = parsed + Duration::seconds(dur as i64);
                (
                    parsed.format("%Y-%m-%dT%H:%M:%S").to_string(),
                    end.format("%Y-%m-%dT%H:%M:%S").to_string(),
                )
            }
            _ => {
                // Request a recent window (15 minutes ago) so real-time station ringbuffers are populated
                let end = Utc::now() - Duration::minutes(15);
                let start = end - Duration::seconds(dur as i64);
                (
                    start.format("%Y-%m-%dT%H:%M:%S").to_string(),
                    end.format("%Y-%m-%dT%H:%M:%S").to_string(),
                )
            }
        };

        let loc_param = if location.trim().is_empty() {
            "--"
        } else {
            location.trim()
        };
        let qs = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("net", network.trim())
            .append_pair("sta", station.trim())
            .append_pair("loc", loc_param)
            .append_pair("cha", channel.trim())
            .append_pair("starttime", &start_s)
            .append_pair("endtime", &end_s)
            .finish();

        let mirrors = [
            (
                "earthscope_fdsn_dataselect",
                format!("https://service.earthscope.org/fdsnws/dataselect/1/query?{qs}"),
            ),
            (
                "uib_norway_eida_dataselect",
                format!("https://eida.geo.uib.no/fdsnws/dataselect/1/query?{qs}"),
            ),
            (
                "geofon_fdsn_dataselect",
                format!("https://geofon.gfz-potsdam.de/fdsnws/dataselect/1/query?{qs}"),
            ),
        ];

        let mut last_err = None;
        for (label, url) in mirrors {
            match self
                .client
                .get_bytes(
                    label,
                    &url,
                    "Trying next FDSN dataselect mirror (EarthScope -> UIB Norway EIDA -> GEOFON).",
                )
                .await
            {
                Ok(bytes) if bytes.len() >= 128 => {
                    let trace = parse_miniseed(&bytes).map_err(|e| HonestDiagnostic {
                        upstream: label.to_string(),
                        http_status: Some(200),
                        root_cause: format!("failed decoding miniSEED from {label}: {e}"),
                        retry_after_secs: None,
                        fallback_hint: None,
                    })?;
                    return Ok(score_miniseed_shockwave(&trace));
                }
                Ok(_) => {
                    last_err = Some(HonestDiagnostic {
                        upstream: label.to_string(),
                        http_status: Some(204),
                        root_cause: format!(
                            "no miniSEED data returned for {network}.{station}.{loc_param}.{channel} [{start_s}..{end_s}]"
                        ),
                        retry_after_secs: None,
                        fallback_hint: Some(
                            "Try station IU.KONO.00.BHZ or shift start_utc earlier by 15-30 minutes."
                                .into(),
                        ),
                    });
                }
                Err(d) => last_err = Some(d),
            }
        }

        Err(last_err.unwrap_or(HonestDiagnostic {
            upstream: "fdsn_dataselect".into(),
            http_status: None,
            root_cause: "all FDSN dataselect mirrors returned no data".into(),
            retry_after_secs: Some(30),
            fallback_hint: None,
        }))
    }

    /// Parse standard FDSN `fdsnws/event/1` pipe-delimited `format=text` rows.
    pub fn parse_fdsn_event_text(raw: &str, catalog: &str) -> Vec<FdsnEvent> {
        let mut out = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            let cols: Vec<&str> = trimmed.split('|').map(str::trim).collect();
            if cols.len() < 13 {
                continue;
            }
            let (Ok(lat), Ok(lon)) = (cols[2].parse::<f64>(), cols[3].parse::<f64>()) else {
                continue;
            };
            let event_type = cols
                .get(13)
                .copied()
                .filter(|s| !s.is_empty())
                .unwrap_or("earthquake")
                .to_string();
            out.push(FdsnEvent {
                event_id: cols[0].to_string(),
                catalog: catalog.to_string(),
                time_utc: cols[1].to_string(),
                latitude_deg: lat,
                longitude_deg: lon,
                depth_km: cols[4].parse::<f64>().ok(),
                mag_type: (!cols[9].is_empty()).then(|| cols[9].to_string()),
                magnitude: cols[10].parse::<f64>().ok(),
                location_name: cols[12].to_string(),
                event_type,
            });
        }
        out
    }

    /// Convert a scored waveform into a `CandidatePacket` (`DomainTag::TerrestrialSensor`).
    pub fn waveform_to_candidate(w: &WaveformShockwaveSummary) -> CandidatePacket {
        let mut pkt = CandidatePacket::new(
            format!("FDSN-{}-{}-{}", w.network, w.station, w.channel),
            "fdsn_seismo_bolide",
            DomainTag::TerrestrialSensor,
            SignalModality::TimeSeries,
            Epoch::now(),
            AnomalyScore {
                surprise: w.surprise,
                snr: w.peak_sigma,
                detector: "fdsn_stalta_bolide_v1".to_string(),
                flags: w.flags.clone(),
            },
            format!(
                "FDSN {}.{}.{} ({:.0}s @ {:.0}Hz): peak={:.1}σ, STA/LTA={:.2}, shockwave={}",
                w.network,
                w.station,
                w.channel,
                w.duration_secs,
                w.sample_rate_hz,
                w.peak_sigma,
                w.max_sta_lta_ratio,
                w.shockwave_detected
            ),
        );
        pkt.metrics = json!(w);
        pkt
    }
}

/// Pure-function STA/LTA + robust MAD impulsive seismic / infrasound shockwave detector.
pub fn score_miniseed_shockwave(trace: &MiniSeedTrace) -> WaveformShockwaveSummary {
    let n = trace.samples.len();
    let sr = trace.sample_rate_hz.max(0.1);
    let duration_secs = (n as f64) / sr;

    let mut sorted = trace.samples.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = sorted[sorted.len() / 2];

    let mut devs: Vec<f64> = trace.samples.iter().map(|&v| (v - median).abs()).collect();
    let mut devs_sorted = devs.clone();
    devs_sorted.sort_by(|a, b| a.total_cmp(b));
    let sigma = (devs_sorted[devs_sorted.len() / 2] * 1.4826).max(1e-6);

    let mut peak_idx = 0usize;
    let mut peak_dev = 0.0_f64;
    for (i, &d) in devs.iter().enumerate() {
        if d > peak_dev {
            peak_dev = d;
            peak_idx = i;
        }
    }
    let peak_sigma = peak_dev / sigma;
    let peak_offset_secs = peak_idx as f64 / sr;

    // Classic seismology STA/LTA ratio (short window ~1.0s, long window ~10.0s)
    let sta_n = (sr * 1.0).round().clamp(3.0, 200.0) as usize;
    let lta_n = (sr * 10.0).round().clamp((sta_n * 3) as f64, 2000.0) as usize;
    let mut max_sta_lta = 1.0_f64;
    if n > lta_n + sta_n {
        // Prefix sums over |x - median| for O(N) STA/LTA
        let mut prefix = Vec::with_capacity(n + 1);
        prefix.push(0.0_f64);
        for &d in &devs {
            prefix.push(prefix.last().unwrap() + d);
        }
        for i in lta_n..=(n - sta_n) {
            let lta = (prefix[i] - prefix[i - lta_n]) / lta_n as f64;
            let sta = (prefix[i + sta_n] - prefix[i]) / sta_n as f64;
            let ratio = sta / lta.max(sigma * 0.25);
            if ratio > max_sta_lta {
                max_sta_lta = ratio;
            }
        }
    }
    // Keep `devs` used cleanly
    let _ = &mut devs;

    let mut flags = Vec::new();
    let shockwave_detected = max_sta_lta >= 4.0 && peak_sigma >= 6.0;
    if shockwave_detected {
        flags.push("impulsive_shockwave_trigger".to_string());
    }
    if peak_sigma >= 8.0 {
        flags.push(format!("high_amplitude_burst:{peak_sigma:.1}sigma"));
    }
    if max_sta_lta >= 3.0 {
        flags.push(format!("elevated_sta_lta:{max_sta_lta:.2}"));
    }

    let surprise = (0.55 * ((max_sta_lta - 1.0).max(0.0) / 6.0).tanh()
        + 0.45 * (peak_sigma / 12.0).tanh())
    .clamp(0.0, 1.0);

    WaveformShockwaveSummary {
        network: trace.network.clone(),
        station: trace.station.clone(),
        location: trace.location.clone(),
        channel: trace.channel.clone(),
        start_utc: trace.start_utc.clone(),
        sample_rate_hz: sr,
        encoding: trace.encoding,
        n_records: trace.n_records,
        n_samples: n,
        duration_secs: round2(duration_secs),
        baseline_median: round2(median),
        robust_sigma: round2(sigma),
        peak_sigma: round2(peak_sigma),
        peak_offset_secs: round2(peak_offset_secs),
        max_sta_lta_ratio: round2(max_sta_lta),
        shockwave_detected,
        surprise: round3(surprise),
        flags,
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_geofon_and_usgs_fdsn_event_fixtures() {
        let fixture = "\
#EventID|Time|Latitude|Longitude|Depth/km|Author|Catalog|Contributor|ContributorID|MagType|Magnitude|MagAuthor|EventLocationName|EventType
gfz2026qfvm|2026-08-19T21:06:49.57|66.839|13.044|10.0|||GFZ|gfz2026qfvm|mb|4.46||Northern Norway|earthquake
gfz2024sizg|2024-09-18T01:29:24.71|56.486|31.659|0.0|||GFZ|gfz2024sizg|ML|3.6||Baltics|explosion
";
        let events = FdsnSeismoConnector::parse_fdsn_event_text(fixture, "GEOFON");
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].event_id, "gfz2026qfvm");
        assert_eq!(events[0].location_name, "Northern Norway");
        assert_eq!(events[1].event_type, "explosion");
        let (fast, slow) = acoustic_bolide_arrival_window_secs(62.0);
        assert!(fast > 180.0 && slow < 230.0);
    }

    #[test]
    fn sta_lta_detects_bolide_shockwave_burst_above_quiet_noise() {
        let mut samples = Vec::with_capacity(600);
        for i in 0..600 {
            let noise = ((i as f64 * 1.37).sin()) * 10.0;
            let burst = if (400..425).contains(&i) {
                250.0 * (((i - 400) as f64) * 0.7).sin()
            } else {
                0.0
            };
            samples.push(1000.0 + noise + burst);
        }
        let trace = MiniSeedTrace {
            network: "IU".into(),
            station: "KONO".into(),
            location: "00".into(),
            channel: "BHZ".into(),
            start_utc: "2026-12-18T01:00:00Z".into(),
            sample_rate_hz: 20.0,
            encoding: 11,
            n_records: 2,
            samples,
        };
        let scored = score_miniseed_shockwave(&trace);
        assert!(scored.shockwave_detected);
        assert!(scored.max_sta_lta_ratio >= 4.0);
        assert!(scored.peak_sigma >= 10.0);
        assert!(scored.surprise > 0.7);
    }
}
