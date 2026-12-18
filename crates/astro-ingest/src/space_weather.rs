//! Space Weather & Fennoscandian Magnetometer Nowcaster (Phase 5 Module C).
//!
//! Combines NOAA SWPC live 1-minute L1 solar wind (`rtsw_mag_1m.json` + `rtsw_wind_1m.json` +
//! planetary Kp) with Northern European INTERMAGNET ground magnetometers (`ABK` Abisko, `SOD`
//! Sodankylä, `NUR` Nurmijärvi, `LER` Lerwick) to detect sharp southward IMF `Bz` turnings and
//! steep local `|dB/dt|` substorm onsets without waiting on lagging 3-hour Kp indices.

use astro_core::{
    AnomalyScore, CandidatePacket, DomainTag, Epoch, HonestDiagnostic, SignalModality,
};
use chrono::{Duration, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::client::AstroHttpClient;

/// Real-time L1 interplanetary magnetic field sample (SWFO-L1 / DSCOVR / ACE).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolarWindMagSample {
    pub time_tag: String,
    pub source: String,
    pub bt_nt: f64,
    pub bx_gsm_nt: Option<f64>,
    pub by_gsm_nt: Option<f64>,
    pub bz_gsm_nt: f64,
}

/// Real-time L1 solar wind plasma sample.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SolarWindPlasmaSample {
    pub time_tag: String,
    pub source: String,
    pub speed_kms: f64,
    pub density_pcm3: Option<f64>,
    pub temperature_k: Option<f64>,
}

/// Latest 3-hour planetary K-index reading.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanetaryKpSample {
    pub time_tag: String,
    pub kp: f64,
}

/// Summary of Fennoscandian INTERMAGNET ground magnetometer activity (`dB/dt` substorm metric).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GroundMagnetometerSummary {
    pub station: String,
    pub station_name: String,
    pub latitude_deg: f64,
    pub latest_time_utc: String,
    pub n_samples: usize,
    pub latest_h_nt: f64,
    pub baseline_h_nt: f64,
    pub delta_h_nt: f64,
    pub latest_db_dt_nt_min: f64,
    pub max_abs_db_dt_60m_nt_min: f64,
}

/// High-level substorm & aurora nowcast alert tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpaceWeatherAlertLevel {
    Quiet,
    Unsettled,
    AuroraWatch,
    SubstormAlert,
    SevereGeomagneticStorm,
}

impl SpaceWeatherAlertLevel {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Quiet => "quiet",
            Self::Unsettled => "unsettled",
            Self::AuroraWatch => "aurora_watch",
            Self::SubstormAlert => "substorm_alert",
            Self::SevereGeomagneticStorm => "severe_geomagnetic_storm",
        }
    }
}

/// Complete Space Weather & Fennoscandian Aurora Nowcast report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpaceWeatherReport {
    pub generated_at_utc: String,
    pub alert_level: SpaceWeatherAlertLevel,
    pub kiosk_alert_recommended: bool,
    pub surprise: f64,
    pub flags: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_mag: Option<SolarWindMagSample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub min_bz_60m_nt: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_plasma: Option<SolarWindPlasmaSample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_kp: Option<PlanetaryKpSample>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magnetometer: Option<GroundMagnetometerSummary>,
    pub feeds_succeeded: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<HonestDiagnostic>,
}

/// Supported Nordic / Fennoscandian INTERMAGNET stations.
pub fn resolve_nordic_station(code: &str) -> anyhow::Result<(&'static str, &'static str, f64)> {
    match code.trim().to_ascii_uppercase().as_str() {
        "" | "ABK" => Ok(("ABK", "Abisko (Arctic Scandinavia)", 68.36)),
        "SOD" => Ok(("SOD", "Sodankylä (Finnish Lapland)", 67.37)),
        "NUR" => Ok(("NUR", "Nurmijärvi (60.5°N Oslo-band)", 60.51)),
        "LER" => Ok(("LER", "Lerwick (60.1°N Oslo-band)", 60.13)),
        other => anyhow::bail!(
            "unsupported Nordic INTERMAGNET station '{other}' (supported: ABK, SOD, NUR, LER)"
        ),
    }
}

/// Connector for live Space Weather & Fennoscandian Magnetometer nowcasting.
#[derive(Debug, Clone)]
pub struct SpaceWeatherConnector {
    client: AstroHttpClient,
}

impl SpaceWeatherConnector {
    pub fn new(client: AstroHttpClient) -> Self {
        Self { client }
    }

    /// Fetch NOAA SWPC L1 solar wind (mag + plasma + Kp) and Nordic INTERMAGNET magnetometer in parallel.
    pub async fn fetch_nowcast(&self, station_code: &str) -> anyhow::Result<SpaceWeatherReport> {
        let (code, station_name, lat) = resolve_nordic_station(station_code)?;
        let yesterday = (Utc::now() - Duration::days(1))
            .format("%Y-%m-%d")
            .to_string();
        let iaga_url = format!(
            "https://imag-data.bgs.ac.uk/GIN_V1/GINServices?Request=GetData&observatoryIagaCode={code}&dataStartDate={yesterday}&dataDuration=2&samplesPerDay=minute&publicationState=adj-or-rep&format=iaga2002"
        );

        let (mag_res, wind_res, kp_res, iaga_res) = tokio::join!(
            self.client.get_text(
                "noaa_swpc_rtsw_mag",
                "https://services.swpc.noaa.gov/json/rtsw/rtsw_mag_1m.json",
                "NOAA SWPC RTSW magnetometer feed unavailable; retry in 30s.",
            ),
            self.client.get_text(
                "noaa_swpc_rtsw_wind",
                "https://services.swpc.noaa.gov/json/rtsw/rtsw_wind_1m.json",
                "NOAA SWPC RTSW solar wind plasma feed unavailable; retry in 30s.",
            ),
            self.client.get_text(
                "noaa_swpc_kp",
                "https://services.swpc.noaa.gov/products/noaa-planetary-k-index.json",
                "NOAA SWPC planetary Kp feed unavailable.",
            ),
            self.client.get_text(
                "bgs_intermagnet_nordic",
                &iaga_url,
                "BGS INTERMAGNET Nordic station unavailable; try station='ABK', 'SOD', or 'LER'.",
            ),
        );

        let mut succeeded = Vec::new();
        let mut diagnostics = Vec::new();

        let (latest_mag, min_bz_60m_nt) = match mag_res {
            Ok(txt) => match Self::parse_rtsw_mag(&txt) {
                Ok((latest, min_bz)) => {
                    succeeded.push("NOAA_SWPC_MAG".to_string());
                    (Some(latest), Some(min_bz))
                }
                Err(e) => {
                    diagnostics.push(HonestDiagnostic {
                        upstream: "noaa_swpc_rtsw_mag".into(),
                        http_status: Some(200),
                        root_cause: format!("failed parsing RTSW mag JSON: {e}"),
                        retry_after_secs: None,
                        fallback_hint: None,
                    });
                    (None, None)
                }
            },
            Err(d) => {
                diagnostics.push(d);
                (None, None)
            }
        };

        let latest_plasma = match wind_res {
            Ok(txt) => match Self::parse_rtsw_wind(&txt) {
                Ok(sample) => {
                    succeeded.push("NOAA_SWPC_WIND".to_string());
                    Some(sample)
                }
                Err(e) => {
                    diagnostics.push(HonestDiagnostic {
                        upstream: "noaa_swpc_rtsw_wind".into(),
                        http_status: Some(200),
                        root_cause: format!("failed parsing RTSW wind JSON: {e}"),
                        retry_after_secs: None,
                        fallback_hint: None,
                    });
                    None
                }
            },
            Err(d) => {
                diagnostics.push(d);
                None
            }
        };

        let latest_kp = match kp_res {
            Ok(txt) => match Self::parse_planetary_kp(&txt) {
                Ok(sample) => {
                    succeeded.push("NOAA_SWPC_KP".to_string());
                    Some(sample)
                }
                Err(e) => {
                    diagnostics.push(HonestDiagnostic {
                        upstream: "noaa_swpc_kp".into(),
                        http_status: Some(200),
                        root_cause: format!("failed parsing planetary Kp JSON: {e}"),
                        retry_after_secs: None,
                        fallback_hint: None,
                    });
                    None
                }
            },
            Err(d) => {
                diagnostics.push(d);
                None
            }
        };

        let magnetometer = match iaga_res {
            Ok(txt) => match Self::parse_iaga2002(&txt, code, station_name, lat) {
                Ok(summary) => {
                    succeeded.push(format!("INTERMAGNET_{code}"));
                    Some(summary)
                }
                Err(e) => {
                    diagnostics.push(HonestDiagnostic {
                        upstream: "bgs_intermagnet_nordic".into(),
                        http_status: Some(200),
                        root_cause: format!("failed parsing IAGA-2002 for {code}: {e}"),
                        retry_after_secs: None,
                        fallback_hint: Some(
                            "Try station='ABK', 'SOD', or 'LER' if this observatory has a reporting lag.".into(),
                        ),
                    });
                    None
                }
            },
            Err(d) => {
                diagnostics.push(d);
                None
            }
        };

        let (alert_level, surprise, flags, kiosk_alert_recommended) = assess_space_weather(
            latest_mag.as_ref(),
            min_bz_60m_nt,
            latest_plasma.as_ref(),
            latest_kp.as_ref(),
            magnetometer.as_ref(),
        );

        Ok(SpaceWeatherReport {
            generated_at_utc: Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
            alert_level,
            kiosk_alert_recommended,
            surprise,
            flags,
            latest_mag,
            min_bz_60m_nt,
            latest_plasma,
            latest_kp,
            magnetometer,
            feeds_succeeded: succeeded,
            diagnostics,
        })
    }

    /// Parse NOAA SWPC `rtsw_mag_1m.json` (reverse-chronological list; prefers `active == true`).
    /// Returns `(latest_sample, min_bz_over_last_60_active_samples)`.
    pub fn parse_rtsw_mag(raw_json: &str) -> anyhow::Result<(SolarWindMagSample, f64)> {
        let rows: Vec<Value> = serde_json::from_str(raw_json)?;
        let mut active_samples = Vec::new();
        for row in &rows {
            let active = row["active"].as_bool().unwrap_or(true);
            let Some(bt) = row["bt"].as_f64().filter(|v| v.is_finite()) else {
                continue;
            };
            let Some(bz) = row["bz_gsm"].as_f64().filter(|v| v.is_finite()) else {
                continue;
            };
            let time_tag = row["time_tag"].as_str().unwrap_or("unknown").to_string();
            let source = row["source"].as_str().unwrap_or("L1").to_string();
            let sample = SolarWindMagSample {
                time_tag,
                source,
                bt_nt: round2(bt),
                bx_gsm_nt: row["bx_gsm"].as_f64().map(round2),
                by_gsm_nt: row["by_gsm"].as_f64().map(round2),
                bz_gsm_nt: round2(bz),
            };
            if active {
                active_samples.push(sample);
                if active_samples.len() >= 60 {
                    break;
                }
            }
        }
        anyhow::ensure!(
            !active_samples.is_empty(),
            "no active finite samples in rtsw_mag_1m.json"
        );
        let min_bz = active_samples
            .iter()
            .map(|s| s.bz_gsm_nt)
            .fold(f64::INFINITY, f64::min);
        Ok((active_samples.remove(0), round2(min_bz)))
    }

    /// Parse NOAA SWPC `rtsw_wind_1m.json` returning the freshest active solar wind plasma sample.
    pub fn parse_rtsw_wind(raw_json: &str) -> anyhow::Result<SolarWindPlasmaSample> {
        let rows: Vec<Value> = serde_json::from_str(raw_json)?;
        for row in &rows {
            let active = row["active"].as_bool().unwrap_or(true);
            if !active {
                continue;
            }
            let Some(speed) = row["proton_speed"]
                .as_f64()
                .filter(|v| v.is_finite() && *v > 0.0)
            else {
                continue;
            };
            return Ok(SolarWindPlasmaSample {
                time_tag: row["time_tag"].as_str().unwrap_or("unknown").to_string(),
                source: row["source"].as_str().unwrap_or("L1").to_string(),
                speed_kms: round1(speed),
                density_pcm3: row["proton_density"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(round2),
                temperature_k: row["proton_temperature"]
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .map(round1),
            });
        }
        anyhow::bail!("no active finite proton_speed in rtsw_wind_1m.json")
    }

    /// Parse NOAA SWPC `noaa-planetary-k-index.json` (supports both object-array and legacy row-array).
    pub fn parse_planetary_kp(raw_json: &str) -> anyhow::Result<PlanetaryKpSample> {
        let rows: Vec<Value> = serde_json::from_str(raw_json)?;
        for row in rows.iter().rev() {
            if let Some(obj) = row.as_object() {
                if let Some(kp) = obj.get("Kp").and_then(Value::as_f64) {
                    let time_tag = obj
                        .get("time_tag")
                        .and_then(Value::as_str)
                        .unwrap_or("unknown")
                        .to_string();
                    return Ok(PlanetaryKpSample {
                        time_tag,
                        kp: round2(kp),
                    });
                }
            } else if let Some(arr) = row.as_array() {
                if arr.len() >= 2 {
                    if let Some(kp) = arr[1]
                        .as_f64()
                        .or_else(|| arr[1].as_str().and_then(|s| s.parse::<f64>().ok()))
                    {
                        let time_tag = arr[0].as_str().unwrap_or("unknown").to_string();
                        return Ok(PlanetaryKpSample {
                            time_tag,
                            kp: round2(kp),
                        });
                    }
                }
            }
        }
        anyhow::bail!("no valid Kp entry in noaa-planetary-k-index.json")
    }

    /// Parse IAGA-2002 1-minute ground magnetometer text (`DATE TIME DOY X Y Z F`),
    /// skipping fill values (`>= 88888.0`), and compute baseline `H` and peak `|dB/dt|`.
    pub fn parse_iaga2002(
        raw_text: &str,
        station_code: &str,
        station_name: &str,
        latitude_deg: f64,
    ) -> anyhow::Result<GroundMagnetometerSummary> {
        let mut points: Vec<(String, f64)> = Vec::new();
        for line in raw_text.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty()
                || trimmed.starts_with('#')
                || trimmed.starts_with("DATE")
                || trimmed.ends_with('|')
            {
                continue;
            }
            let parts: Vec<&str> = trimmed.split_whitespace().collect();
            if parts.len() < 6 {
                continue;
            }
            let (Ok(c1), Ok(c2)) = (parts[3].parse::<f64>(), parts[4].parse::<f64>()) else {
                continue;
            };
            if c1.abs() >= 88_888.0 || c2.abs() >= 88_888.0 || !c1.is_finite() || !c2.is_finite() {
                continue;
            }
            // Horizontal magnetic field intensity H = sqrt(X^2 + Y^2) (or H directly if HDZ)
            let h = (c1 * c1 + c2 * c2).sqrt();
            let ts = format!("{}T{}Z", parts[0], parts[1].trim_end_matches(".000"));
            points.push((ts, h));
        }

        anyhow::ensure!(
            points.len() >= 2,
            "insufficient valid IAGA-2002 magnetometer samples (found {})",
            points.len()
        );

        let mut sorted_h: Vec<f64> = points.iter().map(|(_, h)| *h).collect();
        sorted_h.sort_by(|a, b| a.total_cmp(b));
        let baseline_h = sorted_h[sorted_h.len() / 2];

        let (latest_ts, latest_h) = points.last().cloned().unwrap();
        let prev_h = points[points.len() - 2].1;
        let latest_db_dt = latest_h - prev_h;

        let recent_start = points.len().saturating_sub(61);
        let mut max_abs_db_dt = 0.0_f64;
        for pair in points[recent_start..].windows(2) {
            let d = (pair[1].1 - pair[0].1).abs();
            if d > max_abs_db_dt {
                max_abs_db_dt = d;
            }
        }

        Ok(GroundMagnetometerSummary {
            station: station_code.to_string(),
            station_name: station_name.to_string(),
            latitude_deg,
            latest_time_utc: latest_ts,
            n_samples: points.len(),
            latest_h_nt: round1(latest_h),
            baseline_h_nt: round1(baseline_h),
            delta_h_nt: round1(latest_h - baseline_h),
            latest_db_dt_nt_min: round2(latest_db_dt),
            max_abs_db_dt_60m_nt_min: round2(max_abs_db_dt),
        })
    }

    /// Convert a Space Weather nowcast into a `CandidatePacket` for SQLite / Morning Digest persistence.
    pub fn to_candidate_packet(report: &SpaceWeatherReport) -> CandidatePacket {
        let station = report
            .magnetometer
            .as_ref()
            .map(|m| m.station.as_str())
            .unwrap_or("L1");
        let bz_str = report
            .latest_mag
            .as_ref()
            .map(|m| format!("Bz={:+.1}nT", m.bz_gsm_nt))
            .unwrap_or_else(|| "Bz=n/a".into());
        let v_str = report
            .latest_plasma
            .as_ref()
            .map(|p| format!("V={:.0}km/s", p.speed_kms))
            .unwrap_or_else(|| "V=n/a".into());
        let dbdt_str = report
            .magnetometer
            .as_ref()
            .map(|m| {
                format!(
                    "{}:max|dB/dt|={:.1}nT/m",
                    m.station, m.max_abs_db_dt_60m_nt_min
                )
            })
            .unwrap_or_else(|| "mag=n/a".into());
        let snr = report
            .magnetometer
            .as_ref()
            .map(|m| (m.max_abs_db_dt_60m_nt_min / 2.0).max(1.0))
            .unwrap_or(1.0);

        let mut pkt = CandidatePacket::new(
            format!("SWPC-{station}"),
            "space_weather_nowcaster",
            DomainTag::SpaceWeather,
            SignalModality::TimeSeries,
            Epoch::now(),
            AnomalyScore {
                surprise: report.surprise,
                snr: round2(snr),
                detector: "swpc_fennoscandia_nowcaster_v1".to_string(),
                flags: report.flags.clone(),
            },
            format!(
                "Space Weather [{}]: {} · {} · {}",
                report.alert_level.as_str(),
                bz_str,
                v_str,
                dbdt_str
            ),
        );
        pkt.metrics = json!({
            "alert_level": report.alert_level,
            "kiosk_alert_recommended": report.kiosk_alert_recommended,
            "min_bz_60m_nt": report.min_bz_60m_nt,
            "latest_mag": report.latest_mag,
            "latest_plasma": report.latest_plasma,
            "latest_kp": report.latest_kp,
            "magnetometer": report.magnetometer,
        });
        pkt
    }
}

/// Pure-function geomagnetic substorm & aurora alert scorer.
pub fn assess_space_weather(
    mag: Option<&SolarWindMagSample>,
    min_bz_60m: Option<f64>,
    plasma: Option<&SolarWindPlasmaSample>,
    kp: Option<&PlanetaryKpSample>,
    ground: Option<&GroundMagnetometerSummary>,
) -> (SpaceWeatherAlertLevel, f64, Vec<String>, bool) {
    let bz = min_bz_60m
        .or_else(|| mag.map(|m| m.bz_gsm_nt))
        .unwrap_or(0.0);
    let speed = plasma.map(|p| p.speed_kms).unwrap_or(350.0);
    let kp_val = kp.map(|k| k.kp).unwrap_or(0.0);
    let max_db_dt = ground.map(|g| g.max_abs_db_dt_60m_nt_min).unwrap_or(0.0);
    let abs_delta_h = ground.map(|g| g.delta_h_nt.abs()).unwrap_or(0.0);

    let mut flags = Vec::new();
    if bz <= -10.0 {
        flags.push(format!("strong_southward_bz:{bz:.1}nT"));
    } else if bz <= -5.0 {
        flags.push(format!("southward_bz:{bz:.1}nT"));
    }
    if speed >= 550.0 {
        flags.push(format!("fast_solar_wind:{speed:.0}kms"));
    }
    if max_db_dt >= 15.0 {
        flags.push(format!("steep_local_db_dt:{max_db_dt:.1}nT_min"));
    }
    if abs_delta_h >= 150.0 {
        flags.push(format!("electrojet_bay:{abs_delta_h:.0}nT"));
    }
    if kp_val >= 5.0 {
        flags.push(format!("geomagnetic_storm_kp:{kp_val:.1}"));
    }

    // Substorm & aurora scoring (prioritizes real-time Bz & local dB/dt over lagging 3-hr Kp)
    let bz_score = ((-bz).max(0.0) / 18.0).clamp(0.0, 1.0);
    let dbdt_score = (max_db_dt / 45.0).clamp(0.0, 1.0);
    let wind_score = ((speed - 350.0).max(0.0) / 400.0).clamp(0.0, 1.0);
    let kp_score = (kp_val / 8.0).clamp(0.0, 1.0);

    let surprise = round3(
        (0.38 * bz_score + 0.35 * dbdt_score + 0.17 * wind_score + 0.10 * kp_score).clamp(0.0, 1.0),
    );

    let level = if (bz <= -15.0 && max_db_dt >= 35.0) || kp_val >= 7.0 {
        SpaceWeatherAlertLevel::SevereGeomagneticStorm
    } else if (bz <= -10.0 && max_db_dt >= 15.0) || max_db_dt >= 30.0 || abs_delta_h >= 250.0 {
        SpaceWeatherAlertLevel::SubstormAlert
    } else if bz <= -6.0 || (bz <= -4.0 && speed >= 500.0) || max_db_dt >= 10.0 || kp_val >= 4.0 {
        SpaceWeatherAlertLevel::AuroraWatch
    } else if bz <= -2.5 || speed >= 450.0 || kp_val >= 3.0 {
        SpaceWeatherAlertLevel::Unsettled
    } else {
        SpaceWeatherAlertLevel::Quiet
    };

    let kiosk_alert = matches!(
        level,
        SpaceWeatherAlertLevel::AuroraWatch
            | SpaceWeatherAlertLevel::SubstormAlert
            | SpaceWeatherAlertLevel::SevereGeomagneticStorm
    );
    (level, surprise, flags, kiosk_alert)
}

fn round1(v: f64) -> f64 {
    (v * 10.0).round() / 10.0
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
    fn parses_live_swpc_and_abisko_iaga2002_fixtures() {
        let mag_json = r#"[
            {"time_tag":"2026-12-18T01:31:00","active":true,"source":"SOLAR1","bt":4.76,"bx_gsm":1.37,"by_gsm":4.54,"bz_gsm":-0.39},
            {"time_tag":"2026-12-18T01:30:00","active":true,"source":"SOLAR1","bt":5.10,"bx_gsm":1.10,"by_gsm":4.20,"bz_gsm":-2.15}
        ]"#;
        let (mag, min_bz) = SpaceWeatherConnector::parse_rtsw_mag(mag_json).unwrap();
        assert_eq!(mag.source, "SOLAR1");
        assert!((mag.bz_gsm_nt - (-0.39)).abs() < 1e-6);
        assert!((min_bz - (-2.15)).abs() < 1e-6);

        let wind_json = r#"[
            {"time_tag":"2026-12-18T01:32:00","active":true,"source":"SOLAR1","proton_speed":346.0,"proton_density":1.51,"proton_temperature":46939}
        ]"#;
        let wind = SpaceWeatherConnector::parse_rtsw_wind(wind_json).unwrap();
        assert!((wind.speed_kms - 346.0).abs() < 1e-6);
        assert!((wind.density_pcm3.unwrap() - 1.51).abs() < 1e-6);

        let kp_json = r#"[{"time_tag":"2026-12-17T18:00:00","Kp":0.33},{"time_tag":"2026-12-17T21:00:00","Kp":2.33}]"#;
        let kp = SpaceWeatherConnector::parse_planetary_kp(kp_json).unwrap();
        assert!((kp.kp - 2.33).abs() < 1e-6);

        let iaga = "\
 Format                 IAGA-2002                                    |
DATE       TIME         DOY     ABKX      ABKY      ABKZ      ABKF   |
2026-12-18 00:57:00.000 352     11164.90   2174.00  52499.10  53717.60
2026-12-18 00:58:00.000 352     11164.70   2173.90  52499.30  53717.80
2026-12-18 00:59:00.000 352     11164.10   2174.40  52499.60  53717.90
2026-12-18 01:00:00.000 352     99999.00  99999.00  99999.00  99999.00
";
        let g = SpaceWeatherConnector::parse_iaga2002(iaga, "ABK", "Abisko", 68.36).unwrap();
        assert_eq!(g.n_samples, 3);
        assert_eq!(g.latest_time_utc, "2026-12-18T00:59:00Z");
        assert!(g.max_abs_db_dt_60m_nt_min < 2.0);
    }

    #[test]
    fn flags_substorm_alert_on_southward_bz_and_steep_db_dt() {
        let mag = SolarWindMagSample {
            time_tag: "2026-12-18T02:00:00".into(),
            source: "SOLAR1".into(),
            bt_nt: 16.5,
            bx_gsm_nt: Some(2.0),
            by_gsm_nt: Some(-4.0),
            bz_gsm_nt: -13.4,
        };
        let wind = SolarWindPlasmaSample {
            time_tag: "2026-12-18T02:00:00".into(),
            source: "SOLAR1".into(),
            speed_kms: 620.0,
            density_pcm3: Some(8.4),
            temperature_k: Some(220_000.0),
        };
        let ground = GroundMagnetometerSummary {
            station: "ABK".into(),
            station_name: "Abisko".into(),
            latitude_deg: 68.36,
            latest_time_utc: "2026-12-18T02:00:00Z".into(),
            n_samples: 120,
            latest_h_nt: 10_850.0,
            baseline_h_nt: 11_165.0,
            delta_h_nt: -315.0,
            latest_db_dt_nt_min: -28.5,
            max_abs_db_dt_60m_nt_min: 34.2,
        };
        let (level, surprise, flags, kiosk) =
            assess_space_weather(Some(&mag), Some(-13.4), Some(&wind), None, Some(&ground));
        assert_eq!(level, SpaceWeatherAlertLevel::SubstormAlert);
        assert!(kiosk);
        assert!(surprise > 0.6);
        assert!(flags.iter().any(|f| f.starts_with("strong_southward_bz")));
        assert!(flags.iter().any(|f| f.starts_with("steep_local_db_dt")));
    }
}
