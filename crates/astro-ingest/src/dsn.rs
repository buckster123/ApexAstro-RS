//! NASA Deep Space Network (DSN Now) & SatNOGS Telemetry Monitor (Phase 5 Module D).
//!
//! Fetches live dish lock states across Goldstone, Madrid, and Canberra from
//! `https://eyes.nasa.gov/dsn/data/dsn.xml` and recent open ground-station observations
//! from `https://network.satnogs.org/api/observations/`, flagging weak carrier power,
//! high wind loads, extreme deep-space links, and anomalous spacecraft passes.

use astro_core::{
    AnomalyScore, CandidatePacket, DomainTag, Epoch, HonestDiagnostic, SignalModality,
};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::client::AstroHttpClient;

/// Single live signal lock on a NASA Deep Space Network dish.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsnSignalLock {
    pub station: String,
    pub dish: String,
    pub activity: String,
    pub spacecraft: String,
    pub direction: String, // "downlink" | "uplink"
    pub active: bool,
    pub signal_type: String,
    pub band: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub data_rate_bps: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub power_dbm: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wind_speed_kmh: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub elevation_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtlt_sec: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub range_km: Option<f64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
}

/// Snapshot of the live NASA Deep Space Network.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DsnSnapshot {
    pub timestamp_ms: Option<i64>,
    pub stations_seen: Vec<String>,
    pub total_dishes: usize,
    pub active_links: Vec<DsnSignalLock>,
    pub standby_targets: Vec<String>,
}

/// Compact SatNOGS ground-station observation summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SatNogsObservation {
    pub id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub norad_cat_id: Option<u64>,
    pub station_name: String,
    pub start_utc: String,
    pub end_utc: String,
    pub status: String,
    pub waterfall_status: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub max_altitude_deg: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub transmitter: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub waterfall_url: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub flags: Vec<String>,
}

/// Combined NASA DSN + SatNOGS telemetry report.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpacecraftTelemetryReport {
    pub generated_at_utc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dsn: Option<DsnSnapshot>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub satnogs: Vec<SatNogsObservation>,
    pub feeds_succeeded: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<HonestDiagnostic>,
}

/// Connector for NASA DSN Now (`eyes.nasa.gov`) and SatNOGS (`network.satnogs.org`).
#[derive(Debug, Clone)]
pub struct SpacecraftTelemetryConnector {
    client: AstroHttpClient,
}

impl SpacecraftTelemetryConnector {
    pub fn new(client: AstroHttpClient) -> Self {
        Self { client }
    }

    /// Fetch live NASA DSN XML and/or recent SatNOGS ground-station observations in parallel.
    pub async fn fetch_report(
        &self,
        include_dsn: bool,
        include_satnogs: bool,
        norad_id: Option<u64>,
        satnogs_limit: usize,
    ) -> SpacecraftTelemetryReport {
        let now_iso = Utc::now().format("%Y-%m-%dT%H:%M:%SZ").to_string();
        let mut sat_url = format!(
            "https://network.satnogs.org/api/observations/?end={}&format=json",
            url::form_urlencoded::byte_serialize(now_iso.as_bytes()).collect::<String>()
        );
        if let Some(nid) = norad_id {
            sat_url.push_str(&format!("&satellite__norad_cat_id={nid}"));
        }

        let dsn_fut = async {
            if include_dsn {
                Some(
                    self.client
                        .get_text(
                            "nasa_dsn_now",
                            "https://eyes.nasa.gov/dsn/data/dsn.xml",
                            "NASA DSN Now XML feed unavailable; retry in 30s.",
                        )
                        .await,
                )
            } else {
                None
            }
        };

        let sat_fut = async {
            if include_satnogs {
                Some(
                    self.client
                        .get_text(
                            "satnogs_observations",
                            &sat_url,
                            "SatNOGS observations API unavailable or rate-limited; retry in 30s.",
                        )
                        .await,
                )
            } else {
                None
            }
        };

        let (dsn_raw, sat_raw) = tokio::join!(dsn_fut, sat_fut);

        let mut feeds_succeeded = Vec::new();
        let mut diagnostics = Vec::new();

        let dsn = match dsn_raw {
            Some(Ok(xml)) => match Self::parse_dsn_xml(&xml) {
                Ok(snap) => {
                    feeds_succeeded.push("NASA_DSN_NOW".to_string());
                    Some(snap)
                }
                Err(e) => {
                    diagnostics.push(HonestDiagnostic {
                        upstream: "nasa_dsn_now".into(),
                        http_status: Some(200),
                        root_cause: format!("failed parsing NASA DSN XML: {e}"),
                        retry_after_secs: None,
                        fallback_hint: None,
                    });
                    None
                }
            },
            Some(Err(d)) => {
                diagnostics.push(d);
                None
            }
            None => None,
        };

        let satnogs = match sat_raw {
            Some(Ok(json_txt)) => {
                match Self::parse_satnogs_observations(&json_txt, satnogs_limit) {
                    Ok(obs) => {
                        feeds_succeeded.push("SATNOGS".to_string());
                        obs
                    }
                    Err(e) => {
                        diagnostics.push(HonestDiagnostic {
                            upstream: "satnogs_observations".into(),
                            http_status: Some(200),
                            root_cause: format!("failed parsing SatNOGS JSON: {e}"),
                            retry_after_secs: None,
                            fallback_hint: None,
                        });
                        Vec::new()
                    }
                }
            }
            Some(Err(d)) => {
                diagnostics.push(d);
                Vec::new()
            }
            None => Vec::new(),
        };

        SpacecraftTelemetryReport {
            generated_at_utc: Utc::now().format("%Y-%m-%d %H:%M UTC").to_string(),
            dsn,
            satnogs,
            feeds_succeeded,
            diagnostics,
        }
    }

    /// Parse NASA DSN live XML (`https://eyes.nasa.gov/dsn/data/dsn.xml`) with zero external XML crates.
    pub fn parse_dsn_xml(xml: &str) -> anyhow::Result<DsnSnapshot> {
        anyhow::ensure!(
            xml.contains("<dsn"),
            "payload is not a NASA DSN XML document"
        );

        let mut timestamp_ms: Option<i64> = None;
        let mut stations_seen: Vec<String> = Vec::new();
        let mut current_station = "Unknown".to_string();
        let mut total_dishes = 0usize;

        struct DishState {
            station: String,
            name: String,
            activity: String,
            wind_speed: Option<f64>,
            elevation: Option<f64>,
            signals: Vec<DsnSignalLock>,
            target_ranges: std::collections::BTreeMap<String, (Option<f64>, Option<f64>)>,
            standby_targets: Vec<String>,
        }

        let mut cur_dish: Option<DishState> = None;
        let mut active_links = Vec::new();
        let mut standby_targets = Vec::new();

        let flush_dish = |dish_opt: &mut Option<DishState>,
                          active_links: &mut Vec<DsnSignalLock>,
                          standby_targets: &mut Vec<String>| {
            if let Some(d) = dish_opt.take() {
                let mut active_craft = std::collections::BTreeSet::new();
                for mut sig in d.signals {
                    if let Some((range_km, rtlt)) = d.target_ranges.get(&sig.spacecraft) {
                        sig.range_km = *range_km;
                        sig.rtlt_sec = *rtlt;
                    }
                    if sig.power_dbm.is_some_and(|p| p <= -145.0 && p > -400.0) {
                        sig.flags.push("ultra_weak_deep_space_carrier".to_string());
                    }
                    if sig.direction == "downlink" && sig.active && sig.data_rate_bps.is_none() {
                        sig.flags.push("unreported_or_nan_datarate".to_string());
                    }
                    if sig.wind_speed_kmh.is_some_and(|w| w >= 40.0) {
                        sig.flags.push("high_dish_wind_load".to_string());
                    }
                    if sig.rtlt_sec.is_some_and(|r| r >= 3600.0) {
                        sig.flags.push("outer_solar_system_link".to_string());
                    }
                    if sig.active {
                        active_craft.insert(sig.spacecraft.clone());
                        active_links.push(sig);
                    }
                }
                for t in d.standby_targets {
                    if t != "DSN" && !active_craft.contains(&t) && !standby_targets.contains(&t) {
                        standby_targets.push(t);
                    }
                }
            }
        };

        for raw_tag in extract_xml_tags(xml) {
            let trimmed = raw_tag.trim();
            if trimmed.starts_with("/dish") {
                flush_dish(&mut cur_dish, &mut active_links, &mut standby_targets);
                continue;
            }
            if let Some(rest) = trimmed.strip_prefix("station") {
                if rest.starts_with(char::is_whitespace) {
                    let friendly = xml_attr(rest, "friendlyName")
                        .or_else(|| xml_attr(rest, "name"))
                        .unwrap_or_else(|| "Unknown".to_string());
                    if timestamp_ms.is_none() {
                        timestamp_ms =
                            xml_attr(rest, "timeUTC").and_then(|s| s.parse::<i64>().ok());
                    }
                    if !stations_seen.contains(&friendly) {
                        stations_seen.push(friendly.clone());
                    }
                    current_station = friendly;
                }
            } else if let Some(rest) = trimmed.strip_prefix("dish") {
                if rest.starts_with(char::is_whitespace) {
                    flush_dish(&mut cur_dish, &mut active_links, &mut standby_targets);
                    total_dishes += 1;
                    cur_dish = Some(DishState {
                        station: current_station.clone(),
                        name: xml_attr(rest, "name").unwrap_or_else(|| "DSS?".into()),
                        activity: xml_attr(rest, "activity").unwrap_or_default(),
                        wind_speed: parse_opt_f64(xml_attr(rest, "windSpeed")),
                        elevation: parse_opt_f64(xml_attr(rest, "elevationAngle")),
                        signals: Vec::new(),
                        target_ranges: std::collections::BTreeMap::new(),
                        standby_targets: Vec::new(),
                    });
                }
            } else if let Some(rest) = trimmed
                .strip_prefix("downSignal")
                .or_else(|| trimmed.strip_prefix("upSignal"))
            {
                let direction = if trimmed.starts_with("downSignal") {
                    "downlink"
                } else {
                    "uplink"
                };
                if let Some(d) = cur_dish.as_mut() {
                    let active_flag = xml_attr(rest, "active")
                        .map(|v| v.eq_ignore_ascii_case("true"))
                        .unwrap_or(false);
                    let sig_type = xml_attr(rest, "signalType").unwrap_or_else(|| "none".into());
                    let active = active_flag
                        || (!sig_type.eq_ignore_ascii_case("none")
                            && !sig_type.is_empty()
                            && xml_attr(rest, "active").is_none());
                    let spacecraft =
                        xml_attr(rest, "spacecraft").unwrap_or_else(|| "UNKNOWN".into());
                    let power = parse_opt_f64(xml_attr(rest, "power")).filter(|p| *p > -450.0);
                    let data_rate = parse_opt_f64(xml_attr(rest, "dataRate")).filter(|r| *r > 0.0);
                    d.signals.push(DsnSignalLock {
                        station: d.station.clone(),
                        dish: d.name.clone(),
                        activity: d.activity.clone(),
                        spacecraft,
                        direction: direction.to_string(),
                        active,
                        signal_type: sig_type,
                        band: xml_attr(rest, "band").unwrap_or_else(|| "?".into()),
                        data_rate_bps: data_rate,
                        power_dbm: power,
                        wind_speed_kmh: d.wind_speed,
                        elevation_deg: d.elevation,
                        rtlt_sec: None,
                        range_km: None,
                        flags: Vec::new(),
                    });
                }
            } else if let Some(rest) = trimmed.strip_prefix("target") {
                if rest.starts_with(char::is_whitespace) {
                    if let Some(d) = cur_dish.as_mut() {
                        if let Some(name) = xml_attr(rest, "name") {
                            let range_km =
                                parse_opt_f64(xml_attr(rest, "downlegRange")).filter(|v| *v > 0.0);
                            let rtlt = parse_opt_f64(xml_attr(rest, "rtlt")).filter(|v| *v > 0.0);
                            d.target_ranges.insert(name.clone(), (range_km, rtlt));
                            d.standby_targets.push(name);
                        }
                    }
                }
            }
        }
        flush_dish(&mut cur_dish, &mut active_links, &mut standby_targets);

        Ok(DsnSnapshot {
            timestamp_ms,
            stations_seen,
            total_dishes,
            active_links,
            standby_targets,
        })
    }

    /// Parse SatNOGS `/api/observations/` JSON array into compact observation summaries.
    pub fn parse_satnogs_observations(
        raw_json: &str,
        limit: usize,
    ) -> anyhow::Result<Vec<SatNogsObservation>> {
        let rows: Vec<Value> = serde_json::from_str(raw_json)?;
        let cap = limit.clamp(1, 25);
        let mut out = Vec::with_capacity(cap.min(rows.len()));
        for row in rows.into_iter().take(cap) {
            let Some(id) = row["id"].as_u64() else {
                continue;
            };
            let status = row["status"].as_str().unwrap_or("unknown").to_string();
            let wf_status = row["waterfall_status"]
                .as_str()
                .unwrap_or("unknown")
                .to_string();
            let max_alt = row["max_altitude"]
                .as_f64()
                .filter(|v| v.is_finite())
                .map(|v| (v * 10.0).round() / 10.0);
            let wf_url = row["waterfall"].as_str().map(str::to_string);

            let mut flags = Vec::new();
            if status == "bad" && max_alt.is_some_and(|a| a >= 40.0) {
                flags.push("high_elevation_failed_pass".to_string());
            }
            if wf_url.is_some() {
                flags.push("waterfall_available".to_string());
            }

            out.push(SatNogsObservation {
                id,
                norad_cat_id: row["norad_cat_id"].as_u64(),
                station_name: row["station_name"]
                    .as_str()
                    .unwrap_or("unknown")
                    .to_string(),
                start_utc: row["start"].as_str().unwrap_or("").to_string(),
                end_utc: row["end"].as_str().unwrap_or("").to_string(),
                status,
                waterfall_status: wf_status,
                max_altitude_deg: max_alt,
                transmitter: row["transmitter_description"].as_str().map(str::to_string),
                waterfall_url: wf_url,
                flags,
            });
        }
        Ok(out)
    }

    /// Convert notable DSN active links and flagged SatNOGS passes into SQLite `CandidatePacket`s.
    pub fn to_candidate_packets(report: &SpacecraftTelemetryReport) -> Vec<CandidatePacket> {
        let mut out = Vec::new();
        if let Some(dsn) = &report.dsn {
            for link in &dsn.active_links {
                let mut surprise = 0.42_f64;
                if link
                    .flags
                    .iter()
                    .any(|f| f == "ultra_weak_deep_space_carrier")
                {
                    surprise += 0.22;
                }
                if link.flags.iter().any(|f| f == "unreported_or_nan_datarate") {
                    surprise += 0.14;
                }
                if link.flags.iter().any(|f| f == "outer_solar_system_link") {
                    surprise += 0.20;
                }
                if link.flags.iter().any(|f| f == "high_dish_wind_load") {
                    surprise += 0.10;
                }
                surprise = (surprise.clamp(0.0, 0.99) * 1000.0).round() / 1000.0;
                let snr = link
                    .power_dbm
                    .map(|p| ((p + 180.0) / 3.0).clamp(1.0, 60.0))
                    .unwrap_or(10.0);
                let rate_str = link
                    .data_rate_bps
                    .map(|r| {
                        if r < 1000.0 {
                            format!("{r:.0}bps")
                        } else {
                            format!("{:.1}kbps", r / 1000.0)
                        }
                    })
                    .unwrap_or_else(|| "rate=n/a".into());
                let pwr_str = link
                    .power_dbm
                    .map(|p| format!("{p:.0}dBm"))
                    .unwrap_or_else(|| "pwr=n/a".into());
                let mut pkt = CandidatePacket::new(
                    format!("DSN-{}-{}", link.dish, link.spacecraft),
                    "nasa_dsn_now",
                    DomainTag::SpacecraftTelemetry,
                    SignalModality::TimeSeries,
                    Epoch::now(),
                    AnomalyScore {
                        surprise,
                        snr: (snr * 100.0).round() / 100.0,
                        detector: "dsn_telemetry_monitor_v1".to_string(),
                        flags: link.flags.clone(),
                    },
                    format!(
                        "DSN {} ({}) {} {} {}-band {} {}",
                        link.dish,
                        link.station,
                        link.spacecraft,
                        link.direction,
                        link.band,
                        rate_str,
                        pwr_str
                    ),
                );
                pkt.metrics = serde_json::to_value(link).unwrap_or_default();
                out.push(pkt);
            }
        }
        for obs in &report.satnogs {
            if obs.flags.iter().any(|f| f == "high_elevation_failed_pass") {
                let mut pkt = CandidatePacket::new(
                    format!("SATNOGS-{}", obs.id),
                    "satnogs_network",
                    DomainTag::SpacecraftTelemetry,
                    SignalModality::Spectrogram,
                    Epoch::now(),
                    AnomalyScore {
                        surprise: 0.62,
                        snr: 5.0,
                        detector: "satnogs_anomaly_monitor_v1".to_string(),
                        flags: obs.flags.clone(),
                    },
                    format!(
                        "SatNOGS obs {} (NORAD {:?}) failed high-elevation pass ({:?}°) at {}",
                        obs.id, obs.norad_cat_id, obs.max_altitude_deg, obs.station_name
                    ),
                );
                pkt.metrics = json!(obs);
                out.push(pkt);
            }
        }
        out
    }
}

fn extract_xml_tags(xml: &str) -> Vec<&str> {
    let mut tags = Vec::new();
    let bytes = xml.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'<' {
            if let Some(end_rel) = xml[i + 1..].find('>') {
                tags.push(&xml[i + 1..i + 1 + end_rel]);
                i += end_rel + 2;
                continue;
            }
        }
        i += 1;
    }
    tags
}

fn xml_attr(tag_body: &str, name: &str) -> Option<String> {
    let needle = format!("{name}=\"");
    let start = tag_body.find(&needle)? + needle.len();
    let rest = &tag_body[start..];
    let end = rest.find('"')?;
    Some(rest[..end].to_string())
}

fn parse_opt_f64(raw: Option<String>) -> Option<f64> {
    let s = raw?;
    let t = s.trim();
    if t.is_empty() || t.eq_ignore_ascii_case("nan") {
        return None;
    }
    t.parse::<f64>().ok().filter(|v| v.is_finite())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_nasa_dsn_xml_and_flags_weak_carrier() {
        let fixture = r#"<dsn>
            <station name="gdscc" friendlyName="Goldstone" timeUTC="1797557755000" timeZoneOffset="-28800000.0"/>
            <dish name="DSS23" azimuthAngle="160" elevationAngle="58" windSpeed="8" activity="Spacecraft Telemetry, Tracking, and Command">
                <downSignal active="true" signalType="data" dataRate="8192" frequency="0" band="S" power="-110" spacecraft="KPLO" spacecraftID="-155"/>
                <target name="KPLO" id="155" uplegRange="384400" downlegRange="384400" rtlt="2.56"/>
            </dish>
            <dish name="DSS25" azimuthAngle="213" elevationAngle="35" windSpeed="8" activity="Spacecraft Telemetry, Tracking, and Command">
                <downSignal active="true" signalType="data" dataRate="NaN" frequency="0" band="X" power="-150" spacecraft="ORX" spacecraftID="-64"/>
                <target name="ORX" id="64" uplegRange="-1" downlegRange="-1" rtlt="-1"/>
            </dish>
            <dish name="DSS24" azimuthAngle="180" elevationAngle="90" windSpeed="8" activity="Spacecraft Telemetry, Tracking, and Command">
                <downSignal active="false" signalType="none" dataRate="0" frequency="0" band="K" power="-120" spacecraft="JWST" spacecraftID="-170"/>
                <target name="JWST" id="170" uplegRange="-1" downlegRange="-1" rtlt="-1"/>
            </dish>
        </dsn>"#;

        let snap = SpacecraftTelemetryConnector::parse_dsn_xml(fixture).unwrap();
        assert_eq!(snap.timestamp_ms, Some(1_797_557_755_000));
        assert_eq!(snap.total_dishes, 3);
        assert_eq!(snap.active_links.len(), 2);
        assert_eq!(snap.active_links[0].spacecraft, "KPLO");
        assert_eq!(snap.active_links[0].data_rate_bps, Some(8192.0));
        assert_eq!(snap.active_links[1].spacecraft, "ORX");
        assert!(snap.active_links[1].data_rate_bps.is_none());
        assert!(snap.active_links[1]
            .flags
            .contains(&"ultra_weak_deep_space_carrier".to_string()));
        assert!(snap.active_links[1]
            .flags
            .contains(&"unreported_or_nan_datarate".to_string()));
        assert_eq!(snap.standby_targets, vec!["JWST".to_string()]);
    }

    #[test]
    fn parses_live_satnogs_observations_fixture() {
        let fixture = r#"[
            {
                "id": 15678097,
                "start": "2026-12-18T01:26:59Z",
                "end": "2026-12-18T01:29:59Z",
                "norad_cat_id": 25984,
                "station_name": "PE0SAT-31",
                "status": "bad",
                "waterfall_status": "unknown",
                "transmitter_description": "CW",
                "max_altitude": 52.4,
                "waterfall": "https://s3.eu-central-1.wasabisys.com/satnogs-network/waterfall.png"
            }
        ]"#;
        let obs = SpacecraftTelemetryConnector::parse_satnogs_observations(fixture, 5).unwrap();
        assert_eq!(obs.len(), 1);
        assert_eq!(obs[0].norad_cat_id, Some(25984));
        assert!(obs[0]
            .flags
            .contains(&"high_elevation_failed_pass".to_string()));
        assert!(obs[0].flags.contains(&"waterfall_available".to_string()));
    }
}
