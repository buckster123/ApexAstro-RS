//! Rubin/ZTF Fink community broker transient connector.

use anyhow::Result;
use astro_core::{AnomalyScore, CandidatePacket, DomainTag, Epoch, SignalModality, SkyCoord};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::client::AstroHttpClient;
use crate::IngestSource;

/// Connector for the public Fink broker REST API (`https://api.fink-portal.org/api/v1/latests`).
#[derive(Debug, Clone)]
pub struct FinkTransientConnector {
    client: AstroHttpClient,
    /// Fink classification stream (e.g., `"Anomaly"`, `"Early SN Ia candidate"`, `"Solar System candidate"`).
    pub alert_class: String,
}

impl FinkTransientConnector {
    pub fn new(client: AstroHttpClient, alert_class: impl Into<String>) -> Self {
        Self {
            client,
            alert_class: alert_class.into(),
        }
    }

    /// Parse a Fink JSON alert list into compact `CandidatePacket`s (offline unit-testable).
    pub fn parse_alerts(raw_json: &str) -> Result<Vec<CandidatePacket>> {
        let rows: Vec<Value> = serde_json::from_str(raw_json)?;
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let source_id = row["i:objectId"]
                .as_str()
                .or_else(|| row["objectId"].as_str())
                .unwrap_or("unknown")
                .to_string();
            let ra = row["i:ra"].as_f64().or_else(|| row["ra"].as_f64());
            let dec = row["i:dec"].as_f64().or_else(|| row["dec"].as_f64());
            let coord = match (ra, dec) {
                (Some(r), Some(d)) => SkyCoord::new(r, d).ok(),
                _ => None,
            };
            let jd = row["i:jd"]
                .as_f64()
                .or_else(|| row["jd"].as_f64())
                .unwrap_or(2_460_000.5);
            let mag = row["i:magpsf"].as_f64().or_else(|| row["magpsf"].as_f64());
            let sigmapsf = row["i:sigmapsf"].as_f64().unwrap_or(0.1).max(0.01);
            let fink_class = row["v:classification"]
                .as_str()
                .unwrap_or("Unknown")
                .to_string();
            let anomaly_raw = row["d:anomaly_score"].as_f64();

            // Estimate SNR from photometry uncertainty (1.0857 / sigma_mag)
            let snr = (1.0857 / sigmapsf).clamp(0.0, 100.0);
            let surprise = anomaly_raw
                .map(|v| (1.0 / (1.0 + v.exp())).clamp(0.0, 1.0))
                .unwrap_or_else(|| (snr / 25.0).clamp(0.1, 0.95));

            let mut flags = vec![format!("fink_class:{fink_class}")];
            if fink_class.to_ascii_lowercase().contains("unknown")
                || fink_class.to_ascii_lowercase().contains("anomaly")
            {
                flags.push("unclassified_or_anomalous".to_string());
            }

            let summary = format!(
                "Fink transient {source_id} ({fink_class}) mag={}",
                mag.map(|m| format!("{m:.2}")).unwrap_or_else(|| "?".into())
            );
            let mut pkt = CandidatePacket::new(
                source_id,
                "rubin_fink",
                DomainTag::OpticalTransient,
                SignalModality::Image2d,
                Epoch::from_jd(jd),
                AnomalyScore {
                    surprise: (surprise * 1000.0).round() / 1000.0,
                    snr: (snr * 100.0).round() / 100.0,
                    detector: "fink_broker_ingest".to_string(),
                    flags,
                },
                summary,
            )
            .with_coord(coord);
            pkt.metrics = json!({
                "fink_class": fink_class,
                "magpsf": mag,
                "sigmapsf": sigmapsf,
                "fink_anomaly_score": anomaly_raw,
            });
            out.push(pkt);
        }
        Ok(out)
    }
}

#[async_trait]
impl IngestSource for FinkTransientConnector {
    fn name(&self) -> &str {
        "rubin_fink"
    }

    fn domain(&self) -> DomainTag {
        DomainTag::OpticalTransient
    }

    async fn fetch_candidates(&self, limit: usize) -> Result<Vec<CandidatePacket>> {
        let body = json!({
            "class": self.alert_class,
            "n": limit.clamp(1, 100),
        });
        let text = match self
            .client
            .post_json_text(
                "fink_ztf_portal",
                "https://api.ztf.fink-portal.org/api/v1/latests",
                &body,
                "Trying fallback api.fink-portal.org endpoint.",
            )
            .await
        {
            Ok(t) => t,
            Err(_) => self
                .client
                .post_json_text(
                    "fink_portal",
                    "https://api.fink-portal.org/api/v1/latests",
                    &body,
                    "Check Fink broker status at https://fink-portal.org or try class='Early SN Ia candidate'.",
                )
                .await
                .map_err(|d| {
                    anyhow::anyhow!("{} (http={:?}): {}", d.upstream, d.http_status, d.root_cause)
                })?,
        };
        Self::parse_alerts(&text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fink_alert_fixture() {
        let fixture = r#"[
            {
                "i:objectId": "ZTF26aaatest1",
                "i:ra": 150.1234,
                "i:dec": 2.3456,
                "i:jd": 2461380.75,
                "i:magpsf": 19.42,
                "i:sigmapsf": 0.08,
                "v:classification": "Anomaly",
                "d:anomaly_score": -1.8
            }
        ]"#;
        let cands = FinkTransientConnector::parse_alerts(fixture).unwrap();
        assert_eq!(cands.len(), 1);
        assert_eq!(cands[0].source_id, "ZTF26aaatest1");
        assert!(cands[0].score.surprise > 0.8);
        assert!(cands[0].coord.is_some());
    }
}
