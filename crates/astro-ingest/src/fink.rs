//! Rubin/ZTF Fink community broker transient connector.

use anyhow::Result;
use astro_core::{
    AnomalyScore, CandidatePacket, DomainTag, Epoch, HonestDiagnostic, Image2D, SignalModality,
    SkyCoord,
};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::client::AstroHttpClient;
use crate::IngestSource;

/// Lightweight multi-epoch alert metadata fetched from Fink `/api/v1/objects`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FinkObjectMeta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coord: Option<SkyCoord>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_jd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub latest_magpsf: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub earliest_magpsf: Option<f64>,
    pub n_epochs: usize,
}

/// Live Science / Template (Reference) / Difference 2D cutouts fetched from Fink `/api/v1/cutouts`.
#[derive(Debug, Clone)]
pub struct FinkTripletCutout {
    pub object_id: String,
    pub science: Image2D,
    pub reference: Image2D,
    pub difference: Image2D,
    pub meta: Option<FinkObjectMeta>,
}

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

impl FinkTransientConnector {
    /// Parse a single Fink `/api/v1/cutouts` (`output-format: "array"`) JSON payload into `Image2D`.
    pub fn parse_cutout_array(raw_json: &str, expected_key: &str) -> Result<Image2D> {
        let val: Value = serde_json::from_str(raw_json)?;
        let rows = val
            .get(expected_key)
            .and_then(Value::as_array)
            .or_else(|| {
                val.as_object()
                    .and_then(|m| m.values().next())
                    .and_then(Value::as_array)
            })
            .ok_or_else(|| anyhow::anyhow!("Fink cutout JSON missing 2D array '{expected_key}'"))?;

        let height = rows.len();
        anyhow::ensure!(height > 0, "Fink cutout array is empty");
        let width = rows[0]
            .as_array()
            .map(Vec::len)
            .ok_or_else(|| anyhow::anyhow!("Fink cutout row 0 is not an array"))?;
        anyhow::ensure!(width > 0, "Fink cutout width is zero");

        let mut pixels = Vec::with_capacity(width * height);
        for row in rows {
            let cols = row
                .as_array()
                .ok_or_else(|| anyhow::anyhow!("malformed row in Fink cutout"))?;
            anyhow::ensure!(
                cols.len() == width,
                "inconsistent row width in Fink cutout ({} vs {width})",
                cols.len()
            );
            for cell in cols {
                pixels.push(cell.as_f64().unwrap_or(f64::NAN));
            }
        }
        Image2D::new(width, height, pixels)
    }

    async fn fetch_single_stamp(
        &self,
        object_id: &str,
        kind: &str,
        key: &str,
    ) -> Result<Image2D, HonestDiagnostic> {
        let body = json!({
            "objectId": object_id,
            "kind": kind,
            "output-format": "array",
        });
        let text = match self
            .client
            .post_json_text(
                "fink_ztf_cutouts",
                "https://api.ztf.fink-portal.org/api/v1/cutouts",
                &body,
                "Trying fallback api.fink-portal.org cutouts endpoint.",
            )
            .await
        {
            Ok(t) => t,
            Err(_) => {
                self.client
                    .post_json_text(
                        "fink_portal_cutouts",
                        "https://api.fink-portal.org/api/v1/cutouts",
                        &body,
                        "Verify the ZTF objectId exists in Fink or retry in 30s.",
                    )
                    .await?
            }
        };
        let trimmed = text.trim();
        if trimmed.is_empty() || trimmed == "{}" || trimmed == "[]" {
            return Err(HonestDiagnostic {
                upstream: "fink_ztf_cutouts".to_string(),
                http_status: Some(404),
                root_cause: format!(
                    "objectId '{object_id}' not found in Fink ZTF archive (empty {kind} cutout response)"
                ),
                retry_after_secs: None,
                fallback_hint: Some(
                    "Check that objectId is a valid ZTF alert ID (e.g. ZTF26acibmps).".into(),
                ),
            });
        }
        Self::parse_cutout_array(&text, key).map_err(|e| HonestDiagnostic {
            upstream: "fink_ztf_cutouts".to_string(),
            http_status: Some(200),
            root_cause: format!("failed parsing Fink {kind} cutout for '{object_id}': {e}"),
            retry_after_secs: None,
            fallback_hint: Some(
                "Check that objectId is a valid ZTF alert ID (e.g. ZTF26acibmps).".into(),
            ),
        })
    }

    /// Parse slim Fink `/api/v1/objects` JSON rows into `FinkObjectMeta` (offline unit-testable).
    pub fn parse_object_metadata(raw_json: &str) -> Result<FinkObjectMeta> {
        let rows: Vec<Value> = serde_json::from_str(raw_json)?;
        anyhow::ensure!(!rows.is_empty(), "Fink objects response was empty");
        let latest = &rows[0];
        let earliest = rows.last().unwrap_or(latest);
        let coord = match (
            latest["i:ra"].as_f64().or_else(|| latest["ra"].as_f64()),
            latest["i:dec"].as_f64().or_else(|| latest["dec"].as_f64()),
        ) {
            (Some(ra), Some(dec)) => SkyCoord::new(ra, dec).ok(),
            _ => None,
        };
        Ok(FinkObjectMeta {
            coord,
            latest_jd: latest["i:jd"].as_f64().or_else(|| latest["jd"].as_f64()),
            latest_magpsf: latest["i:magpsf"]
                .as_f64()
                .or_else(|| latest["magpsf"].as_f64()),
            earliest_magpsf: earliest["i:magpsf"]
                .as_f64()
                .or_else(|| earliest["magpsf"].as_f64()),
            n_epochs: rows.len(),
        })
    }

    /// Fetch slim coordinates and photometry history from Fink `/api/v1/objects`.
    pub async fn fetch_object_metadata(
        &self,
        object_id: &str,
    ) -> Result<FinkObjectMeta, HonestDiagnostic> {
        let body = json!({
            "objectId": object_id,
            "columns": "i:objectId,i:ra,i:dec,i:jd,i:magpsf,i:sigmapsf",
            "output-format": "json",
        });
        let text = match self
            .client
            .post_json_text(
                "fink_ztf_objects",
                "https://api.ztf.fink-portal.org/api/v1/objects",
                &body,
                "Trying fallback api.fink-portal.org objects endpoint.",
            )
            .await
        {
            Ok(t) => t,
            Err(_) => {
                self.client
                    .post_json_text(
                        "fink_portal_objects",
                        "https://api.fink-portal.org/api/v1/objects",
                        &body,
                        "Verify the ZTF objectId exists in Fink.",
                    )
                    .await?
            }
        };
        Self::parse_object_metadata(&text).map_err(|e| HonestDiagnostic {
            upstream: "fink_ztf_objects".to_string(),
            http_status: Some(200),
            root_cause: format!("failed parsing Fink object metadata for '{object_id}': {e}"),
            retry_after_secs: None,
            fallback_hint: None,
        })
    }

    /// Fetch live Science, Template (Reference), Difference cutouts and slim alert metadata in parallel.
    pub async fn fetch_triplet_cutout(
        &self,
        object_id: &str,
    ) -> Result<FinkTripletCutout, HonestDiagnostic> {
        let (sci, tpl, diff, meta) = tokio::join!(
            self.fetch_single_stamp(object_id, "Science", "b:cutoutScience_stampData"),
            self.fetch_single_stamp(object_id, "Template", "b:cutoutTemplate_stampData"),
            self.fetch_single_stamp(object_id, "Difference", "b:cutoutDifference_stampData"),
            self.fetch_object_metadata(object_id),
        );
        Ok(FinkTripletCutout {
            object_id: object_id.to_string(),
            science: sci?,
            reference: tpl?,
            difference: diff?,
            meta: meta.ok(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_fink_object_metadata_fixture() {
        let fixture = r#"[
            {"i:objectId":"ZTF26aclervq","i:ra":177.8760678,"i:dec":22.0098803,"i:jd":2461392.052,"i:magpsf":18.19,"i:sigmapsf":0.08},
            {"i:objectId":"ZTF26aclervq","i:ra":177.8760497,"i:dec":22.0098468,"i:jd":2461390.050,"i:magpsf":18.91,"i:sigmapsf":0.08}
        ]"#;
        let meta = FinkTransientConnector::parse_object_metadata(fixture).unwrap();
        assert_eq!(meta.n_epochs, 2);
        assert!((meta.latest_magpsf.unwrap() - 18.19).abs() < 1e-6);
        assert!((meta.earliest_magpsf.unwrap() - 18.91).abs() < 1e-6);
        let c = meta.coord.unwrap();
        assert!((c.ra_deg - 177.8760678).abs() < 1e-5);
        assert!((c.dec_deg - 22.0098803).abs() < 1e-5);
    }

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

    #[test]
    fn parses_fink_cutout_array_fixture() {
        let fixture = r#"{"b:cutoutScience_stampData":[[1.0,2.0],[3.0,4.0]]}"#;
        let img = FinkTransientConnector::parse_cutout_array(fixture, "b:cutoutScience_stampData")
            .unwrap();
        assert_eq!(img.width, 2);
        assert_eq!(img.height, 2);
        assert_eq!(img.get(1, 1), Some(4.0));
    }
}
