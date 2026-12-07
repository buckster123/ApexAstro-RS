//! NASA MAST / TESS Input Catalog (TIC) cone-search connector & light-curve CSV loader.

use anyhow::Result;
use astro_core::{HonestDiagnostic, SkyCoord, TimeSeries};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::client::AstroHttpClient;

/// TESS Input Catalog (TIC) star summary returned by MAST cone-search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TicTarget {
    pub tic_id: String,
    pub coord: SkyCoord,
    pub t_mag: Option<f64>,
    pub obj_type: String,
    pub separation_arcsec: f64,
}

/// Connector for NASA MAST's public TESS Input Catalog API (`https://mast.stsci.edu/api/v0/invoke`).
#[derive(Debug, Clone)]
pub struct MastTessConnector {
    client: AstroHttpClient,
}

impl MastTessConnector {
    pub fn new(client: AstroHttpClient) -> Self {
        Self { client }
    }

    /// Cone-search the TESS Input Catalog (TIC) around `coord` within `radius_arcsec`.
    pub async fn cone_search_tic(
        &self,
        coord: SkyCoord,
        radius_arcsec: f64,
        limit: usize,
    ) -> Result<Vec<TicTarget>, HonestDiagnostic> {
        let radius_deg = (radius_arcsec.clamp(1.0, 300.0)) / 3600.0;
        let req_json = json!({
            "service": "Mast.Catalogs.Tic.Cone",
            "params": {
                "ra": coord.ra_deg,
                "dec": coord.dec_deg,
                "radius": radius_deg,
            },
            "format": "json",
            "pagesize": limit.clamp(1, 25),
            "page": 1,
        });

        let encoded = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("request", &req_json.to_string())
            .finish();
        let url = format!("https://mast.stsci.edu/api/v0/invoke?{encoded}");

        let text = self
            .client
            .get_text(
                "mast_tic",
                &url,
                "MAST TIC API may be rate-limiting or busy; retry in 30s.",
            )
            .await?;
        Self::parse_tic_json(&text, coord)
    }

    /// Parse MAST TIC JSON response into separation-sorted `TicTarget`s (offline unit-testable).
    pub fn parse_tic_json(
        raw_json: &str,
        query: SkyCoord,
    ) -> Result<Vec<TicTarget>, HonestDiagnostic> {
        let val: Value = serde_json::from_str(raw_json).map_err(|e| HonestDiagnostic {
            upstream: "mast_tic".to_string(),
            http_status: Some(200),
            root_cause: format!("failed parsing MAST TIC JSON: {e}"),
            retry_after_secs: None,
            fallback_hint: None,
        })?;
        let rows = val["data"].as_array().cloned().unwrap_or_default();
        let mut out = Vec::with_capacity(rows.len());
        for row in rows {
            let id = match &row["ID"] {
                Value::String(s) => format!("TIC {s}"),
                Value::Number(n) => format!("TIC {n}"),
                _ => continue,
            };
            let (Some(ra), Some(dec)) = (row["ra"].as_f64(), row["dec"].as_f64()) else {
                continue;
            };
            let Ok(c) = SkyCoord::new(ra, dec) else {
                continue;
            };
            let sep = (query.separation_arcsec(&c) * 1000.0).round() / 1000.0;
            out.push(TicTarget {
                tic_id: id,
                coord: c,
                t_mag: row["Tmag"].as_f64(),
                obj_type: row["objType"].as_str().unwrap_or("UNKNOWN").to_string(),
                separation_arcsec: sep,
            });
        }
        out.sort_by(|a, b| a.separation_arcsec.total_cmp(&b.separation_arcsec));
        Ok(out)
    }
}

/// Parse a 2- or 3-column CSV light curve (`time,flux[,flux_err]`, ignoring `#` comments & headers)
/// into a `TimeSeries` ready for Layer 1 TESS single-transit triage.
pub fn parse_lightcurve_csv(raw_csv: &str) -> Result<TimeSeries> {
    let mut ts = Vec::new();
    let mut flux = Vec::new();
    let mut errs = Vec::new();
    let mut has_errs = false;

    for line in raw_csv.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = trimmed.split(',').map(str::trim).collect();
        if cols.len() < 2 {
            continue;
        }
        let (Ok(t), Ok(f)) = (cols[0].parse::<f64>(), cols[1].parse::<f64>()) else {
            // Skip header row gracefully
            continue;
        };
        if !t.is_finite() || !f.is_finite() {
            continue;
        }
        ts.push(t);
        flux.push(f);
        if let Some(e) = cols.get(2).and_then(|s| s.parse::<f64>().ok()) {
            if e.is_finite() {
                has_errs = true;
                errs.push(e);
            } else {
                errs.push(0.0);
            }
        }
    }

    anyhow::ensure!(
        !ts.is_empty(),
        "CSV contained no valid numeric (time, flux) rows"
    );
    let mut series = TimeSeries::new(ts, flux)?;
    if has_errs && errs.len() == series.values.len() {
        series = series.with_errors(errs)?;
    }
    Ok(series)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mast_tic_fixture_and_csv_lightcurve() {
        let fixture = r#"{"status":"COMPLETE","data":[{"ID":420814525,"ra":330.794887,"dec":18.884319,"Tmag":7.1274,"objType":"STAR"}]}"#;
        let q = SkyCoord::new(330.79488, 18.88432).unwrap();
        let hits = MastTessConnector::parse_tic_json(fixture, q).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].tic_id, "TIC 420814525");
        assert!(hits[0].separation_arcsec < 0.1);

        let csv =
            "# TESS lightcurve\ntime,flux,flux_err\n2000.0,1.0001,0.0004\n2000.02,0.9850,0.0004\n";
        let lc = parse_lightcurve_csv(csv).unwrap();
        assert_eq!(lc.timestamps.len(), 2);
        assert!(lc.errors.is_some());
    }
}
