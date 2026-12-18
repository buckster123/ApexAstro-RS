//! NASA MAST / TESS Input Catalog (TIC) cone-search connector & light-curve CSV loader.

use anyhow::Result;
use astro_core::fits::parse_fits_lightcurve;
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

/// Discovered NASA MAST TESS light-curve FITS product (`_lc.fits`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TessLightCurveProduct {
    pub obs_id: String,
    pub tic_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sector: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub exptime_secs: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_min_mjd: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub t_max_mjd: Option<f64>,
    pub data_url: String,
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

    /// Normalize a TIC identifier (`"TIC 25155310"` or `"25155310"`) to its bare numeric string.
    pub fn normalize_tic_number(raw: &str) -> anyhow::Result<String> {
        let stripped = raw
            .trim()
            .strip_prefix("TIC")
            .or_else(|| raw.trim().strip_prefix("tic"))
            .unwrap_or(raw.trim())
            .trim()
            .trim_start_matches('0');
        let digits: String = stripped.chars().filter(|c| c.is_ascii_digit()).collect();
        anyhow::ensure!(!digits.is_empty(), "invalid TIC identifier '{raw}'");
        Ok(digits)
    }

    /// Search NASA MAST CAOM for unauthenticated TESS FITS light-curve products (`_lc.fits`).
    pub async fn search_tess_lightcurves(
        &self,
        tic_id: &str,
        sector: Option<u32>,
        limit: usize,
    ) -> Result<Vec<TessLightCurveProduct>, HonestDiagnostic> {
        let num = Self::normalize_tic_number(tic_id).map_err(|e| HonestDiagnostic {
            upstream: "mast_caom_tess".into(),
            http_status: None,
            root_cause: e.to_string(),
            retry_after_secs: None,
            fallback_hint: Some(
                "Pass a numeric TIC ID such as '25155310' or 'TIC 25155310'.".into(),
            ),
        })?;

        let mut filters = vec![
            json!({ "paramName": "obs_collection", "values": ["TESS"] }),
            json!({ "paramName": "dataproduct_type", "values": ["timeseries"] }),
            json!({ "paramName": "target_name", "values": [num] }),
        ];
        if let Some(sec) = sector {
            filters.push(json!({ "paramName": "sequence_number", "values": [sec] }));
        }

        let req_str = json!({
            "service": "Mast.Caom.Filtered",
            "format": "json",
            "params": {
                "columns": "obs_id,target_name,dataURL,t_min,t_max,t_exptime,sequence_number",
                "filters": filters,
            },
            "pagesize": limit.clamp(1, 25),
            "page": 1,
        })
        .to_string();

        let text = self
            .client
            .post_form_text(
                "mast_caom_tess",
                "https://mast.stsci.edu/api/v0/invoke",
                &[("request", req_str.as_str())],
                "NASA MAST CAOM API unavailable; retry in 30s.",
            )
            .await?;

        Self::parse_caom_lightcurves_json(&text)
    }

    /// Parse MAST CAOM TESS timeseries JSON into sorted `TessLightCurveProduct`s (prefers 120s `_lc.fits`).
    pub fn parse_caom_lightcurves_json(
        raw_json: &str,
    ) -> Result<Vec<TessLightCurveProduct>, HonestDiagnostic> {
        let val: Value = serde_json::from_str(raw_json).map_err(|e| HonestDiagnostic {
            upstream: "mast_caom_tess".into(),
            http_status: Some(200),
            root_cause: format!("failed parsing MAST CAOM JSON: {e}"),
            retry_after_secs: None,
            fallback_hint: None,
        })?;
        let rows = val["data"].as_array().cloned().unwrap_or_default();
        let mut out = Vec::new();
        for row in rows {
            let Some(data_url) = row["dataURL"].as_str().filter(|s| s.ends_with(".fits")) else {
                continue;
            };
            let obs_id = row["obs_id"].as_str().unwrap_or("unknown").to_string();
            let target_raw = row["target_name"].as_str().unwrap_or("unknown");
            let tic_id = if target_raw.to_ascii_uppercase().starts_with("TIC") {
                target_raw.to_string()
            } else {
                format!("TIC {target_raw}")
            };
            out.push(TessLightCurveProduct {
                obs_id,
                tic_id,
                sector: row["sequence_number"].as_u64().map(|v| v as u32),
                exptime_secs: row["t_exptime"].as_f64(),
                t_min_mjd: row["t_min"].as_f64(),
                t_max_mjd: row["t_max"].as_f64(),
                data_url: data_url.to_string(),
            });
        }
        // Prefer standard 2-min (120s) `_lc.fits` products over huge 20s `_fast-lc.fits`
        out.sort_by_key(|p| {
            let is_fast =
                p.data_url.contains("fast-lc") || p.exptime_secs.is_some_and(|e| e < 60.0);
            (is_fast, p.sector.unwrap_or(u32::MAX))
        });
        Ok(out)
    }

    /// Download and parse a live NASA MAST TESS `PDCSAP_FLUX` FITS light curve in 100% pure Rust.
    pub async fn fetch_tess_lightcurve(
        &self,
        tic_id: &str,
        sector: Option<u32>,
    ) -> Result<(TessLightCurveProduct, TimeSeries), HonestDiagnostic> {
        let products = self.search_tess_lightcurves(tic_id, sector, 10).await?;
        let chosen = products.into_iter().next().ok_or_else(|| HonestDiagnostic {
            upstream: "mast_caom_tess".into(),
            http_status: Some(404),
            root_cause: format!(
                "no TESS SPOC FITS light-curve products found for '{tic_id}' (sector={sector:?})"
            ),
            retry_after_secs: None,
            fallback_hint: Some(
                "Verify the TIC ID has SPOC 2-min light curves or omit --sector to pick the first available sector."
                    .into(),
            ),
        })?;

        let dl_qs = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("uri", &chosen.data_url)
            .finish();
        let dl_url = format!("https://mast.stsci.edu/api/v0.1/Download/file?{dl_qs}");

        let bytes = self
            .client
            .get_bytes_allowlisted_redirects(
                "mast_tess_fits",
                &dl_url,
                "NASA MAST S3 FITS download unavailable; retry in 30s.",
                2,
            )
            .await?;

        let series = parse_fits_lightcurve(&bytes).map_err(|e| HonestDiagnostic {
            upstream: "mast_tess_fits".into(),
            http_status: Some(200),
            root_cause: format!(
                "failed parsing TESS FITS light curve '{}': {e}",
                chosen.obs_id
            ),
            retry_after_secs: None,
            fallback_hint: None,
        })?;

        Ok((chosen, series))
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

        let caom_fixture = r#"{"data":[
            {"obs_id":"tess-s0027-fast","target_name":"25155310","dataURL":"mast:TESS/product/tess-s0027-a_fast-lc.fits","t_exptime":20,"sequence_number":27},
            {"obs_id":"tess-s0027-s","target_name":"25155310","dataURL":"mast:TESS/product/tess-s0027-s_lc.fits","t_exptime":120,"sequence_number":27}
        ]}"#;
        let prods = MastTessConnector::parse_caom_lightcurves_json(caom_fixture).unwrap();
        assert_eq!(prods.len(), 2);
        assert_eq!(prods[0].obs_id, "tess-s0027-s"); // 120s preferred over 20s fast
        assert_eq!(prods[0].tic_id, "TIC 25155310");
        assert_eq!(
            MastTessConnector::normalize_tic_number("TIC 0025155310").unwrap(),
            "25155310"
        );
    }
}
