//! Parallel multi-catalog cone-search crossmatching (SIMBAD TAP, VizieR TAP, MPC).

use astro_core::{HonestDiagnostic, SkyCoord};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::client::AstroHttpClient;

/// Single catalog match returned by a cone search.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CatalogMatch {
    pub catalog: String,
    pub identifier: String,
    pub object_type: String,
    pub coord: SkyCoord,
    pub separation_arcsec: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub magnitude: Option<f64>,
}

/// High-level novelty assessment synthesized from all catalog queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NoveltyVerdict {
    /// No catalog match within the search radius across all reachable catalogs.
    UnmatchedHighNovelty,
    /// Positioned on or offset from a cataloged galaxy/AGN (classic extragalactic supernova / TDE signature).
    HostGalaxyCandidate,
    /// Match found only at larger offset (> 3"), possible host galaxy or blend.
    PossibleHostOrBlend,
    /// Tight positional match (<= 3") to a known stellar/point-source catalog object.
    KnownCatalogObject,
    /// Could not reach enough catalogs to judge novelty reliably.
    InconclusiveUpstreamBlocked,
}

/// Unified separation-sorted crossmatch summary.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CrossmatchReport {
    pub query_coord: SkyCoord,
    pub radius_arcsec: f64,
    pub catalogs_queried: Vec<String>,
    pub catalogs_succeeded: Vec<String>,
    pub verdict: NoveltyVerdict,
    pub matches: Vec<CatalogMatch>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<HonestDiagnostic>,
}

/// Run a parallel cone search across SIMBAD TAP and VizieR (Gaia DR3) TAP,
/// returning a separation-sorted match summary and honest diagnostics for any failed upstream.
pub async fn crossmatch_all(
    client: &AstroHttpClient,
    coord: SkyCoord,
    radius_arcsec: f64,
) -> CrossmatchReport {
    let radius = radius_arcsec.clamp(0.5, 120.0);
    let catalogs_queried = vec!["SIMBAD".to_string(), "VizieR_GaiaDR3".to_string()];

    let (simbad_res, gaia_res) = tokio::join!(
        query_simbad_tap(client, coord, radius),
        query_vizier_gaia_tap(client, coord, radius),
    );

    let mut matches = Vec::new();
    let mut succeeded = Vec::new();
    let mut diagnostics = Vec::new();

    match simbad_res {
        Ok(mut m) => {
            succeeded.push("SIMBAD".to_string());
            matches.append(&mut m);
        }
        Err(d) => diagnostics.push(d),
    }

    match gaia_res {
        Ok(mut m) => {
            succeeded.push("VizieR_GaiaDR3".to_string());
            matches.append(&mut m);
        }
        Err(d) => diagnostics.push(d),
    }

    matches.sort_by(|a, b| a.separation_arcsec.total_cmp(&b.separation_arcsec));
    matches.truncate(20); // Strict AUX token budget

    let verdict = classify_verdict(&matches, succeeded.len());

    CrossmatchReport {
        query_coord: coord,
        radius_arcsec: radius,
        catalogs_queried,
        catalogs_succeeded: succeeded,
        verdict,
        matches,
        diagnostics,
    }
}

/// Returns `true` if a SIMBAD `otype_txt` denotes a galaxy or extragalactic host.
pub fn is_extragalactic_otype(otype: &str) -> bool {
    matches!(
        otype.trim(),
        "G" | "GiG"
            | "GiC"
            | "GiP"
            | "BiC"
            | "BClG"
            | "EmG"
            | "SBG"
            | "LSB"
            | "IG"
            | "PaG"
            | "rG"
            | "cG"
            | "AGN"
            | "Sy1"
            | "Sy2"
            | "SyG"
            | "LIN"
            | "QSO"
            | "H2G"
            | "Galaxy"
            | "GinGroup"
            | "GinCl"
    )
}

/// Determine novelty verdict from sorted matches and number of reachable catalogs.
pub fn classify_verdict(matches: &[CatalogMatch], succeeded_catalogs: usize) -> NoveltyVerdict {
    if succeeded_catalogs == 0 {
        return NoveltyVerdict::InconclusiveUpstreamBlocked;
    }
    match matches.first() {
        None => NoveltyVerdict::UnmatchedHighNovelty,
        Some(closest)
            if is_extragalactic_otype(&closest.object_type)
                && closest.separation_arcsec <= 15.0 =>
        {
            NoveltyVerdict::HostGalaxyCandidate
        }
        Some(closest) if closest.separation_arcsec <= 3.0 => NoveltyVerdict::KnownCatalogObject,
        Some(_) => NoveltyVerdict::PossibleHostOrBlend,
    }
}

async fn query_simbad_tap(
    client: &AstroHttpClient,
    coord: SkyCoord,
    radius_arcsec: f64,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let radius_deg = radius_arcsec / 3600.0;
    let adql = format!(
        "SELECT TOP 10 main_id, otype_txt, ra, dec FROM basic WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {:.6}, {:.6}, {:.6}))",
        coord.ra_deg, coord.dec_deg, radius_deg
    );
    let encoded = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("request", "doQuery")
        .append_pair("lang", "adql")
        .append_pair("format", "json")
        .append_pair("query", &adql)
        .finish();

    let mirrors = [
        (
            "simbad_cds",
            format!("https://simbad.cds.unistra.fr/simbad/sim-tap/sync?{encoded}"),
        ),
        (
            "simbad_harvard",
            format!("https://simbad.harvard.edu/simbad/sim-tap/sync?{encoded}"),
        ),
    ];

    let mut last_err = None;
    for (label, url) in mirrors {
        match client
            .get_text(
                label,
                &url,
                "SIMBAD TAP mirror unavailable; automatic failover attempted.",
            )
            .await
        {
            Ok(text) => return parse_tap_json(&text, "SIMBAD", coord),
            Err(diag) => last_err = Some(diag),
        }
    }
    Err(last_err.unwrap_or(HonestDiagnostic {
        upstream: "simbad_tap".into(),
        http_status: None,
        root_cause: "all SIMBAD TAP mirrors failed".into(),
        retry_after_secs: Some(30),
        fallback_hint: Some("Retry in 30s or check CDS/Harvard SIMBAD status.".into()),
    }))
}

async fn query_vizier_gaia_tap(
    client: &AstroHttpClient,
    coord: SkyCoord,
    radius_arcsec: f64,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let radius_deg = radius_arcsec / 3600.0;
    let adql = format!(
        "SELECT TOP 10 Source, RA_ICRS, DE_ICRS, Gmag FROM \"I/355/gaiadr3\" WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {:.6}, {:.6}, {:.6}))",
        coord.ra_deg, coord.dec_deg, radius_deg
    );
    let encoded = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("request", "doQuery")
        .append_pair("lang", "adql")
        .append_pair("format", "json")
        .append_pair("query", &adql)
        .finish();
    let url = format!("https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync?{encoded}");
    let text = client
        .get_text(
            "vizier_gaia_tap",
            &url,
            "VizieR TAP rate-limited or unreachable; retry in 30s or try ESA Gaia Archive mirror.",
        )
        .await?;
    parse_gaia_tap_json(&text, coord)
}

/// Parse standard IVOA TAP JSON (`{"data": [[main_id, otype, ra, dec], ...]}`).
pub fn parse_tap_json(
    raw_json: &str,
    catalog: &str,
    query: SkyCoord,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let val: Value = serde_json::from_str(raw_json).map_err(|e| HonestDiagnostic {
        upstream: catalog.to_string(),
        http_status: Some(200),
        root_cause: format!("failed parsing TAP JSON: {e}"),
        retry_after_secs: None,
        fallback_hint: Some("Verify TAP endpoint returned JSON rather than VOTable XML.".into()),
    })?;
    let rows = val["data"].as_array().cloned().unwrap_or_default();
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(arr) = row.as_array() else { continue };
        if arr.len() < 4 {
            continue;
        }
        let id = arr[0].as_str().unwrap_or("unknown").to_string();
        let otype = arr[1].as_str().unwrap_or("unknown").to_string();
        let (Some(ra), Some(dec)) = (arr[2].as_f64(), arr[3].as_f64()) else {
            continue;
        };
        if let Ok(c) = SkyCoord::new(ra, dec) {
            let sep = (query.separation_arcsec(&c) * 1000.0).round() / 1000.0;
            out.push(CatalogMatch {
                catalog: catalog.to_string(),
                identifier: id,
                object_type: otype,
                coord: c,
                separation_arcsec: sep,
                magnitude: None,
            });
        }
    }
    Ok(out)
}

/// Parse VizieR Gaia DR3 TAP JSON (`{"data": [[source_id, ra, dec, gmag], ...]}`).
pub fn parse_gaia_tap_json(
    raw_json: &str,
    query: SkyCoord,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let val: Value = serde_json::from_str(raw_json).map_err(|e| HonestDiagnostic {
        upstream: "VizieR_GaiaDR3".to_string(),
        http_status: Some(200),
        root_cause: format!("failed parsing VizieR TAP JSON: {e}"),
        retry_after_secs: None,
        fallback_hint: None,
    })?;
    let rows = val["data"].as_array().cloned().unwrap_or_default();
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let Some(arr) = row.as_array() else { continue };
        if arr.len() < 4 {
            continue;
        }
        let id = match &arr[0] {
            Value::String(s) => format!("Gaia DR3 {s}"),
            Value::Number(n) => format!("Gaia DR3 {n}"),
            _ => "Gaia DR3 unknown".to_string(),
        };
        let (Some(ra), Some(dec)) = (arr[1].as_f64(), arr[2].as_f64()) else {
            continue;
        };
        let gmag = arr[3].as_f64();
        if let Ok(c) = SkyCoord::new(ra, dec) {
            let sep = (query.separation_arcsec(&c) * 1000.0).round() / 1000.0;
            out.push(CatalogMatch {
                catalog: "VizieR_GaiaDR3".to_string(),
                identifier: id,
                object_type: "Star/GaiaSource".to_string(),
                coord: c,
                separation_arcsec: sep,
                magnitude: gmag,
            });
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_simbad_and_classifies_novelty() {
        let q = SkyCoord::new(150.0, 2.0).unwrap();
        let star_fixture = r#"{"data": [["HD 12345", "Star", 150.0002, 2.0001]]}"#;
        let star_matches = parse_tap_json(star_fixture, "SIMBAD", q).unwrap();
        assert_eq!(star_matches.len(), 1);
        assert!(star_matches[0].separation_arcsec < 1.0);
        assert_eq!(
            classify_verdict(&star_matches, 1),
            NoveltyVerdict::KnownCatalogObject
        );

        let gal_fixture = r#"{"data": [["SDSS J080300.27+252851.9", "G", 150.0006, 2.0003]]}"#;
        let gal_matches = parse_tap_json(gal_fixture, "SIMBAD", q).unwrap();
        assert_eq!(
            classify_verdict(&gal_matches, 1),
            NoveltyVerdict::HostGalaxyCandidate
        );

        assert_eq!(
            classify_verdict(&[], 2),
            NoveltyVerdict::UnmatchedHighNovelty
        );
        assert_eq!(
            classify_verdict(&[], 0),
            NoveltyVerdict::InconclusiveUpstreamBlocked
        );
    }
}
