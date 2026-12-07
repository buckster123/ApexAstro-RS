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
    let catalogs_queried = vec!["SIMBAD".to_string(), "GaiaDR3".to_string()];

    let (simbad_res, gaia_res) = tokio::join!(
        query_simbad_tap(client, coord, radius),
        query_gaia_dr3_tap(client, coord, radius),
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
            succeeded.push("GaiaDR3".to_string());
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

/// Build distance-sorted SIMBAD ADQL cone search (`ORDER BY dist_deg ASC` so
/// crowded fields never evict the target itself when widening the search radius).
pub fn build_simbad_adql(coord: SkyCoord, radius_arcsec: f64) -> String {
    let radius_deg = radius_arcsec / 3600.0;
    format!(
        "SELECT TOP 10 main_id, otype_txt, ra, dec, \
         DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {:.6}, {:.6})) AS dist_deg \
         FROM basic \
         WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {:.6}, {:.6}, {:.6})) \
         ORDER BY dist_deg ASC",
        coord.ra_deg, coord.dec_deg, coord.ra_deg, coord.dec_deg, radius_deg
    )
}

/// Build distance-sorted Gaia DR3 ADQL cone search for GAVO / ESA (`gaia.dr3lite` or `gaiadr3.gaia_source`).
pub fn build_gaia_adql(table: &str, coord: SkyCoord, radius_arcsec: f64) -> String {
    let radius_deg = radius_arcsec / 3600.0;
    format!(
        "SELECT TOP 10 source_id, ra, dec, phot_g_mean_mag, \
         DISTANCE(POINT('ICRS', ra, dec), POINT('ICRS', {:.6}, {:.6})) AS dist_deg \
         FROM {table} \
         WHERE 1=CONTAINS(POINT('ICRS', ra, dec), CIRCLE('ICRS', {:.6}, {:.6}, {:.6})) \
         ORDER BY dist_deg ASC",
        coord.ra_deg, coord.dec_deg, coord.ra_deg, coord.dec_deg, radius_deg
    )
}

/// Build distance-sorted VizieR Gaia DR3 ADQL cone search (`"I/355/gaiadr3"`).
pub fn build_vizier_gaia_adql(coord: SkyCoord, radius_arcsec: f64) -> String {
    let radius_deg = radius_arcsec / 3600.0;
    format!(
        "SELECT TOP 10 Source, RA_ICRS, DE_ICRS, Gmag, \
         DISTANCE(POINT('ICRS', RA_ICRS, DE_ICRS), POINT('ICRS', {:.6}, {:.6})) AS dist_deg \
         FROM \"I/355/gaiadr3\" \
         WHERE 1=CONTAINS(POINT('ICRS', RA_ICRS, DE_ICRS), CIRCLE('ICRS', {:.6}, {:.6}, {:.6})) \
         ORDER BY dist_deg ASC",
        coord.ra_deg, coord.dec_deg, coord.ra_deg, coord.dec_deg, radius_deg
    )
}

async fn query_simbad_tap(
    client: &AstroHttpClient,
    coord: SkyCoord,
    radius_arcsec: f64,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let adql = build_simbad_adql(coord, radius_arcsec);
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

/// Multi-mirror Gaia DR3 TAP cone search: GAVO Heidelberg -> ESA Gaia Archive -> VizieR CDS.
async fn query_gaia_dr3_tap(
    client: &AstroHttpClient,
    coord: SkyCoord,
    radius_arcsec: f64,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let gavo_adql = build_gaia_adql("gaia.dr3lite", coord, radius_arcsec);
    let gavo_qs = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("REQUEST", "doQuery")
        .append_pair("LANG", "ADQL")
        .append_pair("FORMAT", "json")
        .append_pair("QUERY", &gavo_adql)
        .finish();

    let esa_adql = build_gaia_adql("gaiadr3.gaia_source", coord, radius_arcsec);
    let esa_qs = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("request", "doQuery")
        .append_pair("lang", "adql")
        .append_pair("format", "json")
        .append_pair("query", &esa_adql)
        .finish();

    let viz_adql = build_vizier_gaia_adql(coord, radius_arcsec);
    let viz_qs = url::form_urlencoded::Serializer::new(String::new())
        .append_pair("request", "doQuery")
        .append_pair("lang", "adql")
        .append_pair("format", "json")
        .append_pair("query", &viz_adql)
        .finish();

    let mirrors = [
        (
            "gavo_gaia_tap",
            format!("https://dc.g-vo.org/tap/sync?{gavo_qs}"),
        ),
        (
            "esa_gaia_tap",
            format!("https://gea.esac.esa.int/tap-server/tap/sync?{esa_qs}"),
        ),
        (
            "vizier_gaia_tap",
            format!("https://tapvizier.cds.unistra.fr/TAPVizieR/tap/sync?{viz_qs}"),
        ),
    ];

    let mut last_err = None;
    for (label, url) in mirrors {
        match client
            .get_text(
                label,
                &url,
                "Gaia DR3 TAP mirror unavailable; automatic failover attempted.",
            )
            .await
        {
            Ok(text) => return parse_gaia_tap_json(&text, coord),
            Err(diag) => last_err = Some(diag),
        }
    }
    Err(last_err.unwrap_or(HonestDiagnostic {
        upstream: "gaia_dr3_tap".into(),
        http_status: None,
        root_cause: "all Gaia DR3 TAP mirrors failed (GAVO, ESA, VizieR)".into(),
        retry_after_secs: Some(30),
        fallback_hint: Some("Retry in 30s or check GAVO / ESA Gaia / VizieR status.".into()),
    }))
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

/// Parse Gaia DR3 TAP JSON (`{"data": [[source_id, ra, dec, gmag, ...], ...]}`).
pub fn parse_gaia_tap_json(
    raw_json: &str,
    query: SkyCoord,
) -> Result<Vec<CatalogMatch>, HonestDiagnostic> {
    let val: Value = serde_json::from_str(raw_json).map_err(|e| HonestDiagnostic {
        upstream: "GaiaDR3".to_string(),
        http_status: Some(200),
        root_cause: format!("failed parsing Gaia DR3 TAP JSON: {e}"),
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
                catalog: "GaiaDR3".to_string(),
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

        let m87 = SkyCoord::new(187.70593, 12.39112).unwrap();
        let simbad_sql = build_simbad_adql(m87, 15.0);
        assert!(simbad_sql.contains("ORDER BY dist_deg ASC"));
        let gaia_sql = build_gaia_adql("gaia.dr3lite", m87, 15.0);
        assert!(gaia_sql.contains("ORDER BY dist_deg ASC"));
        let viz_sql = build_vizier_gaia_adql(m87, 15.0);
        assert!(viz_sql.contains("ORDER BY dist_deg ASC"));
    }
}
