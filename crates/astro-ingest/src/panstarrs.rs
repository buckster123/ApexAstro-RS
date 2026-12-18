//! Pan-STARRS1 (PS1) 3π-sky FITS cutout fetcher (`ps1images.stsci.edu`) and unified
//! DESI Legacy -> Pan-STARRS archival cutout fallback orchestration.

use std::time::Duration;

use astro_core::fits::{parse_fits_2d, FitsImage};
use astro_core::{HonestDiagnostic, SkyCoord};
use serde::{Deserialize, Serialize};

use crate::client::AstroHttpClient;
use crate::desi::DesiCutoutFetcher;

/// Archival imaging survey selection for `astro_mine_cutouts` / `apex-astro mine-desi`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArchivalCutoutSurvey {
    /// Try DESI Legacy DR10 first; automatically fall back to Pan-STARRS PS1 (`dec >= -30°`)
    /// when a coordinate falls outside the DESI footprint.
    #[default]
    Auto,
    /// Query DESI Legacy Imaging Surveys (`ls-dr10`) only.
    Desi,
    /// Query Pan-STARRS1 3π-sky (`ps1images.stsci.edu`, `dec >= -30°`) only.
    PanStarrs,
}

impl ArchivalCutoutSurvey {
    pub fn parse_str(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "desi" | "desi_dr10" | "ls-dr10" => Ok(Self::Desi),
            "panstarrs" | "ps1" | "pan-starrs" => Ok(Self::PanStarrs),
            other => anyhow::bail!(
                "unknown cutout survey '{other}' (expected 'auto', 'desi', or 'panstarrs')"
            ),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Desi => "desi",
            Self::PanStarrs => "panstarrs",
        }
    }
}

/// Fetched archival cutout along with honest survey provenance.
#[derive(Debug, Clone)]
pub struct FetchedArchivalCutout {
    pub label: String,
    pub coord: SkyCoord,
    pub survey: String,
    pub fits: FitsImage,
}

/// Fetches archival sky cutouts from STScI Pan-STARRS1 (`ps1images.stsci.edu`, `dec >= -30°`).
#[derive(Debug, Clone)]
pub struct PanStarrsCutoutFetcher {
    client: AstroHttpClient,
    /// Single photometric filter (`g`, `r`, `i`, `z`, or `y`). Defaults to `"r"`.
    pub filter: String,
}

impl PanStarrsCutoutFetcher {
    pub fn new(client: AstroHttpClient, filter: impl Into<String>) -> Self {
        let f = filter.into();
        let clean = match f.trim().to_ascii_lowercase().as_str() {
            "g" | "r" | "i" | "z" | "y" => f.trim().to_ascii_lowercase(),
            _ => "r".to_string(),
        };
        Self {
            client,
            filter: clean,
        }
    }

    /// Build the STScI `ps1filenames.py` lookup URL.
    pub fn filenames_url(&self, coord: SkyCoord) -> String {
        format!(
            "https://ps1images.stsci.edu/cgi-bin/ps1filenames.py?ra={:.6}&dec={:.6}&filters={}",
            coord.ra_deg, coord.dec_deg, self.filter
        )
    }

    /// Parse the whitespace-separated STScI `ps1filenames.py` table and return the first `filename`.
    pub fn parse_filenames_table(raw_table: &str) -> anyhow::Result<String> {
        let mut lines = raw_table
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty() && !l.starts_with('#'));
        let header = lines
            .next()
            .ok_or_else(|| anyhow::anyhow!("ps1filenames.py returned empty response"))?;
        let cols: Vec<&str> = header.split_whitespace().collect();
        let filename_idx = cols
            .iter()
            .position(|&c| c.eq_ignore_ascii_case("filename"))
            .ok_or_else(|| {
                anyhow::anyhow!("ps1filenames.py header missing 'filename' column: {header}")
            })?;
        for row in lines {
            let parts: Vec<&str> = row.split_whitespace().collect();
            if let Some(fname) = parts.get(filename_idx) {
                if !fname.is_empty() && fname.starts_with('/') {
                    return Ok((*fname).to_string());
                }
            }
        }
        anyhow::bail!("no Pan-STARRS1 skycell image found for coordinate")
    }

    /// Build the STScI `fitscut.cgi` FITS cutout URL for a resolved PS1 skycell `filename`.
    pub fn fitscut_url(&self, filename: &str, coord: SkyCoord, size_px: u32) -> String {
        let qs = url::form_urlencoded::Serializer::new(String::new())
            .append_pair("ra", &format!("{:.6}", coord.ra_deg))
            .append_pair("dec", &format!("{:.6}", coord.dec_deg))
            .append_pair("size", &size_px.clamp(32, 512).to_string())
            .append_pair("format", "fits")
            .append_pair("red", filename)
            .finish();
        format!("https://ps1images.stsci.edu/cgi-bin/fitscut.cgi?{qs}")
    }

    /// Fetch and parse a 2D Pan-STARRS1 FITS cutout (`0.25"/px` native PS1 scale).
    pub async fn fetch_fits(
        &self,
        coord: SkyCoord,
        size_px: u32,
    ) -> Result<FitsImage, HonestDiagnostic> {
        if coord.dec_deg < -30.0 {
            return Err(HonestDiagnostic {
                upstream: "panstarrs_ps1_cutout".to_string(),
                http_status: None,
                root_cause: format!(
                    "coordinate dec={:.3}° lies south of Pan-STARRS1 3π footprint (dec >= -30°)",
                    coord.dec_deg
                ),
                retry_after_secs: None,
                fallback_hint: Some(
                    "Use DESI Legacy DR10 for southern-hemisphere coordinates below dec -30°."
                        .into(),
                ),
            });
        }

        let lookup_url = self.filenames_url(coord);
        let table = self
            .client
            .get_text(
                "panstarrs_ps1_filenames",
                &lookup_url,
                "Check STScI ps1images.stsci.edu availability or retry in 30s.",
            )
            .await?;
        let filename = Self::parse_filenames_table(&table).map_err(|e| HonestDiagnostic {
            upstream: "panstarrs_ps1_filenames".to_string(),
            http_status: Some(200),
            root_cause: format!("Pan-STARRS1 lookup failed: {e}"),
            retry_after_secs: None,
            fallback_hint: Some("Verify coordinate lies within PS1 coverage (dec >= -30°).".into()),
        })?;

        let cut_url = self.fitscut_url(&filename, coord, size_px);
        let bytes = self
            .client
            .get_bytes(
                "panstarrs_ps1_cutout",
                &cut_url,
                "Check STScI fitscut.cgi availability or retry in 30s.",
            )
            .await?;

        parse_fits_2d(&bytes).map_err(|e| HonestDiagnostic {
            upstream: "panstarrs_ps1_cutout".to_string(),
            http_status: Some(200),
            root_cause: format!("failed parsing Pan-STARRS1 FITS cutout: {e}"),
            retry_after_secs: None,
            fallback_hint: Some(
                "Verify the coordinate has a valid PS1 stack image in the requested filter.".into(),
            ),
        })
    }
}

/// Fetch a politely paced batch of archival cutouts across DESI Legacy DR10 and/or Pan-STARRS PS1.
pub async fn fetch_archival_fits_batch(
    client: &AstroHttpClient,
    targets: &[(String, SkyCoord)],
    size_px: u32,
    pixscale_arcsec: f64,
    survey: ArchivalCutoutSurvey,
) -> (Vec<FetchedArchivalCutout>, Vec<HonestDiagnostic>) {
    let desi = DesiCutoutFetcher::new(client.clone(), "ls-dr10");
    let ps1 = PanStarrsCutoutFetcher::new(client.clone(), "r");

    let mut ok = Vec::new();
    let mut diags = Vec::new();

    for (idx, (label, coord)) in targets.iter().enumerate() {
        if idx > 0 {
            tokio::time::sleep(Duration::from_millis(450)).await;
        }
        match survey {
            ArchivalCutoutSurvey::Desi => {
                match fetch_desi_with_retry(&desi, *coord, size_px, pixscale_arcsec).await {
                    Ok(fits) => ok.push(FetchedArchivalCutout {
                        label: label.clone(),
                        coord: *coord,
                        survey: "desi_dr10".to_string(),
                        fits,
                    }),
                    Err(d) => diags.push(d),
                }
            }
            ArchivalCutoutSurvey::PanStarrs => match ps1.fetch_fits(*coord, size_px).await {
                Ok(fits) => ok.push(FetchedArchivalCutout {
                    label: label.clone(),
                    coord: *coord,
                    survey: "panstarrs_ps1".to_string(),
                    fits,
                }),
                Err(d) => diags.push(d),
            },
            ArchivalCutoutSurvey::Auto => {
                match fetch_desi_with_retry(&desi, *coord, size_px, pixscale_arcsec).await {
                    Ok(fits) => ok.push(FetchedArchivalCutout {
                        label: label.clone(),
                        coord: *coord,
                        survey: "desi_dr10".to_string(),
                        fits,
                    }),
                    Err(desi_err) => {
                        if coord.dec_deg >= -30.0 {
                            match ps1.fetch_fits(*coord, size_px).await {
                                Ok(fits) => ok.push(FetchedArchivalCutout {
                                    label: label.clone(),
                                    coord: *coord,
                                    survey: "panstarrs_ps1".to_string(),
                                    fits,
                                }),
                                Err(ps1_err) => {
                                    diags.push(desi_err);
                                    diags.push(ps1_err);
                                }
                            }
                        } else {
                            diags.push(desi_err);
                        }
                    }
                }
            }
        }
    }

    (ok, diags)
}

async fn fetch_desi_with_retry(
    desi: &DesiCutoutFetcher,
    coord: SkyCoord,
    size_px: u32,
    pixscale_arcsec: f64,
) -> Result<FitsImage, HonestDiagnostic> {
    match desi.fetch_fits(coord, size_px, pixscale_arcsec).await {
        Ok(fits) => Ok(fits),
        Err(d) if d.http_status == Some(429) => {
            tokio::time::sleep(Duration::from_millis(1200)).await;
            desi.fetch_fits(coord, size_px, pixscale_arcsec).await
        }
        Err(d) => Err(d),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_ps1_filenames_table_for_arp273() {
        let fixture = "\
projcell subcell ra dec filter mjd type filename shortname badflag
2092 84 35.3679 39.3765 r 0.0 stack /rings.v3.skycell/2092/084/rings.v3.skycell.2092.084.stk.r.unconv.fits rings.v3.skycell.2092.084.stk.r.unconv.fits 0
";
        let fname = PanStarrsCutoutFetcher::parse_filenames_table(fixture).unwrap();
        assert_eq!(
            fname,
            "/rings.v3.skycell/2092/084/rings.v3.skycell.2092.084.stk.r.unconv.fits"
        );

        let client = AstroHttpClient::new(10).unwrap();
        let fetcher = PanStarrsCutoutFetcher::new(client.clone(), "r");
        let arp273 = SkyCoord::new(35.3679, 39.3765).unwrap();
        let url1 = fetcher.filenames_url(arp273);
        let url2 = fetcher.fitscut_url(&fname, arp273, 96);
        assert!(client.validate_url(&url1).is_ok());
        assert!(client.validate_url(&url2).is_ok());
        assert!(url2.contains("format=fits"));
    }

    #[test]
    fn parses_archival_survey_enum() {
        assert_eq!(
            ArchivalCutoutSurvey::parse_str("auto").unwrap(),
            ArchivalCutoutSurvey::Auto
        );
        assert_eq!(
            ArchivalCutoutSurvey::parse_str("ps1").unwrap(),
            ArchivalCutoutSurvey::PanStarrs
        );
        assert_eq!(
            ArchivalCutoutSurvey::parse_str("desi").unwrap(),
            ArchivalCutoutSurvey::Desi
        );
        assert!(ArchivalCutoutSurvey::parse_str("hubble_bogus").is_err());
    }
}
