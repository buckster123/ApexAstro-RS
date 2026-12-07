//! DESI Legacy Imaging Surveys FITS cutout fetcher.

use astro_core::fits::{parse_fits_2d, FitsImage};
use astro_core::{HonestDiagnostic, SkyCoord};

use crate::client::AstroHttpClient;

/// Fetches archival sky cutouts from the DESI Legacy Imaging Surveys (`legacysurvey.org`).
#[derive(Debug, Clone)]
pub struct DesiCutoutFetcher {
    client: AstroHttpClient,
    /// Survey layer (e.g. `"ls-dr10"`, `"ls-dr9"`).
    pub layer: String,
}

impl DesiCutoutFetcher {
    pub fn new(client: AstroHttpClient, layer: impl Into<String>) -> Self {
        Self {
            client,
            layer: layer.into(),
        }
    }

    /// Build the canonical DESI Legacy FITS cutout URL for a sky coordinate.
    pub fn cutout_url(&self, coord: SkyCoord, size_px: u32, pixscale_arcsec: f64) -> String {
        format!(
            "https://www.legacysurvey.org/viewer/fits-cutout?ra={:.6}&dec={:.6}&size={}&layer={}&pixscale={:.3}&bands=r",
            coord.ra_deg,
            coord.dec_deg,
            size_px.clamp(32, 512),
            self.layer,
            pixscale_arcsec.clamp(0.1, 2.0)
        )
    }

    /// Fetch and parse a 2D FITS cutout for `(ra, dec)`.
    pub async fn fetch_fits(
        &self,
        coord: SkyCoord,
        size_px: u32,
        pixscale_arcsec: f64,
    ) -> Result<FitsImage, HonestDiagnostic> {
        let url = self.cutout_url(coord, size_px, pixscale_arcsec);
        let bytes = self
            .client
            .get_bytes(
                "desi_legacy_cutout",
                &url,
                "Try layer='ls-dr9' or check whether the coordinate falls inside the DESI Legacy footprint.",
            )
            .await?;
        parse_fits_2d(&bytes).map_err(|e| HonestDiagnostic {
            upstream: "desi_legacy_cutout".to_string(),
            http_status: Some(200),
            root_cause: format!("failed parsing FITS cutout response: {e}"),
            retry_after_secs: None,
            fallback_hint: Some(
                "Verify the coordinate is covered by DESI Legacy Survey DR10.".into(),
            ),
        })
    }

    /// Fetch a batch of archival DESI cutouts with polite pacing (avoids legacysurvey.org HTTP 429
    /// burst rate-limiting, with one automatic retry on 429), returning all parsed cutouts plus
    /// honest diagnostics for any failed coordinates.
    pub async fn fetch_fits_batch(
        &self,
        targets: &[(String, SkyCoord)],
        size_px: u32,
        pixscale_arcsec: f64,
    ) -> (Vec<(String, SkyCoord, FitsImage)>, Vec<HonestDiagnostic>) {
        use std::time::Duration;

        let mut ok = Vec::new();
        let mut diags = Vec::new();
        for (idx, (label, coord)) in targets.iter().enumerate() {
            if idx > 0 {
                tokio::time::sleep(Duration::from_millis(450)).await;
            }
            match self.fetch_fits(*coord, size_px, pixscale_arcsec).await {
                Ok(fits) => ok.push((label.clone(), *coord, fits)),
                Err(d) if d.http_status == Some(429) => {
                    tokio::time::sleep(Duration::from_millis(1200)).await;
                    match self.fetch_fits(*coord, size_px, pixscale_arcsec).await {
                        Ok(fits) => ok.push((label.clone(), *coord, fits)),
                        Err(d2) => diags.push(d2),
                    }
                }
                Err(d) => diags.push(d),
            }
        }
        (ok, diags)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_valid_desi_cutout_url() {
        let client = AstroHttpClient::new(10).unwrap();
        let fetcher = DesiCutoutFetcher::new(client.clone(), "ls-dr10");
        let url = fetcher.cutout_url(SkyCoord::new(150.0, 2.0).unwrap(), 128, 0.262);
        assert!(client.validate_url(&url).is_ok());
        assert!(url.contains("layer=ls-dr10"));
    }
}
