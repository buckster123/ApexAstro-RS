//! SSRF-guarded HTTP client restricted to allowlisted astronomical archive hosts.

use std::time::Duration;

use astro_core::HonestDiagnostic;
use reqwest::Client;
use url::Url;

/// Explicitly allowlisted public astronomical archive & broker hosts.
pub const DEFAULT_ALLOWED_HOSTS: &[&str] = &[
    "api.fink-portal.org",
    "api.ztf.fink-portal.org",
    "api.lsst.fink-portal.org",
    "fink-portal.org",
    "fink-broker.org",
    "simbad.cds.unistra.fr",
    "simbad.u-strasbg.fr",
    "simbad.harvard.edu",
    "vizier.cds.unistra.fr",
    "tapvizier.cds.unistra.fr",
    "dc.g-vo.org",
    "gea.esac.esa.int",
    "mast.stsci.edu",
    "stpubdata.s3.us-east-1.amazonaws.com",
    "www.legacysurvey.org",
    "legacysurvey.org",
    "minorplanetcenter.net",
    "www.minorplanetcenter.net",
    "data.minorplanetcenter.net",
    "cgi.minorplanetcenter.net",
    "ssd-api.jpl.nasa.gov",
    "ned.ipac.caltech.edu",
    "ps1images.stsci.edu",
    "services.swpc.noaa.gov",
    "imag-data.bgs.ac.uk",
    "eyes.nasa.gov",
    "network.satnogs.org",
    "service.earthscope.org",
    "geofon.gfz-potsdam.de",
    "earthquake.usgs.gov",
    "eida.geo.uib.no",
];

/// Outbound HTTP client enforcing HTTPS-only + host allowlist + honest diagnostics.
#[derive(Debug, Clone)]
pub struct AstroHttpClient {
    http: Client,
    allowed_hosts: Vec<String>,
}

impl AstroHttpClient {
    pub fn new(timeout_secs: u64) -> anyhow::Result<Self> {
        let http = Client::builder()
            .timeout(Duration::from_secs(timeout_secs.clamp(2, 120)))
            .user_agent(concat!("ApexAstro-RS/", env!("CARGO_PKG_VERSION")))
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        Ok(Self {
            http,
            allowed_hosts: DEFAULT_ALLOWED_HOSTS
                .iter()
                .map(|s| s.to_string())
                .collect(),
        })
    }

    /// Validate URL against scheme + host allowlist to block SSRF / private IP access.
    pub fn validate_url(&self, raw: &str) -> Result<Url, HonestDiagnostic> {
        let parsed = Url::parse(raw).map_err(|e| HonestDiagnostic {
            upstream: "ssrf_guard".to_string(),
            http_status: None,
            root_cause: format!("invalid URL '{raw}': {e}"),
            retry_after_secs: None,
            fallback_hint: Some(
                "Use a valid https:// URL pointing to an allowlisted archive.".into(),
            ),
        })?;

        if parsed.scheme() != "https" {
            return Err(HonestDiagnostic {
                upstream: "ssrf_guard".to_string(),
                http_status: None,
                root_cause: format!(
                    "blocked non-HTTPS scheme '{}' for URL '{raw}'",
                    parsed.scheme()
                ),
                retry_after_secs: None,
                fallback_hint: Some("Only HTTPS archive endpoints are permitted.".into()),
            });
        }

        let host = parsed.host_str().unwrap_or("").to_ascii_lowercase();
        let allowed = self.allowed_hosts.iter().any(|h| h == &host);
        if !allowed {
            return Err(HonestDiagnostic {
                upstream: "ssrf_guard".to_string(),
                http_status: None,
                root_cause: format!("host '{host}' is not on the astronomical archive allowlist"),
                retry_after_secs: None,
                fallback_hint: Some(
                    "Use an allowlisted astronomy archive (Fink, SIMBAD, VizieR, Gaia, MAST, DESI, MPC, NED)."
                        .into(),
                ),
            });
        }
        Ok(parsed)
    }

    /// Execute an allowlisted GET returning text with honest upstream error diagnostics.
    pub async fn get_text(
        &self,
        upstream: &str,
        url: &str,
        fallback_hint: &str,
    ) -> Result<String, HonestDiagnostic> {
        let parsed = self.validate_url(url)?;
        let resp = self
            .http
            .get(parsed)
            .send()
            .await
            .map_err(|e| HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: e.status().map(|s| s.as_u16()),
                root_cause: format!("HTTP request failed: {e}"),
                retry_after_secs: Some(30),
                fallback_hint: Some(fallback_hint.to_string()),
            })?;

        let status = resp.status();
        let retry_after = resp
            .headers()
            .get(reqwest::header::RETRY_AFTER)
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.parse::<u64>().ok());

        if !status.is_success() {
            let snippet = resp
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(240)
                .collect::<String>();
            return Err(HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: Some(status.as_u16()),
                root_cause: format!("upstream returned HTTP {status}: {snippet}"),
                retry_after_secs: retry_after.or(if status.as_u16() == 429 {
                    Some(60)
                } else {
                    None
                }),
                fallback_hint: Some(fallback_hint.to_string()),
            });
        }

        resp.text().await.map_err(|e| HonestDiagnostic {
            upstream: upstream.to_string(),
            http_status: Some(status.as_u16()),
            root_cause: format!("failed reading response body: {e}"),
            retry_after_secs: Some(15),
            fallback_hint: Some(fallback_hint.to_string()),
        })
    }

    /// Execute an allowlisted GET returning raw bytes (e.g. FITS cutouts).
    pub async fn get_bytes(
        &self,
        upstream: &str,
        url: &str,
        fallback_hint: &str,
    ) -> Result<Vec<u8>, HonestDiagnostic> {
        let parsed = self.validate_url(url)?;
        let resp = self
            .http
            .get(parsed)
            .send()
            .await
            .map_err(|e| HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: e.status().map(|s| s.as_u16()),
                root_cause: format!("HTTP request failed: {e}"),
                retry_after_secs: Some(30),
                fallback_hint: Some(fallback_hint.to_string()),
            })?;
        let status = resp.status();
        if !status.is_success() {
            return Err(HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: Some(status.as_u16()),
                root_cause: format!("upstream returned HTTP {status}"),
                retry_after_secs: if status.as_u16() == 429 {
                    Some(60)
                } else {
                    None
                },
                fallback_hint: Some(fallback_hint.to_string()),
            });
        }
        resp.bytes()
            .await
            .map(|b| b.to_vec())
            .map_err(|e| HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: Some(status.as_u16()),
                root_cause: format!("failed reading binary body: {e}"),
                retry_after_secs: Some(15),
                fallback_hint: Some(fallback_hint.to_string()),
            })
    }

    /// Execute an allowlisted GET returning raw bytes, following up to `max_redirects` HTTP
    /// redirects ONLY when every redirect target also passes the strict HTTPS host allowlist.
    pub async fn get_bytes_allowlisted_redirects(
        &self,
        upstream: &str,
        url: &str,
        fallback_hint: &str,
        max_redirects: usize,
    ) -> Result<Vec<u8>, HonestDiagnostic> {
        let mut current = url.to_string();
        for hop in 0..=max_redirects {
            let parsed = self.validate_url(&current)?;
            let resp = self
                .http
                .get(parsed)
                .send()
                .await
                .map_err(|e| HonestDiagnostic {
                    upstream: upstream.to_string(),
                    http_status: e.status().map(|s| s.as_u16()),
                    root_cause: format!("HTTP request failed: {e}"),
                    retry_after_secs: Some(30),
                    fallback_hint: Some(fallback_hint.to_string()),
                })?;
            let status = resp.status();
            if status.is_redirection() && hop < max_redirects {
                let loc = resp
                    .headers()
                    .get(reqwest::header::LOCATION)
                    .and_then(|v| v.to_str().ok())
                    .ok_or_else(|| HonestDiagnostic {
                        upstream: upstream.to_string(),
                        http_status: Some(status.as_u16()),
                        root_cause: format!("redirect HTTP {status} missing Location header"),
                        retry_after_secs: None,
                        fallback_hint: Some(fallback_hint.to_string()),
                    })?;
                current = loc.to_string();
                continue;
            }
            if !status.is_success() {
                return Err(HonestDiagnostic {
                    upstream: upstream.to_string(),
                    http_status: Some(status.as_u16()),
                    root_cause: format!("upstream returned HTTP {status}"),
                    retry_after_secs: if status.as_u16() == 429 {
                        Some(60)
                    } else {
                        None
                    },
                    fallback_hint: Some(fallback_hint.to_string()),
                });
            }
            return resp
                .bytes()
                .await
                .map(|b| b.to_vec())
                .map_err(|e| HonestDiagnostic {
                    upstream: upstream.to_string(),
                    http_status: Some(status.as_u16()),
                    root_cause: format!("failed reading binary body: {e}"),
                    retry_after_secs: Some(15),
                    fallback_hint: Some(fallback_hint.to_string()),
                });
        }
        Err(HonestDiagnostic {
            upstream: upstream.to_string(),
            http_status: None,
            root_cause: "exceeded maximum allowlisted redirects".into(),
            retry_after_secs: None,
            fallback_hint: Some(fallback_hint.to_string()),
        })
    }

    /// Execute an allowlisted `application/x-www-form-urlencoded` POST returning text.
    pub async fn post_form_text(
        &self,
        upstream: &str,
        url: &str,
        pairs: &[(&str, &str)],
        fallback_hint: &str,
    ) -> Result<String, HonestDiagnostic> {
        let parsed = self.validate_url(url)?;
        let resp = self
            .http
            .post(parsed)
            .form(pairs)
            .send()
            .await
            .map_err(|e| HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: e.status().map(|s| s.as_u16()),
                root_cause: format!("HTTP form POST failed: {e}"),
                retry_after_secs: Some(30),
                fallback_hint: Some(fallback_hint.to_string()),
            })?;
        let status = resp.status();
        if !status.is_success() {
            let snippet = resp
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(240)
                .collect::<String>();
            return Err(HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: Some(status.as_u16()),
                root_cause: format!("upstream returned HTTP {status}: {snippet}"),
                retry_after_secs: if status.as_u16() == 429 {
                    Some(60)
                } else {
                    None
                },
                fallback_hint: Some(fallback_hint.to_string()),
            });
        }
        resp.text().await.map_err(|e| HonestDiagnostic {
            upstream: upstream.to_string(),
            http_status: Some(status.as_u16()),
            root_cause: format!("failed reading form POST response body: {e}"),
            retry_after_secs: Some(15),
            fallback_hint: Some(fallback_hint.to_string()),
        })
    }

    /// Execute an allowlisted JSON POST returning text with honest diagnostics.
    pub async fn post_json_text<B: serde::Serialize + ?Sized>(
        &self,
        upstream: &str,
        url: &str,
        body: &B,
        fallback_hint: &str,
    ) -> Result<String, HonestDiagnostic> {
        let parsed = self.validate_url(url)?;
        let resp = self
            .http
            .post(parsed)
            .json(body)
            .send()
            .await
            .map_err(|e| HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: e.status().map(|s| s.as_u16()),
                root_cause: format!("HTTP POST failed: {e}"),
                retry_after_secs: Some(30),
                fallback_hint: Some(fallback_hint.to_string()),
            })?;
        let status = resp.status();
        if !status.is_success() {
            let snippet = resp
                .text()
                .await
                .unwrap_or_default()
                .chars()
                .take(240)
                .collect::<String>();
            return Err(HonestDiagnostic {
                upstream: upstream.to_string(),
                http_status: Some(status.as_u16()),
                root_cause: format!("upstream returned HTTP {status}: {snippet}"),
                retry_after_secs: if status.as_u16() == 429 {
                    Some(60)
                } else {
                    None
                },
                fallback_hint: Some(fallback_hint.to_string()),
            });
        }
        resp.text().await.map_err(|e| HonestDiagnostic {
            upstream: upstream.to_string(),
            http_status: Some(status.as_u16()),
            root_cause: format!("failed reading POST response body: {e}"),
            retry_after_secs: Some(15),
            fallback_hint: Some(fallback_hint.to_string()),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ssrf_guard_blocks_private_and_http_urls() {
        let client = AstroHttpClient::new(10).unwrap();
        assert!(client.validate_url("http://127.0.0.1:8080/secret").is_err());
        assert!(client
            .validate_url("https://169.254.169.254/latest")
            .is_err());
        assert!(client
            .validate_url("http://simbad.cds.unistra.fr/")
            .is_err());
        assert!(client
            .validate_url("https://simbad.cds.unistra.fr/simbad/sim-tap/sync")
            .is_ok());
        assert!(client
            .validate_url("https://api.fink-portal.org/api/v1/latests")
            .is_ok());
    }
}
