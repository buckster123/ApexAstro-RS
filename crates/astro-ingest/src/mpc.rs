//! Minor Planet Center (MPC) NEO Confirmation Page connector & Taurid Resonant Swarm Sentinel.
//!
//! Fetches live unconfirmed Near-Earth Objects from `minorplanetcenter.net/iau/NEO/neocp.txt`
//! and flags candidates aligned with the 7:2 Jupiter-resonant Taurid meteoroid/boulder swarm
//! (key close-approach windows in 2025, 2032, and 2036).

use anyhow::Result;
use astro_core::{
    AnomalyScore, CandidatePacket, DomainTag, Epoch, HonestDiagnostic, SignalModality, SkyCoord,
};
use async_trait::async_trait;
use chrono::{Datelike, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::client::AstroHttpClient;
use crate::IngestSource;

/// Northern Taurid radiant (~RA 58°, Dec +22°) and Southern Taurid radiant (~RA 52°, Dec +14°).
const NORTHERN_TAURID_RADIANT: (f64, f64) = (58.0, 22.0);
const SOUTHERN_TAURID_RADIANT: (f64, f64) = (52.0, 14.0);
/// Known 7:2 Jupiter-resonance Taurid swarm close-encounter years.
const RESONANT_SWARM_YEARS: &[i32] = &[2025, 2029, 2032, 2036];

/// Parsed entry from the MPC NEO Confirmation Page (`neocp.txt`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MpcNeoEntry {
    pub temp_desig: String,
    pub neo_score: u32,
    pub coord: SkyCoord,
    pub v_mag: f64,
    pub n_obs: u32,
    pub arc_days: f64,
    pub h_mag: Option<f64>,
    pub not_seen_days: Option<f64>,
    pub taurid_assessment: TauridAssessment,
}

/// Evaluation of whether an observation aligns with the Taurid resonant stream.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TauridAssessment {
    pub in_season_window: bool,
    pub resonant_swarm_year: bool,
    pub min_radiant_sep_deg: f64,
    pub near_taurid_radiant: bool,
    pub note: String,
}

/// Assess a sky position and epoch against the Taurid complex radiants and resonant swarm years.
pub fn assess_taurid_swarm(coord: SkyCoord, epoch: Epoch) -> TauridAssessment {
    let dt = epoch.to_utc().unwrap_or_else(Utc::now);
    let year = dt.year();
    let month = dt.month();
    let day = dt.day();

    // Taurid activity spans mid-October through early December (peaks Oct 29 – Nov 12)
    let in_season_window = (month == 10 && day >= 15) || month == 11 || (month == 12 && day <= 10);
    let resonant_swarm_year = RESONANT_SWARM_YEARS.contains(&year);

    let nt = SkyCoord::new(NORTHERN_TAURID_RADIANT.0, NORTHERN_TAURID_RADIANT.1).unwrap();
    let st = SkyCoord::new(SOUTHERN_TAURID_RADIANT.0, SOUTHERN_TAURID_RADIANT.1).unwrap();
    let sep_nt = coord.separation_arcsec(&nt) / 3600.0;
    let sep_st = coord.separation_arcsec(&st) / 3600.0;
    let min_sep = sep_nt.min(sep_st);
    let near_radiant = min_sep <= 25.0;

    let note = if in_season_window && near_radiant {
        if resonant_swarm_year {
            format!(
                "HIGH PRIORITY: inside Taurid resonant-swarm year ({year}) & within {min_sep:.1}° of Taurid radiant"
            )
        } else {
            format!("Within {min_sep:.1}° of Taurid complex radiant during active season")
        }
    } else if near_radiant {
        format!("Within {min_sep:.1}° of Taurid radiant (outside Oct 15–Dec 10 core window)")
    } else {
        format!("Outside Taurid radiant corridor (nearest radiant {min_sep:.1}° away)")
    };

    TauridAssessment {
        in_season_window,
        resonant_swarm_year,
        min_radiant_sep_deg: (min_sep * 100.0).round() / 100.0,
        near_taurid_radiant: near_radiant,
        note,
    }
}

/// Connector for the live Minor Planet Center NEO Confirmation Page (`neocp.txt`).
#[derive(Debug, Clone)]
pub struct MpcNeocpConnector {
    client: AstroHttpClient,
}

impl MpcNeocpConnector {
    pub fn new(client: AstroHttpClient) -> Self {
        Self { client }
    }

    /// Fetch and parse all current unconfirmed NEO candidates from the live MPC NEOCP feed.
    pub async fn fetch_entries(&self) -> Result<Vec<MpcNeoEntry>, HonestDiagnostic> {
        let text = self
            .client
            .get_text(
                "mpc_neocp",
                "https://www.minorplanetcenter.net/iau/NEO/neocp.txt",
                "MPC NEOCP temporarily unreachable; retry in 60s.",
            )
            .await?;
        Ok(Self::parse_neocp_text(&text))
    }

    /// Parse standard MPC `neocp.txt` lines into structured entries (offline unit-testable).
    ///
    /// Example line:
    /// `A11KCQj 100 2026 12 06.8   7.6021  -6.7093 14.9 Added Dec. 6.89 UT               3   0.02 18.2  0.220`
    pub fn parse_neocp_text(raw: &str) -> Vec<MpcNeoEntry> {
        let mut out = Vec::new();
        for line in raw.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            if tokens.len() < 11 {
                continue;
            }
            let temp_desig = tokens[0].to_string();
            let Ok(neo_score) = tokens[1].parse::<u32>() else {
                continue;
            };
            let Ok(year) = tokens[2].parse::<i32>() else {
                continue;
            };
            let Ok(month) = tokens[3].parse::<u32>() else {
                continue;
            };
            let Ok(day_frac) = tokens[4].parse::<f64>() else {
                continue;
            };
            let Ok(ra_hours) = tokens[5].parse::<f64>() else {
                continue;
            };
            let Ok(dec_deg) = tokens[6].parse::<f64>() else {
                continue;
            };
            let Ok(v_mag) = tokens[7].parse::<f64>() else {
                continue;
            };

            let Ok(coord) = SkyCoord::new(ra_hours * 15.0, dec_deg) else {
                continue;
            };

            // Trailing 4 numeric columns: n_obs, arc_days, H_mag, not_seen_days
            let n = tokens.len();
            let not_seen_days = tokens[n - 1].parse::<f64>().ok();
            let h_mag = tokens[n - 2].parse::<f64>().ok();
            let arc_days = tokens[n - 3].parse::<f64>().unwrap_or(0.0);
            let n_obs = tokens[n - 4].parse::<u32>().unwrap_or(0);

            let day_int = day_frac.floor().max(1.0) as u32;
            let frac_secs = ((day_frac - day_int as f64).max(0.0) * 86_400.0) as u32;
            let epoch = NaiveDate::from_ymd_opt(year, month, day_int)
                .and_then(|d| {
                    let h = (frac_secs / 3600).min(23);
                    let m = ((frac_secs % 3600) / 60).min(59);
                    let s = (frac_secs % 60).min(59);
                    d.and_hms_opt(h, m, s)
                })
                .map(|ndt| Epoch::from_utc(ndt.and_utc()))
                .unwrap_or_else(Epoch::now);

            let taurid_assessment = assess_taurid_swarm(coord, epoch);
            out.push(MpcNeoEntry {
                temp_desig,
                neo_score,
                coord,
                v_mag,
                n_obs,
                arc_days,
                h_mag,
                not_seen_days,
                taurid_assessment,
            });
        }
        out
    }

    /// Convert ALL parsed NEOCP entries into `CandidatePacket`s, sorted by
    /// `surprise DESC` (tie-breaking on `neo_score DESC`) BEFORE applying `limit`.
    pub fn entries_to_candidates(entries: Vec<MpcNeoEntry>, limit: usize) -> Vec<CandidatePacket> {
        let mut out: Vec<(u32, CandidatePacket)> = Vec::with_capacity(entries.len());
        for e in entries {
            let is_taurid =
                e.taurid_assessment.in_season_window && e.taurid_assessment.near_taurid_radiant;
            let domain = if is_taurid {
                DomainTag::TauridSwarm
            } else {
                DomainTag::NearEarthObject
            };

            // Prioritize bright, high-NEO-score, freshly posted, or Taurid-aligned candidates
            let score_norm = (e.neo_score as f64 / 100.0).clamp(0.0, 1.0);
            let brightness_boost = ((22.5 - e.v_mag) / 10.0).clamp(0.0, 0.35);
            let taurid_boost = if is_taurid { 0.15 } else { 0.0 };
            let surprise = (0.45 * score_norm + brightness_boost + taurid_boost).clamp(0.1, 0.99);

            let mut flags = vec![format!("neo_score:{}", e.neo_score)];
            if e.v_mag <= 18.0 {
                flags.push("bright_neo".to_string());
            }
            if is_taurid {
                flags.push("taurid_stream_aligned".to_string());
            }

            let summary = format!(
                "MPC NEOCP {} (score={}, V={:.1}, obs={}, arc={:.2}d) — {}",
                e.temp_desig, e.neo_score, e.v_mag, e.n_obs, e.arc_days, e.taurid_assessment.note
            );
            let mut pkt = CandidatePacket::new(
                e.temp_desig.clone(),
                "mpc_neocp",
                domain,
                SignalModality::CatalogRow,
                Epoch::now(),
                AnomalyScore {
                    surprise: (surprise * 1000.0).round() / 1000.0,
                    snr: ((25.0 - e.v_mag).max(1.0) * 3.0 * 100.0).round() / 100.0,
                    detector: "mpc_neocp_taurid_sentinel".to_string(),
                    flags,
                },
                summary,
            )
            .with_coord(Some(e.coord));
            pkt.metrics = json!({
                "neo_score": e.neo_score,
                "v_mag": e.v_mag,
                "h_mag": e.h_mag,
                "n_obs": e.n_obs,
                "arc_days": e.arc_days,
                "not_seen_days": e.not_seen_days,
                "taurid": e.taurid_assessment,
            });
            out.push((e.neo_score, pkt));
        }
        out.sort_by(|a, b| {
            b.1.score
                .surprise
                .total_cmp(&a.1.score.surprise)
                .then_with(|| b.0.cmp(&a.0))
        });
        out.into_iter().take(limit).map(|(_, pkt)| pkt).collect()
    }
}

#[async_trait]
impl IngestSource for MpcNeocpConnector {
    fn name(&self) -> &str {
        "mpc_neocp"
    }

    fn domain(&self) -> DomainTag {
        DomainTag::NearEarthObject
    }

    async fn fetch_candidates(&self, limit: usize) -> Result<Vec<CandidatePacket>> {
        let entries = self.fetch_entries().await.map_err(|d| {
            anyhow::anyhow!(
                "{} (http={:?}): {}",
                d.upstream,
                d.http_status,
                d.root_cause
            )
        })?;
        Ok(Self::entries_to_candidates(entries, limit.clamp(1, 100)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_real_mpc_neocp_fixture_and_flags_taurid_radiant() {
        let fixture = "\
A11KCQj 100 2026 12 06.8   7.6021  -6.7093 14.9 Added Dec. 6.89 UT               3   0.02 18.2  0.220
Sar3033  98 2026 12 06.8   3.3062 +25.2117 19.1 Updated Dec. 7.01 UT            59   0.22 29.9  0.012
";
        let entries = MpcNeocpConnector::parse_neocp_text(fixture);
        assert_eq!(entries.len(), 2);

        assert_eq!(entries[0].temp_desig, "A11KCQj");
        assert_eq!(entries[0].neo_score, 100);
        assert!((entries[0].v_mag - 14.9).abs() < 1e-6);
        assert_eq!(entries[0].n_obs, 3);

        // Sar3033 is at RA 3.3062h = 49.59°, Dec +25.21° on Dec 6 — right inside the Taurid radiant!
        assert_eq!(entries[1].temp_desig, "Sar3033");
        assert!(entries[1].taurid_assessment.in_season_window);
        assert!(entries[1].taurid_assessment.near_taurid_radiant);

        // Must sort by surprise DESC BEFORE applying limit (Sar3033 beats A11KCQj).
        let top1 = MpcNeocpConnector::entries_to_candidates(entries.clone(), 1);
        assert_eq!(top1.len(), 1);
        assert_eq!(top1[0].source_id, "Sar3033");
        assert_eq!(top1[0].domain, DomainTag::TauridSwarm);

        let all = MpcNeocpConnector::entries_to_candidates(entries, 10);
        assert_eq!(all.len(), 2);
        assert!(all[0].score.surprise >= all[1].score.surprise);
    }
}
