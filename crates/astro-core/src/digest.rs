//! Morning Discovery Digest generator & zero-copy tabular export helpers.
//!
//! Summarizes top-ranked candidates from `CandidateStore` into a compact,
//! human- and agent-readable Markdown + JSON briefing grouped by scientific domain.

use std::collections::BTreeMap;
use std::path::Path;

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};

use crate::primitives::CandidatePacket;

/// One domain group in the Morning Discovery Digest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DigestSection {
    pub domain: String,
    pub label: String,
    pub count: usize,
    pub top_candidates: Vec<CandidatePacket>,
}

/// Complete structured + Markdown Morning Discovery Digest.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DigestReport {
    pub generated_at: String,
    pub total_candidates: usize,
    pub min_surprise: f64,
    pub sections: Vec<DigestSection>,
    pub markdown: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub saved_path: Option<String>,
}

/// Deduplicate multi-epoch scans by `(source, source_id)`, keeping the latest
/// observation (`created_at`, then `epoch.mjd`, then `surprise`) while preserving
/// any rendered `artifact_paths` from earlier rows if the latest row lacks them.
/// Returns candidates sorted by descending `surprise`.
pub fn dedupe_latest_by_source(candidates: Vec<CandidatePacket>) -> Vec<CandidatePacket> {
    let mut best: BTreeMap<(String, String), CandidatePacket> = BTreeMap::new();
    for c in candidates {
        let key = (c.source.clone(), c.source_id.clone());
        match best.get_mut(&key) {
            None => {
                best.insert(key, c);
            }
            Some(existing) => {
                let c_newer = (c.created_at, c.epoch.mjd.to_bits())
                    > (existing.created_at, existing.epoch.mjd.to_bits())
                    || (c.created_at == existing.created_at
                        && c.epoch.mjd == existing.epoch.mjd
                        && c.score.surprise > existing.score.surprise);
                if c_newer {
                    let prev_artifacts = std::mem::take(&mut existing.artifact_paths);
                    *existing = c;
                    if existing.artifact_paths.is_empty() {
                        existing.artifact_paths = prev_artifacts;
                    }
                } else if existing.artifact_paths.is_empty() && !c.artifact_paths.is_empty() {
                    existing.artifact_paths = c.artifact_paths;
                }
            }
        }
    }
    let mut out: Vec<CandidatePacket> = best.into_values().collect();
    out.sort_by(|a, b| {
        b.score
            .surprise
            .total_cmp(&a.score.surprise)
            .then_with(|| b.created_at.cmp(&a.created_at))
    });
    out
}

/// Build a Morning Discovery Digest from ranked candidates (deduplicated by
/// `(source, source_id)` keeping the latest epoch so recurring scans never repeat
/// the same object in top-N lists).
pub fn build_morning_digest(
    candidates: Vec<CandidatePacket>,
    min_surprise: f64,
    per_domain_limit: usize,
) -> DigestReport {
    let generated_at = Utc::now().format("%Y-%m-%d %H:%M UTC").to_string();
    let candidates = dedupe_latest_by_source(candidates);
    let total_candidates = candidates.len();

    let mut grouped: BTreeMap<String, Vec<CandidatePacket>> = BTreeMap::new();
    for c in candidates {
        grouped
            .entry(c.domain.as_str().to_string())
            .or_default()
            .push(c);
    }

    let order = [
        ("optical_transient", "Optical Transients (Rubin / Fink)"),
        ("taurid_swarm", "Taurid Resonant Swarm Alerts (MPC)"),
        ("near_earth_object", "Near-Earth Objects (MPC NEOCP)"),
        (
            "single_transit_exoplanet",
            "Single-Transit Exoplanet Dips (TESS)",
        ),
        (
            "archival_cutout_anomaly",
            "Archival Cutout Morphology Anomalies (DESI / Hubble)",
        ),
        ("radio_waterfall", "Radio / SDR Waterfall Anomalies"),
        (
            "space_weather",
            "Space Weather & Aurora Nowcast (NOAA SWPC / INTERMAGNET)",
        ),
        (
            "spacecraft_telemetry",
            "Deep Space Network & SatNOGS Telemetry",
        ),
        ("terrestrial_sensor", "Terrestrial Sensor Anomalies"),
    ];

    let mut sections = Vec::new();
    for (key, label) in order {
        if let Some(mut list) = grouped.remove(key) {
            list.sort_by(|a, b| b.score.surprise.total_cmp(&a.score.surprise));
            let count = list.len();
            list.truncate(per_domain_limit.max(1));
            sections.push(DigestSection {
                domain: key.to_string(),
                label: label.to_string(),
                count,
                top_candidates: list,
            });
        }
    }
    // Include any custom domains
    for (key, mut list) in grouped {
        list.sort_by(|a, b| b.score.surprise.total_cmp(&a.score.surprise));
        let count = list.len();
        list.truncate(per_domain_limit.max(1));
        sections.push(DigestSection {
            domain: key.clone(),
            label: format!("Custom Domain ({key})"),
            count,
            top_candidates: list,
        });
    }

    let mut md = String::from("# ApexAstro-RS Morning Discovery Digest\n\n");
    md.push_str(&format!(
        "- **Generated:** {generated_at}\n- **Candidates Meeting Threshold (`surprise >= {min_surprise:.2}`):** {total_candidates}\n\n"
    ));

    if sections.is_empty() {
        md.push_str("_No candidates above threshold yet. Run `apex-astro scan --source fink`, `apex-astro scan --source mpc`, or `apex-astro mine-desi`._\n");
    } else {
        for sec in &sections {
            md.push_str(&format!("## {} ({})\n\n", sec.label, sec.count));
            for c in &sec.top_candidates {
                let pos = c
                    .coord
                    .map(|p| p.to_sexagesimal())
                    .unwrap_or_else(|| "n/a".to_string());
                md.push_str(&format!(
                    "- **`{}`** · `surprise={:.3}` · `SNR={:.1}` · `{}` — {}\n",
                    c.source_id, c.score.surprise, c.score.snr, pos, c.summary
                ));
                if let Some(art) = c.artifact_paths.first() {
                    md.push_str(&format!("  - Artifact: `{art}`\n"));
                }
            }
            md.push('\n');
        }
    }

    DigestReport {
        generated_at,
        total_candidates,
        min_surprise,
        sections,
        markdown: md,
        saved_path: None,
    }
}

/// Export candidate summaries as zero-copy JSONL for `astro-sandbox` Python scripts.
pub fn export_candidates_jsonl(
    candidates: &[CandidatePacket],
    path: impl AsRef<Path>,
) -> Result<usize> {
    if let Some(parent) = path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed creating export directory {}", parent.display())
            })?;
        }
    }
    let mut out = String::new();
    for c in candidates {
        out.push_str(&serde_json::to_string(c)?);
        out.push('\n');
    }
    std::fs::write(path.as_ref(), out)
        .with_context(|| format!("failed writing JSONL export to {}", path.as_ref().display()))?;
    Ok(candidates.len())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnomalyScore, DomainTag, Epoch, SignalModality, SkyCoord};

    #[test]
    fn builds_grouped_morning_digest_markdown() {
        let c1 = CandidatePacket::new(
            "ZTF26acibmps",
            "rubin_fink",
            DomainTag::OpticalTransient,
            SignalModality::Image2d,
            Epoch::now(),
            AnomalyScore {
                surprise: 0.95,
                snr: 24.8,
                detector: "cutout_v1".into(),
                flags: vec![],
            },
            "Supernova off SDSS host galaxy",
        )
        .with_coord(SkyCoord::new(120.7517, 25.4807).ok());

        let c2 = CandidatePacket::new(
            "Sar3033",
            "mpc_neocp",
            DomainTag::TauridSwarm,
            SignalModality::CatalogRow,
            Epoch::now(),
            AnomalyScore {
                surprise: 0.93,
                snr: 17.7,
                detector: "mpc_neocp_taurid_sentinel".into(),
                flags: vec![],
            },
            "Within 8.3 deg of Taurid radiant",
        );

        let report = build_morning_digest(vec![c1, c2], 0.5, 5);
        assert_eq!(report.total_candidates, 2);
        assert_eq!(report.sections.len(), 2);
        assert!(report.markdown.contains("ZTF26acibmps"));
        assert!(report.markdown.contains("Sar3033"));
    }

    #[test]
    fn dedupes_recurring_scans_by_source_id_keeping_latest_epoch() {
        let older_epoch = Epoch::from_mjd(61016.0);
        let newer_epoch = Epoch::from_mjd(61016.012);
        let mut old_neo = CandidatePacket::new(
            "Sar3033",
            "mpc_neocp",
            DomainTag::TauridSwarm,
            SignalModality::CatalogRow,
            older_epoch,
            AnomalyScore {
                surprise: 0.93,
                snr: 17.7,
                detector: "mpc_neocp_taurid_sentinel".into(),
                flags: vec![],
            },
            "Earlier position",
        )
        .with_coord(SkyCoord::new(49.59, 25.21).ok());
        old_neo.created_at = Utc::now() - chrono::Duration::minutes(17);
        old_neo.artifact_paths = vec!["/tmp/sar3033.png".into()];

        let new_neo = CandidatePacket::new(
            "Sar3033",
            "mpc_neocp",
            DomainTag::TauridSwarm,
            SignalModality::CatalogRow,
            newer_epoch,
            AnomalyScore {
                surprise: 0.932,
                snr: 17.7,
                detector: "mpc_neocp_taurid_sentinel".into(),
                flags: vec![],
            },
            "Moved 4 arcmin",
        )
        .with_coord(SkyCoord::new(49.66, 25.24).ok());

        let report = build_morning_digest(vec![old_neo, new_neo], 0.45, 5);
        assert_eq!(report.total_candidates, 1);
        assert_eq!(report.sections[0].count, 1);
        let kept = &report.sections[0].top_candidates[0];
        assert_eq!(kept.summary, "Moved 4 arcmin");
        assert_eq!(kept.artifact_paths, vec!["/tmp/sar3033.png".to_string()]);
    }
}
