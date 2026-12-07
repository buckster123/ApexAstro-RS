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

/// Build a Morning Discovery Digest from ranked candidates.
pub fn build_morning_digest(
    candidates: Vec<CandidatePacket>,
    min_surprise: f64,
    per_domain_limit: usize,
) -> DigestReport {
    let generated_at = Utc::now().format("%Y-%m-%d %H:%M UTC").to_string();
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
}
