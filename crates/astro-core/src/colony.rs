//! Zero-coupling `ApexOS-RS` / `CerebroCortex` memory & procedure handoff payloads.
//!
//! Keeps `ApexAstro-RS` 100% standalone (no dependency on `agentd` or `cerebro`),
//! while formatting discoveries and validated detector policies into exact
//! `cerebro-mcp` `remember` / `store_procedure` argument shapes for seamless
//! colony integration and nightly `dream_run` consolidation.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::primitives::CandidatePacket;

/// Ready-to-invoke `cerebro-mcp` tool payload (`tool` + `arguments`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CerebroHandoffPayload {
    pub mcp_server: String,
    pub tool: String,
    pub arguments: Value,
}

/// Format an investigated `CandidatePacket` as a shared `cerebro-mcp` `remember` payload.
pub fn candidate_to_cerebro_memory(
    candidate: &CandidatePacket,
    agent_id: &str,
) -> CerebroHandoffPayload {
    let coord_str = candidate
        .coord
        .map(|c| {
            format!(
                "{} (RA={:.5}, Dec={:.5})",
                c.to_sexagesimal(),
                c.ra_deg,
                c.dec_deg
            )
        })
        .unwrap_or_else(|| "no-sky-coord".to_string());

    let content = format!(
        "ApexAstro discovery candidate `{}` [{} / {}]: {} | pos={} | surprise={:.3}, SNR={:.2}, detector={}, flags={:?}, artifacts={:?}",
        candidate.source_id,
        candidate.domain.as_str(),
        candidate.source,
        candidate.summary,
        coord_str,
        candidate.score.surprise,
        candidate.score.snr,
        candidate.score.detector,
        candidate.score.flags,
        candidate.artifact_paths
    );

    let salience = (0.55 + 0.40 * candidate.score.surprise).clamp(0.55, 0.95);
    let tags = vec![
        "project:apexastro-rs".to_string(),
        "discovery".to_string(),
        format!("domain:{}", candidate.domain.as_str()),
        format!("source:{}", candidate.source),
    ];

    CerebroHandoffPayload {
        mcp_server: "cerebro-cortex".to_string(),
        tool: "remember".to_string(),
        arguments: json!({
            "agent_id": agent_id,
            "content": content,
            "memory_type": "episodic",
            "visibility": "shared",
            "salience": (salience * 100.0).round() / 100.0,
            "tags": tags,
        }),
    }
}

/// Format a validated detector policy + benchmark scores as a `cerebro-mcp` `store_procedure`
/// payload so validated detection rules propagate across the colony mesh during `dream_run`.
pub fn policy_to_cerebro_procedure(
    policy_name: &str,
    policy_toml: &str,
    precision: f64,
    recall: f64,
    f1_score: f64,
    agent_id: &str,
) -> CerebroHandoffPayload {
    let content = format!(
        "ApexAstro-RS validated Layer 1 triage detector `{policy_name}` (offline benchmark: precision={precision:.3}, recall={recall:.3}, F1={f1_score:.3}).\n\nDeclarative TOML policy:\n```toml\n{policy_toml}\n```"
    );

    CerebroHandoffPayload {
        mcp_server: "cerebro-cortex".to_string(),
        tool: "store_procedure".to_string(),
        arguments: json!({
            "agent_id": agent_id,
            "content": content,
            "tags": [
                "project:apexastro-rs",
                "procedure",
                "triage-policy",
                format!("policy:{policy_name}"),
            ],
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{AnomalyScore, DomainTag, Epoch, SignalModality, SkyCoord};

    #[test]
    fn formats_cerebro_memory_and_procedure_payloads() {
        let pkt = CandidatePacket::new(
            "ZTF26acibmps",
            "rubin_fink",
            DomainTag::OpticalTransient,
            SignalModality::Image2d,
            Epoch::now(),
            AnomalyScore {
                surprise: 0.948,
                snr: 24.78,
                detector: "cutout_v1".into(),
                flags: vec!["psf_consistent_profile".into()],
            },
            "Host galaxy supernova candidate",
        )
        .with_coord(SkyCoord::new(120.7517, 25.4807).ok());

        let mem = candidate_to_cerebro_memory(&pkt, "CASTOR");
        assert_eq!(mem.tool, "remember");
        assert_eq!(mem.arguments["visibility"], "shared");
        assert!(mem.arguments["content"]
            .as_str()
            .unwrap()
            .contains("ZTF26acibmps"));

        let proc = policy_to_cerebro_procedure(
            "strict_v2",
            "min_cutout_snr = 6.0",
            0.95,
            0.90,
            0.924,
            "CASTOR",
        );
        assert_eq!(proc.tool, "store_procedure");
        assert!(proc.arguments["content"]
            .as_str()
            .unwrap()
            .contains("strict_v2"));
    }
}
