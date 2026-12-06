//! Declarative TOML/JSON triage policies (EDK self-evolution compatible).
//!
//! Storing detection thresholds and artifact filters as versioned declarative
//! policies lets agents tune false-positive rates over time and share
//! validated policies across the colony mesh.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use astro_core::HardwareTier;
use serde::{Deserialize, Serialize};

/// Declarative Layer 1 triage policy.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriagePolicy {
    pub name: String,
    pub version: String,
    /// Minimum peak SNR required for a cutout residual to pass Layer 1.
    pub min_cutout_snr: f64,
    /// Maximum peak-to-neighbor ratio before flagging a single-pixel cosmic ray spike.
    pub max_cosmic_ray_sharpness: f64,
    /// Minimum negative z-score sigma for a TESS single-transit dip candidate.
    pub min_transit_dip_sigma: f64,
    /// Minimum consecutive in-transit points required to suppress single-cadence glitches.
    pub min_transit_points: usize,
    /// Minimum normalized surprise score `[0.0, 1.0]` to emit a `CandidatePacket`.
    pub min_surprise_emit: f64,
    /// Whether to run local ONNX Runtime embeddings when hardware tier permits (`standard`+).
    pub enable_local_onnx: bool,
}

impl Default for TriagePolicy {
    fn default() -> Self {
        Self {
            name: "default_v1".to_string(),
            version: "1.0.0".to_string(),
            min_cutout_snr: 5.0,
            max_cosmic_ray_sharpness: 8.0,
            min_transit_dip_sigma: 4.0,
            min_transit_points: 3,
            min_surprise_emit: 0.55,
            enable_local_onnx: true,
        }
    }
}

impl TriagePolicy {
    /// Validate policy bounds before registering it into the live triage pipeline.
    pub fn validate(&self) -> Result<()> {
        anyhow::ensure!(
            !self.name.trim().is_empty(),
            "policy name must not be empty"
        );
        anyhow::ensure!(
            self.name
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-'),
            "policy name '{}' may only contain ASCII letters, digits, '_' or '-'",
            self.name
        );
        anyhow::ensure!(
            self.min_cutout_snr.is_finite() && self.min_cutout_snr >= 1.0,
            "min_cutout_snr must be >= 1.0"
        );
        anyhow::ensure!(
            self.min_transit_dip_sigma.is_finite() && self.min_transit_dip_sigma >= 1.5,
            "min_transit_dip_sigma must be >= 1.5"
        );
        anyhow::ensure!(
            self.min_transit_points >= 1 && self.min_transit_points <= 500,
            "min_transit_points must be in [1, 500]"
        );
        anyhow::ensure!(
            (0.0..=1.0).contains(&self.min_surprise_emit),
            "min_surprise_emit must be in [0.0, 1.0]"
        );
        Ok(())
    }

    /// Resolve whether ONNX triage is active given both policy preference and hardware tier.
    pub fn onnx_active_for_tier(&self, tier: HardwareTier) -> bool {
        self.enable_local_onnx && tier.allows_local_onnx()
    }
}

/// Filesystem store for declarative detector policies (`<data_dir>/policies/*.toml`).
pub struct PolicyStore {
    dir: PathBuf,
}

impl PolicyStore {
    pub fn new(dir: impl AsRef<Path>) -> Self {
        Self {
            dir: dir.as_ref().to_path_buf(),
        }
    }

    pub fn save(&self, policy: &TriagePolicy) -> Result<PathBuf> {
        policy.validate()?;
        std::fs::create_dir_all(&self.dir)
            .with_context(|| format!("failed creating policies dir {}", self.dir.display()))?;
        let path = self.dir.join(format!("{}.toml", policy.name));
        let raw = toml::to_string_pretty(policy)?;
        std::fs::write(&path, raw)
            .with_context(|| format!("failed writing policy {}", path.display()))?;
        Ok(path)
    }

    pub fn load(&self, name: &str) -> Result<TriagePolicy> {
        let path = self.dir.join(format!("{name}.toml"));
        let raw = std::fs::read_to_string(&path)
            .with_context(|| format!("policy '{}' not found at {}", name, path.display()))?;
        let policy: TriagePolicy = toml::from_str(&raw)?;
        policy.validate()?;
        Ok(policy)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn policy_validation_and_tier_gating() {
        let pol = TriagePolicy::default();
        assert!(pol.validate().is_ok());
        assert!(!pol.onnx_active_for_tier(HardwareTier::Nano));
        assert!(!pol.onnx_active_for_tier(HardwareTier::Micro));
        assert!(pol.onnx_active_for_tier(HardwareTier::Standard));

        let mut bad = pol.clone();
        bad.name = "../escape".into();
        assert!(bad.validate().is_err());
    }
}
