use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Hardware capability tier matching `ApexOS-RS`'s `APEX_TIER` convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HardwareTier {
    /// Pi Zero 2W / ultra-constrained edge: statistical/wavelet triage only.
    Nano,
    /// Pi 4 (1–2 GB): statistical/wavelet triage, offload ONNX/VLM to mesh/API.
    Micro,
    /// Pi 5 / x86 mini-PC: quantized local ONNX triage + local SQLite/Parquet store.
    Standard,
    /// Workstation with GPU: local ONNX + VLM captioning + batch archive mining.
    Pro,
    /// High-VRAM GPU / DGX node: full local VLM + high-throughput parallel archive mining.
    Titan,
}

impl HardwareTier {
    /// Read tier from `APEX_TIER` env var (defaults to `Standard`).
    pub fn from_env() -> Self {
        match std::env::var("APEX_TIER")
            .unwrap_or_else(|_| "standard".to_string())
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "nano" => Self::Nano,
            "micro" => Self::Micro,
            "standard" => Self::Standard,
            "pro" => Self::Pro,
            "titan" => Self::Titan,
            _ => Self::Standard,
        }
    }

    /// Whether local ONNX Runtime triage models should be enabled on this tier.
    pub fn allows_local_onnx(self) -> bool {
        self >= Self::Standard
    }

    /// Whether local VLM triplet captioning & batch archive mining are enabled on this tier.
    pub fn allows_local_vlm(self) -> bool {
        self >= Self::Pro
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Nano => "nano",
            Self::Micro => "micro",
            Self::Standard => "standard",
            Self::Pro => "pro",
            Self::Titan => "titan",
        }
    }
}

/// Resolve the standalone ApexAstro data directory (`APEX_ASTRO_DATA_DIR` or `~/.apex-astro`).
pub fn default_data_dir() -> PathBuf {
    if let Ok(dir) = std::env::var("APEX_ASTRO_DATA_DIR") {
        if !dir.trim().is_empty() {
            return PathBuf::from(dir);
        }
    }
    dirs_next::home_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join(".apex-astro")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tier_capabilities_follow_spec() {
        assert!(!HardwareTier::Nano.allows_local_onnx());
        assert!(!HardwareTier::Micro.allows_local_onnx());
        assert!(HardwareTier::Standard.allows_local_onnx());
        assert!(!HardwareTier::Standard.allows_local_vlm());
        assert!(HardwareTier::Pro.allows_local_vlm());
        assert!(HardwareTier::Titan.allows_local_vlm());
    }
}
