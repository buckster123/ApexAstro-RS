//! Tier-aware ONNX Runtime (`ort`) Cutout Embedder (Phase 3 Layer 1 ML Engine).
//!
//! - Enabled at compile time via `--features onnx` (uses `ort 2.0.0-rc.9`, matching
//!   `ApexOS-RS` and `CerebroCortex-RS`).
//! - Gated at runtime by `HardwareTier::allows_local_onnx()` (`standard` / `pro` / `titan`).
//! - On `nano`/`micro` tiers, or when compiled without `--features onnx`, or when no
//!   `.onnx` weights are present on disk, `resolve_cutout_embedder()` transparently falls
//!   back to the pure-Rust `MorphologyEmbedder` and surfaces an honest status string.

use std::path::{Path, PathBuf};

use astro_core::{HardwareTier, Image2D};
use serde::{Deserialize, Serialize};

use crate::embeddings::{CutoutEmbedder, MorphologyEmbedder};

/// Configuration for loading an optional local ONNX vision/autoencoder model.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OnnxModelConfig {
    pub model_path: PathBuf,
    pub input_size: usize,
    pub channels: usize,
    pub name: String,
}

impl OnnxModelConfig {
    pub fn default_clip_path(data_dir: &Path) -> Self {
        Self {
            model_path: data_dir.join("models").join("cutout_encoder.onnx"),
            input_size: 64,
            channels: 3,
            name: "onnx_cutout_encoder".to_string(),
        }
    }
}

/// Resolution outcome describing which Layer 1 embedder is active and why.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbedderSelection {
    pub active_backend: String,
    pub onnx_compiled: bool,
    pub tier_allows_onnx: bool,
    pub note: String,
}

/// Bilinearly resize and arcsinh-normalize an `Image2D` into an NCHW `[1, C, H, W]` `f32` buffer.
pub fn preprocess_image_nchw(image: &Image2D, size: usize, channels: usize) -> Vec<f32> {
    let valid = image.finite_valid_values();
    let (vmin, vmax) = if valid.is_empty() {
        (0.0, 1.0)
    } else {
        let mut s = valid;
        s.sort_by(|a, b| a.total_cmp(b));
        let lo = s[(s.len() as f64 * 0.01) as usize];
        let hi = s[((s.len() as f64 * 0.995) as usize).min(s.len() - 1)];
        (lo, hi)
    };
    let span = (vmax - vmin).max(1e-9);
    let a = 0.08_f64;
    let denom = (1.0 / a).asinh();

    let mut plane = Vec::with_capacity(size * size);
    for py in 0..size {
        let fy = if size > 1 {
            (py as f64) * ((image.height.saturating_sub(1)) as f64) / ((size - 1) as f64)
        } else {
            0.0
        };
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(image.height.saturating_sub(1));
        let wy = fy - y0 as f64;
        for px in 0..size {
            let fx = if size > 1 {
                (px as f64) * ((image.width.saturating_sub(1)) as f64) / ((size - 1) as f64)
            } else {
                0.0
            };
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(image.width.saturating_sub(1));
            let wx = fx - x0 as f64;

            let p00 = finite_or(image.get(x0, y0), vmin);
            let p10 = finite_or(image.get(x1, y0), vmin);
            let p01 = finite_or(image.get(x0, y1), vmin);
            let p11 = finite_or(image.get(x1, y1), vmin);
            let top = p00 * (1.0 - wx) + p10 * wx;
            let bot = p01 * (1.0 - wx) + p11 * wx;
            let val = top * (1.0 - wy) + bot * wy;

            let norm = ((val - vmin) / span).clamp(0.0, 1.0);
            let stretched = ((norm / a).asinh() / denom).clamp(0.0, 1.0);
            plane.push(stretched as f32);
        }
    }

    let mut out = Vec::with_capacity(channels * size * size);
    for _ in 0..channels.max(1) {
        out.extend_from_slice(&plane);
    }
    out
}

fn finite_or(v: Option<f64>, fallback: f64) -> f64 {
    match v {
        Some(x) if x.is_finite() => x,
        _ => fallback,
    }
}

#[cfg(feature = "onnx")]
pub struct OnnxCutoutEmbedder {
    session: std::sync::Mutex<ort::session::Session>,
    config: OnnxModelConfig,
    embedding_dim: usize,
}

#[cfg(feature = "onnx")]
impl OnnxCutoutEmbedder {
    pub fn load(config: OnnxModelConfig) -> anyhow::Result<Self> {
        let session = ort::session::Session::builder()?.commit_from_file(&config.model_path)?;
        Ok(Self {
            session: std::sync::Mutex::new(session),
            config,
            embedding_dim: 0,
        })
    }
}

#[cfg(feature = "onnx")]
impl CutoutEmbedder for OnnxCutoutEmbedder {
    fn name(&self) -> &str {
        &self.config.name
    }

    fn dim(&self) -> usize {
        self.embedding_dim
    }

    fn embed(&self, image: &Image2D) -> anyhow::Result<Vec<f32>> {
        let data = preprocess_image_nchw(image, self.config.input_size, self.config.channels);
        let shape = [
            1usize,
            self.config.channels,
            self.config.input_size,
            self.config.input_size,
        ];
        let input = ort::value::Tensor::from_array((shape, data))?;
        let mut guard = self
            .session
            .lock()
            .map_err(|_| anyhow::anyhow!("ONNX session mutex poisoned"))?;
        let outputs = guard.run(ort::inputs![input])?;
        let (_, slice) = outputs[0].try_extract_tensor::<f32>()?;
        Ok(crate::embeddings::l2_normalize(slice.to_vec()))
    }
}

/// Resolve the active Layer 1 cutout embedder for the current hardware tier and optional ONNX model.
pub fn resolve_cutout_embedder(
    tier: HardwareTier,
    onnx_cfg: Option<&OnnxModelConfig>,
) -> (Box<dyn CutoutEmbedder>, EmbedderSelection) {
    let onnx_compiled = cfg!(feature = "onnx");
    let tier_allows_onnx = tier.allows_local_onnx();

    if !tier_allows_onnx {
        return (
            Box::new(MorphologyEmbedder),
            EmbedderSelection {
                active_backend: "morphology_cas_gini_v1".into(),
                onnx_compiled,
                tier_allows_onnx,
                note: format!(
                    "APEX_TIER={} disables local ONNX models; using pure-Rust 16-D CAS/Gini/M20 morphology embedder.",
                    tier.as_str()
                ),
            },
        );
    }

    #[cfg(feature = "onnx")]
    if let Some(cfg) = onnx_cfg {
        if cfg.model_path.exists() {
            match OnnxCutoutEmbedder::load(cfg.clone()) {
                Ok(embedder) => {
                    let note = format!(
                        "Loaded local ONNX cutout encoder '{}' from {} on tier={}.",
                        cfg.name,
                        cfg.model_path.display(),
                        tier.as_str()
                    );
                    let active_backend = cfg.name.clone();
                    return (
                        Box::new(embedder),
                        EmbedderSelection {
                            active_backend,
                            onnx_compiled: true,
                            tier_allows_onnx: true,
                            note,
                        },
                    );
                }
                Err(e) => {
                    return (
                        Box::new(MorphologyEmbedder),
                        EmbedderSelection {
                            active_backend: "morphology_cas_gini_v1".into(),
                            onnx_compiled: true,
                            tier_allows_onnx: true,
                            note: format!(
                                "Failed loading ONNX model {}: {e}; fell back to pure-Rust morphology embedder.",
                                cfg.model_path.display()
                            ),
                        },
                    );
                }
            }
        }
    }

    let note = if !onnx_compiled {
        "Built without `--features onnx`; using pure-Rust 16-D CAS/Gini/M20 morphology embedder."
            .to_string()
    } else if let Some(cfg) = onnx_cfg {
        format!(
            "ONNX feature enabled, but no weights found at {}; using pure-Rust morphology embedder until weights are placed in models/.",
            cfg.model_path.display()
        )
    } else {
        "No ONNX model path configured; using pure-Rust 16-D CAS/Gini/M20 morphology embedder."
            .to_string()
    };

    (
        Box::new(MorphologyEmbedder),
        EmbedderSelection {
            active_backend: "morphology_cas_gini_v1".into(),
            onnx_compiled,
            tier_allows_onnx,
            note,
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preprocess_nchw_and_tier_gating_work() {
        let img = Image2D::new(8, 8, (0..64).map(|i| i as f64).collect()).unwrap();
        let nchw = preprocess_image_nchw(&img, 16, 3);
        assert_eq!(nchw.len(), 3 * 16 * 16);
        assert!(nchw
            .iter()
            .all(|v| v.is_finite() && (0.0..=1.0).contains(v)));

        let (_emb, sel) = resolve_cutout_embedder(HardwareTier::Nano, None);
        assert!(!sel.tier_allows_onnx);
        assert_eq!(sel.active_backend, "morphology_cas_gini_v1");
    }
}
