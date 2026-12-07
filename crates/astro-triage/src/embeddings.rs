//! Pure-Rust Astronomical Morphology Embedder (CAS + Gini + M20 + Azimuthal Fourier Modes)
//! & Unsupervised Cutout Anomaly Miner.
//!
//! Works across all hardware tiers (`nano` through `titan`) with zero external model
//! weights, and shares the `CutoutEmbedder` trait with `OnnxCutoutEmbedder` so CLIP,
//! DINOv2, or custom autoencoders plug into the exact same unsupervised mining loop.

use anyhow::Result;
use astro_core::{AnomalyScore, Image2D, SkyCoord};
use serde::{Deserialize, Serialize};

/// Generic trait for embedding any 2D observation cutout into an L2-normalized latent vector.
pub trait CutoutEmbedder: Send + Sync {
    fn name(&self) -> &str;
    fn dim(&self) -> usize;
    fn embed(&self, image: &Image2D) -> Result<Vec<f32>>;
}

/// Interpretable astronomical morphology features extracted from a 2D cutout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MorphologyMetrics {
    /// Flux concentration ratio proxy (`inner_flux / total_flux`).
    pub concentration: f64,
    /// 180-degree rotational asymmetry `A` (elevated for galaxy mergers, tidal tails, lenses).
    pub asymmetry: f64,
    /// High-frequency smoothness / clumpiness `S` (elevated for star-forming knots & artifacts).
    pub clumpiness: f64,
    /// Lotz+2004 Gini coefficient `G ∈ [0, 1]` (flux inequality across pixels).
    pub gini: f64,
    /// Normalized second-order moment `M20` of brightest 20% pixels (merger / multiple-core proxy).
    pub m20_proxy: f64,
    /// Second-moment ellipticity `1 - b/a ∈ [0, 1]` (high for edge-on disks, arcs, streaks).
    pub ellipticity: f64,
    /// Azimuthal `m=1` lopsidedness mode strength.
    pub fourier_m1: f64,
    /// Azimuthal `m=2` bar / ring / lens-arc quadrupole strength.
    pub fourier_m2: f64,
    /// Background-subtracted peak SNR.
    pub peak_snr: f64,
}

/// Pure-Rust 16-dimensional astronomical morphology embedder (zero external dependencies).
#[derive(Debug, Default, Clone)]
pub struct MorphologyEmbedder;

impl MorphologyEmbedder {
    /// Extract interpretable CAS + Gini + M20 + ellipticity + Fourier morphology metrics.
    pub fn extract_metrics(image: &Image2D) -> Result<MorphologyMetrics> {
        let valid = image.finite_valid_values();
        anyhow::ensure!(!valid.is_empty(), "cutout contains no finite valid pixels");

        let mut sorted = valid.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let bg = percentile_sorted(&sorted, 50.0);
        let mut devs: Vec<f64> = sorted.iter().map(|v| (v - bg).abs()).collect();
        devs.sort_by(|a, b| a.total_cmp(b));
        let sigma = (percentile_sorted(&devs, 50.0) * 1.4826).max(1e-9);

        let w = image.width;
        let h = image.height;
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;
        let max_r = (cx.min(cy)).max(1.0);

        let mut pos_flux = vec![0.0_f64; w * h];
        let mut total_flux = 0.0_f64;
        let mut inner_flux = 0.0_f64;
        let mut peak_excess = 0.0_f64;

        // Second central moments + Fourier modes
        let mut mxx = 0.0_f64;
        let mut myy = 0.0_f64;
        let mut mxy = 0.0_f64;
        let mut f1_cos = 0.0_f64;
        let mut f1_sin = 0.0_f64;
        let mut f2_cos = 0.0_f64;
        let mut f2_sin = 0.0_f64;
        let mut radial_ring_flux = 0.0_f64;

        for y in 0..h {
            for x in 0..w {
                let idx = y * w + x;
                let ok = image.mask.as_ref().map(|m| m[idx]).unwrap_or(true);
                let raw = image.pixels[idx];
                if !ok || !raw.is_finite() {
                    continue;
                }
                let excess = (raw - bg).max(0.0);
                pos_flux[idx] = excess;
                if excess > peak_excess {
                    peak_excess = excess;
                }
                total_flux += excess;

                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let r = (dx * dx + dy * dy).sqrt();
                if r <= max_r * 0.3 {
                    inner_flux += excess;
                }
                mxx += excess * dx * dx;
                myy += excess * dy * dy;
                mxy += excess * dx * dy;

                if r >= max_r * 0.15 && r <= max_r * 0.85 {
                    let theta = dy.atan2(dx);
                    radial_ring_flux += excess;
                    f1_cos += excess * theta.cos();
                    f1_sin += excess * theta.sin();
                    f2_cos += excess * (2.0 * theta).cos();
                    f2_sin += excess * (2.0 * theta).sin();
                }
            }
        }

        let norm_flux = total_flux.max(1e-9);
        let concentration = (inner_flux / norm_flux).clamp(0.0, 1.0);

        // 180-degree rotational asymmetry A
        let mut asym_num = 0.0_f64;
        for y in 0..h {
            let ry = h - 1 - y;
            for x in 0..w {
                let rx = w - 1 - x;
                asym_num += (pos_flux[y * w + x] - pos_flux[ry * w + rx]).abs();
            }
        }
        let asymmetry = (asym_num / (2.0 * norm_flux)).clamp(0.0, 1.5);

        // Smoothness / clumpiness S via 3x3 box-smoothed residual
        let mut clump_num = 0.0_f64;
        for y in 1..h.saturating_sub(1) {
            for x in 1..w.saturating_sub(1) {
                let mut sum = 0.0;
                for dy in -1isize..=1 {
                    for dx in -1isize..=1 {
                        let nx = (x as isize + dx) as usize;
                        let ny = (y as isize + dy) as usize;
                        sum += pos_flux[ny * w + nx];
                    }
                }
                let smooth = sum / 9.0;
                clump_num += (pos_flux[y * w + x] - smooth).max(0.0);
            }
        }
        let clumpiness = (clump_num / norm_flux).clamp(0.0, 1.5);

        // Gini coefficient on positive flux pixels
        let mut sorted_pos = pos_flux.clone();
        sorted_pos.sort_by(|a, b| a.total_cmp(b));
        let n_px = sorted_pos.len() as f64;
        let mean_pos = (total_flux / n_px.max(1.0)).max(1e-12);
        let mut gini_sum = 0.0_f64;
        for (i, &val) in sorted_pos.iter().enumerate() {
            let rank = 2.0 * (i as f64 + 1.0) - n_px - 1.0;
            gini_sum += rank * val;
        }
        let gini = (gini_sum / (mean_pos * n_px * (n_px - 1.0).max(1.0))).clamp(0.0, 1.0);

        // M20 proxy: fraction of total second-order moment carried by brightest 20% of flux
        let mut flux_r2: Vec<(f64, f64)> = Vec::with_capacity(w * h);
        let mut m_tot = 0.0_f64;
        for y in 0..h {
            for x in 0..w {
                let f = pos_flux[y * w + x];
                if f > 0.0 {
                    let r2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
                    m_tot += f * r2;
                    flux_r2.push((f, r2));
                }
            }
        }
        flux_r2.sort_by(|a, b| b.0.total_cmp(&a.0));
        let mut acc_f = 0.0_f64;
        let mut m_20 = 0.0_f64;
        let cutoff = 0.2 * total_flux;
        for (f, r2) in flux_r2 {
            acc_f += f;
            m_20 += f * r2;
            if acc_f >= cutoff {
                break;
            }
        }
        let m20_proxy = if m_tot > 1e-9 {
            (m_20 / m_tot).clamp(0.0, 1.0)
        } else {
            0.0
        };

        // Ellipticity from 2x2 second-moment covariance eigenvalues
        let cxx = mxx / norm_flux;
        let cyy = myy / norm_flux;
        let cxy = mxy / norm_flux;
        let trace = cxx + cyy;
        let disc = ((cxx - cyy).powi(2) + 4.0 * cxy * cxy).sqrt();
        let lam1 = (0.5 * (trace + disc)).max(1e-9);
        let lam2 = (0.5 * (trace - disc)).max(0.0);
        let ellipticity = (1.0 - (lam2 / lam1).sqrt()).clamp(0.0, 1.0);

        let ring_norm = radial_ring_flux.max(1e-9);
        let fourier_m1 = ((f1_cos * f1_cos + f1_sin * f1_sin).sqrt() / ring_norm).clamp(0.0, 1.0);
        let fourier_m2 = ((f2_cos * f2_cos + f2_sin * f2_sin).sqrt() / ring_norm).clamp(0.0, 1.0);

        Ok(MorphologyMetrics {
            concentration: round4(concentration),
            asymmetry: round4(asymmetry),
            clumpiness: round4(clumpiness),
            gini: round4(gini),
            m20_proxy: round4(m20_proxy),
            ellipticity: round4(ellipticity),
            fourier_m1: round4(fourier_m1),
            fourier_m2: round4(fourier_m2),
            peak_snr: round2(peak_excess / sigma),
        })
    }
}

impl CutoutEmbedder for MorphologyEmbedder {
    fn name(&self) -> &str {
        "morphology_cas_gini_v1"
    }

    fn dim(&self) -> usize {
        16
    }

    fn embed(&self, image: &Image2D) -> Result<Vec<f32>> {
        let m = Self::extract_metrics(image)?;
        // 4 concentric radial profile bins + 4 quadrant flux ratios + 8 CAS/Gini/M20/Fourier features
        let w = image.width;
        let h = image.height;
        let cx = (w as f64 - 1.0) * 0.5;
        let cy = (h as f64 - 1.0) * 0.5;
        let max_r = cx.min(cy).max(1.0);

        let valid = image.finite_valid_values();
        let mut sorted = valid.clone();
        sorted.sort_by(|a, b| a.total_cmp(b));
        let bg = percentile_sorted(&sorted, 50.0);

        let mut radial_bins = [0.0_f64; 4];
        let mut quad_bins = [0.0_f64; 4];
        let mut total = 0.0_f64;
        for y in 0..h {
            for x in 0..w {
                let raw = image.pixels[y * w + x];
                if !raw.is_finite() {
                    continue;
                }
                let f = (raw - bg).max(0.0);
                total += f;
                let dx = x as f64 - cx;
                let dy = y as f64 - cy;
                let r_norm = ((dx * dx + dy * dy).sqrt() / max_r).clamp(0.0, 0.999);
                radial_bins[(r_norm * 4.0) as usize] += f;
                let q = (if dx >= 0.0 { 1 } else { 0 }) + (if dy >= 0.0 { 2 } else { 0 });
                quad_bins[q] += f;
            }
        }
        let t = total.max(1e-9);
        let raw_vec = vec![
            m.concentration as f32,
            m.asymmetry as f32,
            m.clumpiness as f32,
            m.gini as f32,
            m.m20_proxy as f32,
            m.ellipticity as f32,
            m.fourier_m1 as f32,
            m.fourier_m2 as f32,
            (radial_bins[0] / t) as f32,
            (radial_bins[1] / t) as f32,
            (radial_bins[2] / t) as f32,
            (radial_bins[3] / t) as f32,
            (quad_bins[0] / t) as f32,
            (quad_bins[1] / t) as f32,
            (quad_bins[2] / t) as f32,
            (quad_bins[3] / t) as f32,
        ];
        Ok(l2_normalize(raw_vec))
    }
}

/// Input cutout item submitted to `CutoutAnomalyMiner`.
#[derive(Debug, Clone)]
pub struct CutoutSample {
    pub id: String,
    pub coord: Option<SkyCoord>,
    pub image: Image2D,
}

/// Ranked archival cutout anomaly output from unsupervised embedding distance scoring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinedCutout {
    pub id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coord: Option<SkyCoord>,
    pub cosine_distance_to_centroid: f64,
    pub knn_mean_distance: f64,
    pub morphology: MorphologyMetrics,
    pub score: AnomalyScore,
}

/// Unsupervised batch cutout anomaly miner using cosine distance in embedding space
/// combined with interpretable astronomical morphology flags.
pub struct CutoutAnomalyMiner<'a> {
    embedder: &'a dyn CutoutEmbedder,
}

impl<'a> CutoutAnomalyMiner<'a> {
    pub fn new(embedder: &'a dyn CutoutEmbedder) -> Self {
        Self { embedder }
    }

    /// Embed all samples, compute centroid + k-NN cosine outlier scores, and return
    /// samples ranked from highest anomaly surprise to lowest.
    pub fn mine_batch(&self, samples: &[CutoutSample]) -> Result<Vec<MinedCutout>> {
        if samples.is_empty() {
            return Ok(Vec::new());
        }

        let mut embeddings: Vec<Vec<f32>> = Vec::with_capacity(samples.len());
        let mut morphs: Vec<MorphologyMetrics> = Vec::with_capacity(samples.len());
        for s in samples {
            embeddings.push(self.embedder.embed(&s.image)?);
            morphs.push(MorphologyEmbedder::extract_metrics(&s.image)?);
        }

        let dim = embeddings[0].len();
        let mut centroid = vec![0.0_f32; dim];
        for emb in &embeddings {
            for (c, &v) in centroid.iter_mut().zip(emb.iter()) {
                *c += v;
            }
        }
        let centroid = l2_normalize(centroid);

        let centroid_dists: Vec<f64> = embeddings
            .iter()
            .map(|e| cosine_distance(e, &centroid))
            .collect();

        let k = 5usize.min(samples.len().saturating_sub(1));
        let mut knn_dists = Vec::with_capacity(samples.len());
        for (i, ei) in embeddings.iter().enumerate() {
            if k == 0 {
                knn_dists.push(0.0);
                continue;
            }
            let mut ds: Vec<f64> = embeddings
                .iter()
                .enumerate()
                .filter_map(|(j, ej)| {
                    if i != j {
                        Some(cosine_distance(ei, ej))
                    } else {
                        None
                    }
                })
                .collect();
            ds.sort_by(|a, b| a.total_cmp(b));
            let mean_k = ds.iter().take(k).sum::<f64>() / k as f64;
            knn_dists.push(mean_k);
        }

        // Robust median/MAD normalization of combined distance across the batch
        let combined: Vec<f64> = centroid_dists
            .iter()
            .zip(knn_dists.iter())
            .map(|(c, kn)| 0.5 * c + 0.5 * kn)
            .collect();
        let mut sorted_d = combined.clone();
        sorted_d.sort_by(|a, b| a.total_cmp(b));
        let med_d = percentile_sorted(&sorted_d, 50.0);
        let mut devs: Vec<f64> = sorted_d.iter().map(|d| (d - med_d).abs()).collect();
        devs.sort_by(|a, b| a.total_cmp(b));
        let mad_d = (percentile_sorted(&devs, 50.0) * 1.4826).max(1e-4);

        let mut results = Vec::with_capacity(samples.len());
        for i in 0..samples.len() {
            let m = &morphs[i];
            let z = ((combined[i] - med_d) / mad_d).max(0.0);

            // Intrinsic morphological anomaly prior so small targeted batches (N < 10)
            // do not compress obvious mergers/arcs below the digest cutoff.
            let morph_prior = (0.45 * m.asymmetry.min(1.0)
                + 0.25 * m.fourier_m1
                + 0.20 * m.ellipticity
                + 0.10 * m.m20_proxy)
                .clamp(0.0, 1.0);
            let dist_score = (z / 3.5).tanh();
            let batch_weight = if samples.len() < 3 {
                0.0
            } else if samples.len() < 10 {
                // Smoothly ramp batch distance weight from 0.25 (N=3) to 0.65 (N=10).
                0.25 + 0.40 * ((samples.len() - 3) as f64 / 7.0)
            } else {
                0.65
            };
            let blended = batch_weight * dist_score + (1.0 - batch_weight) * morph_prior;
            // Ensure an unmistakable intrinsic merger/lopsided morphology isn't
            // dragged down by small-N centroid collapse.
            let surprise = blended.max(0.90 * morph_prior).clamp(0.0, 1.0);

            let mut flags = Vec::new();
            if z >= 2.0 {
                flags.push("embedding_outlier".to_string());
            }
            if m.asymmetry >= 0.30 {
                flags.push("high_asymmetry_merger".to_string());
            }
            if m.fourier_m1 >= 0.25 || m.fourier_m2 >= 0.30 {
                flags.push("lopsided_or_arc_structure".to_string());
            }
            if m.ellipticity >= 0.50 {
                flags.push("elongated_or_streak".to_string());
            }
            if m.gini >= 0.65 {
                flags.push("high_gini_compact".to_string());
            }

            results.push(MinedCutout {
                id: samples[i].id.clone(),
                coord: samples[i].coord,
                cosine_distance_to_centroid: round4(centroid_dists[i]),
                knn_mean_distance: round4(knn_dists[i]),
                morphology: m.clone(),
                score: AnomalyScore {
                    surprise: round4(surprise),
                    snr: m.peak_snr,
                    detector: format!("cutout_miner:{}", self.embedder.name()),
                    flags,
                },
            });
        }

        results.sort_by(|a, b| b.score.surprise.total_cmp(&a.score.surprise));
        Ok(results)
    }
}

/// L2-normalize an embedding vector into unit sphere coordinates.
pub fn l2_normalize(mut v: Vec<f32>) -> Vec<f32> {
    let norm = v
        .iter()
        .map(|x| (*x as f64) * (*x as f64))
        .sum::<f64>()
        .sqrt();
    if norm > 1e-12 {
        for x in &mut v {
            *x = (*x as f64 / norm) as f32;
        }
    }
    v
}

/// Cosine distance `1.0 - cos(a, b)` in `[0.0, 2.0]`.
pub fn cosine_distance(a: &[f32], b: &[f32]) -> f64 {
    let dot: f64 = a
        .iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x as f64) * (y as f64))
        .sum();
    (1.0 - dot.clamp(-1.0, 1.0)).max(0.0)
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    let frac = (p / 100.0).clamp(0.0, 1.0);
    let idx = (frac * (sorted.len().saturating_sub(1)) as f64).round() as usize;
    sorted[idx.min(sorted.len().saturating_sub(1))]
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn symmetric_galaxy(sz: usize, sigma: f64) -> Image2D {
        let c = (sz as f64 - 1.0) * 0.5;
        let mut px = Vec::with_capacity(sz * sz);
        for y in 0..sz {
            for x in 0..sz {
                let r2 = (x as f64 - c).powi(2) + (y as f64 - c).powi(2);
                px.push(10.0 + 200.0 * (-r2 / (2.0 * sigma * sigma)).exp());
            }
        }
        Image2D::new(sz, sz, px).unwrap()
    }

    fn asymmetric_merger(sz: usize) -> Image2D {
        let c = (sz as f64 - 1.0) * 0.5;
        let mut px = Vec::with_capacity(sz * sz);
        for y in 0..sz {
            for x in 0..sz {
                let r1 = (x as f64 - (c - 6.0)).powi(2) + (y as f64 - (c - 4.0)).powi(2);
                let r2 = (x as f64 - (c + 7.0)).powi(2) + (y as f64 - (c + 3.0)).powi(2);
                // Bright lopsided tidal arc + companion core
                let tail = ((x as f64 - (c + 9.0)).powi(2) / 30.0
                    + (y as f64 - (c - 7.0)).powi(2) / 3.0)
                    .neg_exp();
                px.push(
                    10.0 + 180.0 * (-r1 / 12.0).exp() + 120.0 * (-r2 / 8.0).exp() + 90.0 * tail,
                );
            }
        }
        Image2D::new(sz, sz, px).unwrap()
    }

    trait NegExp {
        fn neg_exp(self) -> f64;
    }
    impl NegExp for f64 {
        fn neg_exp(self) -> f64 {
            (-self).exp()
        }
    }

    #[test]
    fn miner_ranks_asymmetric_merger_above_symmetric_galaxies() {
        let samples = vec![
            CutoutSample {
                id: "GAL-NORM-1".into(),
                coord: None,
                image: symmetric_galaxy(32, 3.0),
            },
            CutoutSample {
                id: "GAL-NORM-2".into(),
                coord: None,
                image: symmetric_galaxy(32, 3.3),
            },
            CutoutSample {
                id: "GAL-NORM-3".into(),
                coord: None,
                image: symmetric_galaxy(32, 2.8),
            },
            CutoutSample {
                id: "GAL-NORM-4".into(),
                coord: None,
                image: symmetric_galaxy(32, 3.1),
            },
            CutoutSample {
                id: "GAL-MERGER-ANOMALY".into(),
                coord: None,
                image: asymmetric_merger(32),
            },
        ];

        let embedder = MorphologyEmbedder;
        let miner = CutoutAnomalyMiner::new(&embedder);
        let ranked = miner.mine_batch(&samples).unwrap();

        assert_eq!(ranked.len(), 5);
        assert_eq!(ranked[0].id, "GAL-MERGER-ANOMALY");
        assert!(ranked[0].score.surprise > ranked[1].score.surprise);
        assert!(ranked[0]
            .score
            .flags
            .iter()
            .any(|f| f == "high_asymmetry_merger" || f == "embedding_outlier"));
    }
}
