//! Pure-Rust statistical & Haar-wavelet Layer 1 anomaly scorers.

use astro_core::{AnomalyScore, Image2D, TimeSeriesSignal};
use serde::{Deserialize, Serialize};

use crate::policy::TriagePolicy;

/// Detected single-transit dip candidate in a 1D light curve (e.g. TESS).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SingleTransitDip {
    pub start_time: f64,
    pub end_time: f64,
    pub duration_days: f64,
    pub depth_fraction: f64,
    pub peak_sigma: f64,
    pub num_points: usize,
}

/// Token-budgeted summary returned by Layer 1 time-series triage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeSeriesTriageResult {
    pub n_points: usize,
    pub baseline_median: f64,
    pub robust_sigma: f64,
    pub min_value: f64,
    pub max_value: f64,
    pub haar_detail_energy_ratio: f64,
    pub single_transit_dips: Vec<SingleTransitDip>,
    pub score: AnomalyScore,
    pub passes_threshold: bool,
}

/// Token-budgeted summary returned by Layer 1 cutout difference triage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutoutTriageResult {
    pub width: usize,
    pub height: usize,
    pub diff_median: f64,
    pub diff_sigma: f64,
    pub peak_x: usize,
    pub peak_y: usize,
    pub peak_value: f64,
    pub peak_snr: f64,
    pub sharpness_ratio: f64,
    pub likely_cosmic_ray: bool,
    pub score: AnomalyScore,
    pub passes_threshold: bool,
}

/// Score a 1D time-series signal for single-transit dips and Haar-wavelet transients.
pub fn score_timeseries<S: TimeSeriesSignal>(
    signal: &S,
    policy: &TriagePolicy,
) -> TimeSeriesTriageResult {
    let n = signal.len();
    let ts = signal.timestamps();
    let vals = signal.values();

    let mut clean: Vec<(f64, f64)> = (0..n)
        .filter_map(|i| {
            let t = ts[i];
            let v = vals[i];
            if t.is_finite() && v.is_finite() {
                Some((t, v))
            } else {
                None
            }
        })
        .collect();
    clean.sort_by(|a, b| a.0.total_cmp(&b.0));

    if clean.is_empty() {
        return TimeSeriesTriageResult {
            n_points: 0,
            baseline_median: 0.0,
            robust_sigma: 0.0,
            min_value: 0.0,
            max_value: 0.0,
            haar_detail_energy_ratio: 0.0,
            single_transit_dips: Vec::new(),
            score: AnomalyScore {
                surprise: 0.0,
                snr: 0.0,
                detector: policy.name.clone(),
                flags: vec!["empty_signal".to_string()],
            },
            passes_threshold: false,
        };
    }

    let sorted_v: Vec<f64> = {
        let mut v: Vec<f64> = clean.iter().map(|(_, y)| *y).collect();
        v.sort_by(|a, b| a.total_cmp(b));
        v
    };
    let median = percentile_sorted(&sorted_v, 50.0);
    let mut devs: Vec<f64> = sorted_v.iter().map(|v| (v - median).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let mad_sigma = (percentile_sorted(&devs, 50.0) * 1.4826).max(1e-12);

    // Detect contiguous negative dips exceeding `min_transit_dip_sigma`
    let mut dips = Vec::new();
    let mut run_start: Option<usize> = None;
    for i in 0..=clean.len() {
        let in_dip = if i < clean.len() {
            (median - clean[i].1) / mad_sigma >= policy.min_transit_dip_sigma
        } else {
            false
        };
        match (run_start, in_dip) {
            (None, true) => run_start = Some(i),
            (Some(start), false) => {
                let len = i - start;
                if len >= policy.min_transit_points {
                    let t0 = clean[start].0;
                    let t1 = clean[i - 1].0;
                    let min_in = clean[start..i]
                        .iter()
                        .map(|(_, y)| *y)
                        .fold(f64::INFINITY, f64::min);
                    let peak_sigma = (median - min_in) / mad_sigma;
                    let depth = if median.abs() > 1e-12 {
                        (median - min_in) / median.abs()
                    } else {
                        median - min_in
                    };
                    dips.push(SingleTransitDip {
                        start_time: round4(t0),
                        end_time: round4(t1),
                        duration_days: round4((t1 - t0).max(0.0)),
                        depth_fraction: round6(depth),
                        peak_sigma: round2(peak_sigma),
                        num_points: len,
                    });
                }
                run_start = None;
            }
            _ => {}
        }
    }

    // 1-level Haar wavelet detail energy ratio (measures high-frequency transient activity)
    let mut detail_energy = 0.0;
    let mut approx_energy = 0.0;
    for pair in clean.chunks_exact(2) {
        let a = pair[0].1 - median;
        let b = pair[1].1 - median;
        let d = (a - b) * std::f64::consts::FRAC_1_SQRT_2;
        let s = (a + b) * std::f64::consts::FRAC_1_SQRT_2;
        detail_energy += d * d;
        approx_energy += s * s;
    }
    let total_energy = detail_energy + approx_energy;
    let haar_ratio = if total_energy > 1e-18 {
        detail_energy / total_energy
    } else {
        0.0
    };

    let peak_dip_sigma = dips.iter().map(|d| d.peak_sigma).fold(0.0_f64, f64::max);
    let max_abs_z = clean
        .iter()
        .map(|(_, y)| (y - median).abs() / mad_sigma)
        .fold(0.0_f64, f64::max);

    let effective_snr = peak_dip_sigma.max(max_abs_z * 0.5);
    let surprise = if !dips.is_empty() {
        (0.55 + 0.45 * ((peak_dip_sigma - policy.min_transit_dip_sigma) / 10.0).tanh())
            .clamp(0.0, 1.0)
    } else {
        (0.45 * (max_abs_z / 12.0).tanh()).clamp(0.0, 0.5)
    };

    let mut flags = Vec::new();
    if !dips.is_empty() {
        flags.push(format!("single_transit_dips:{}", dips.len()));
    }
    if haar_ratio > 0.65 {
        flags.push("high_frequency_jitter".to_string());
    }

    let passes_threshold = surprise >= policy.min_surprise_emit;
    TimeSeriesTriageResult {
        n_points: clean.len(),
        baseline_median: round6(median),
        robust_sigma: round6(mad_sigma),
        min_value: round6(sorted_v[0]),
        max_value: round6(*sorted_v.last().unwrap_or(&0.0)),
        haar_detail_energy_ratio: round4(haar_ratio),
        single_transit_dips: dips,
        score: AnomalyScore {
            surprise: round4(surprise),
            snr: round2(effective_snr),
            detector: policy.name.clone(),
            flags,
        },
        passes_threshold,
    }
}

/// Score a `(science, reference)` cutout pair for residual transients while rejecting
/// ultra-sharp single-pixel cosmic-ray spikes.
pub fn score_cutout_pair(
    science: &Image2D,
    reference: &Image2D,
    policy: &TriagePolicy,
) -> anyhow::Result<CutoutTriageResult> {
    let diff = science.difference(reference)?;
    score_difference_cutout(&diff, policy, None)
}

/// Score a pre-subtracted / PSF-matched difference cutout (such as Fink/ZTF's upstream
/// `Difference` stamp) while rejecting ultra-sharp single-pixel cosmic-ray spikes.
///
/// Background `median` and robust `MAD sigma` are always estimated across the **entire**
/// cutout so noise statistics stay unbiased. When `center_roi_radius` is `Some(r)`, peak
/// detection is restricted to `[cx - r ..= cx + r, cy - r ..= cy + r]` around the stamp
/// center (falling back to the full stamp if the ROI has no valid finite pixels) so bright
/// off-center field-star subtraction residuals cannot hijack a centered transient.
pub fn score_difference_cutout(
    diff: &Image2D,
    policy: &TriagePolicy,
    center_roi_radius: Option<usize>,
) -> anyhow::Result<CutoutTriageResult> {
    let vals = diff.finite_valid_values();
    anyhow::ensure!(
        !vals.is_empty(),
        "difference cutout has no valid finite pixels"
    );

    let mut sorted = vals.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = percentile_sorted(&sorted, 50.0);
    let mut devs: Vec<f64> = sorted.iter().map(|v| (v - median).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let sigma = (percentile_sorted(&devs, 50.0) * 1.4826).max(1e-9);

    let cx = diff.width / 2;
    let cy = diff.height / 2;

    let mut full_peak_x = 0usize;
    let mut full_peak_y = 0usize;
    let mut full_peak_val = 0.0_f64;
    let mut full_peak_abs = -1.0_f64;

    let mut roi_peak_x = 0usize;
    let mut roi_peak_y = 0usize;
    let mut roi_peak_val = 0.0_f64;
    let mut roi_peak_abs = -1.0_f64;

    for y in 0..diff.height {
        for x in 0..diff.width {
            let idx = y * diff.width + x;
            let ok = diff.mask.as_ref().map(|m| m[idx]).unwrap_or(true);
            let v = diff.pixels[idx];
            if !ok || !v.is_finite() {
                continue;
            }
            let dev = (v - median).abs();
            if dev > full_peak_abs {
                full_peak_abs = dev;
                full_peak_val = v;
                full_peak_x = x;
                full_peak_y = y;
            }
            if let Some(r) = center_roi_radius {
                if x.abs_diff(cx) <= r && y.abs_diff(cy) <= r && dev > roi_peak_abs {
                    roi_peak_abs = dev;
                    roi_peak_val = v;
                    roi_peak_x = x;
                    roi_peak_y = y;
                }
            }
        }
    }

    let (peak_x, peak_y, peak_val, peak_abs, off_center_suppressed) =
        if center_roi_radius.is_some() && roi_peak_abs >= 0.0 {
            let suppressed = full_peak_abs > roi_peak_abs * 1.05
                && (full_peak_x != roi_peak_x || full_peak_y != roi_peak_y);
            (
                roi_peak_x,
                roi_peak_y,
                roi_peak_val,
                roi_peak_abs,
                suppressed,
            )
        } else {
            (
                full_peak_x,
                full_peak_y,
                full_peak_val,
                full_peak_abs,
                false,
            )
        };

    let peak_snr = peak_abs / sigma;

    // Cosmic-ray sharpness heuristic: compare peak excess to mean of its 4-connected neighbors.
    // A real optical PSF spans multiple pixels (ratio ~1.5–4), whereas a single-pixel cosmic ray
    // has almost zero flux in neighbors (ratio >> 8).
    let mut neighbor_sum = 0.0;
    let mut neighbor_count = 0usize;
    for (dx, dy) in [(-1isize, 0), (1, 0), (0, -1), (0, 1)] {
        let nx = peak_x as isize + dx;
        let ny = peak_y as isize + dy;
        if nx >= 0 && ny >= 0 && (nx as usize) < diff.width && (ny as usize) < diff.height {
            if let Some(nv) = diff.get(nx as usize, ny as usize) {
                if nv.is_finite() {
                    neighbor_sum += (nv - median).abs();
                    neighbor_count += 1;
                }
            }
        }
    }
    let neighbor_mean = if neighbor_count > 0 {
        (neighbor_sum / neighbor_count as f64).max(sigma * 0.25)
    } else {
        sigma
    };
    let sharpness_ratio = peak_abs / neighbor_mean;
    let likely_cosmic_ray = sharpness_ratio > policy.max_cosmic_ray_sharpness;

    let mut flags = Vec::new();
    if peak_snr >= policy.min_cutout_snr {
        flags.push("high_residual_snr".to_string());
    }
    if likely_cosmic_ray {
        flags.push("likely_cosmic_ray_spike".to_string());
    } else {
        flags.push("psf_consistent_profile".to_string());
    }
    if center_roi_radius.is_some() {
        flags.push("center_roi_triage".to_string());
    }
    if off_center_suppressed {
        flags.push("off_center_residual_suppressed".to_string());
    }

    let raw_surprise = ((peak_snr - policy.min_cutout_snr + 2.0) / 12.0)
        .tanh()
        .max(0.0);
    let surprise = if likely_cosmic_ray {
        (raw_surprise * 0.25).clamp(0.0, 0.35)
    } else {
        raw_surprise.clamp(0.0, 1.0)
    };
    let passes_threshold = !likely_cosmic_ray
        && peak_snr >= policy.min_cutout_snr
        && surprise >= policy.min_surprise_emit;

    Ok(CutoutTriageResult {
        width: diff.width,
        height: diff.height,
        diff_median: round6(median),
        diff_sigma: round6(sigma),
        peak_x,
        peak_y,
        peak_value: round4(peak_val),
        peak_snr: round2(peak_snr),
        sharpness_ratio: round2(sharpness_ratio),
        likely_cosmic_ray,
        score: AnomalyScore {
            surprise: round4(surprise),
            snr: round2(peak_snr),
            detector: policy.name.clone(),
            flags,
        },
        passes_threshold,
    })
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
fn round6(v: f64) -> f64 {
    (v * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;
    use astro_core::TimeSeries;

    #[test]
    fn detects_single_transit_dip_in_synthetic_tess_curve() {
        let mut ts = Vec::new();
        let mut vals = Vec::new();
        for i in 0..200 {
            let t = 2000.0 + i as f64 * 0.02; // ~30-min cadence
                                              // Small deterministic ripple + a 6-cadence 1.5% transit dip at i=100..106
            let noise = ((i as f64 * 1.7).sin()) * 0.0008;
            let dip = if (100..106).contains(&i) { -0.015 } else { 0.0 };
            ts.push(t);
            vals.push(1.0 + noise + dip);
        }
        let lc = TimeSeries::new(ts, vals).unwrap();
        let res = score_timeseries(&lc, &TriagePolicy::default());
        assert_eq!(res.single_transit_dips.len(), 1);
        assert_eq!(res.single_transit_dips[0].num_points, 6);
        assert!(res.passes_threshold);
        assert!(res.score.surprise > 0.7);
    }

    #[test]
    fn separates_psf_transient_from_cosmic_ray_spike() {
        let sz = 25usize;
        let base: Vec<f64> = (0..(sz * sz))
            .map(|i| 100.0 + ((i as f64 * 1.3).sin()) * 2.0)
            .collect();
        let reference = Image2D::new(sz, sz, base.clone()).unwrap();

        // Real PSF transient (Gaussian sigma ~1.5 px)
        let mut psf_px = base.clone();
        for y in 0..sz {
            for x in 0..sz {
                let r2 = (x as f64 - 12.0).powi(2) + (y as f64 - 12.0).powi(2);
                psf_px[y * sz + x] += 120.0 * (-r2 / 4.5).exp();
            }
        }
        let sci_psf = Image2D::new(sz, sz, psf_px).unwrap();
        let psf_res = score_cutout_pair(&sci_psf, &reference, &TriagePolicy::default()).unwrap();
        assert!(!psf_res.likely_cosmic_ray);
        assert!(psf_res.passes_threshold);

        // Single-pixel cosmic ray spike
        let mut cr_px = base;
        cr_px[12 * sz + 12] += 300.0;
        let sci_cr = Image2D::new(sz, sz, cr_px).unwrap();
        let cr_res = score_cutout_pair(&sci_cr, &reference, &TriagePolicy::default()).unwrap();
        assert!(cr_res.likely_cosmic_ray);
        assert!(!cr_res.passes_threshold);
    }

    #[test]
    fn center_roi_prevents_off_center_edge_residual_from_hijacking_transient() {
        let sz = 63usize;
        let mut diff_px: Vec<f64> = (0..(sz * sz))
            .map(|i| ((i as f64 * 1.9).sin()) * 3.0)
            .collect();

        // Centered real positive PSF transient at (31, 31)
        for y in 0..sz {
            for x in 0..sz {
                let r2 = (x as f64 - 31.0).powi(2) + (y as f64 - 31.0).powi(2);
                diff_px[y * sz + x] += 60.0 * (-r2 / 4.5).exp();
            }
        }
        // Brighter negative subtraction residual near edge (25, 8) — mirrors ZTF26acmhzqn field truth
        for y in 0..sz {
            for x in 0..sz {
                let r2 = (x as f64 - 25.0).powi(2) + (y as f64 - 8.0).powi(2);
                diff_px[y * sz + x] -= 150.0 * (-r2 / 3.0).exp();
            }
        }

        let diff = Image2D::new(sz, sz, diff_px).unwrap();
        let full = score_difference_cutout(&diff, &TriagePolicy::default(), None).unwrap();
        assert_eq!((full.peak_x, full.peak_y), (25, 8));
        assert!(full.peak_value < 0.0);

        let roi = score_difference_cutout(&diff, &TriagePolicy::default(), Some(8)).unwrap();
        assert_eq!((roi.peak_x, roi.peak_y), (31, 31));
        assert!(roi.peak_value > 50.0);
        assert!(!roi.likely_cosmic_ray);
        assert!(roi
            .score
            .flags
            .contains(&"off_center_residual_suppressed".to_string()));
    }
}
