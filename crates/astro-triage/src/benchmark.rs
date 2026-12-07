//! Offline Precision/Recall/F1 Validation Gate for Self-Evolving Detector Policies.
//!
//! Before `astro_register_detector` promotes a newly proposed or evolved `TriagePolicy`
//! into the continuous Layer 1 pipeline, `evaluate_policy` runs it against a deterministic
//! benchmark suite of synthetic optical transients, cosmic-ray traps, TESS single-transit
//! dips, and single-cadence glitch traps — ensuring noisy or over-strict policies are
//! caught before polluting the discovery queue.

use astro_core::{Image2D, TimeSeries};
use serde::{Deserialize, Serialize};

use crate::policy::TriagePolicy;
use crate::scoring::{score_cutout_pair, score_timeseries};

/// Outcome of a single labeled benchmark case.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkCaseOutcome {
    pub case_id: String,
    pub modality: String,
    pub expected_positive: bool,
    pub predicted_positive: bool,
    pub surprise: f64,
    pub snr: f64,
    pub correct: bool,
}

/// Aggregate precision/recall/F1 report for a `TriagePolicy`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolicyBenchmarkReport {
    pub policy_name: String,
    pub total_cases: usize,
    pub true_positives: usize,
    pub false_positives: usize,
    pub true_negatives: usize,
    pub false_negatives: usize,
    pub precision: f64,
    pub recall: f64,
    pub f1_score: f64,
    pub min_precision_gate: f64,
    pub min_recall_gate: f64,
    pub passed_gate: bool,
    pub failed_cases: Vec<BenchmarkCaseOutcome>,
}

/// Run the deterministic 10-case benchmark suite (5 positives, 5 false-positive traps)
/// across both cutout and time-series modalities.
pub fn evaluate_policy(
    policy: &TriagePolicy,
    min_precision_gate: f64,
    min_recall_gate: f64,
) -> PolicyBenchmarkReport {
    let mut outcomes = Vec::with_capacity(10);

    // --- 5 Cutout cases (3 real PSF transients + 2 traps: pure noise & single-pixel cosmic ray) ---
    let base_ref = synthetic_noise_frame(25, 0x1111);
    let base_sci = synthetic_noise_frame(25, 0x2222);

    // Positive 1: Bright PSF transient (SNR ~ 25)
    let psf_bright = add_gaussian_psf(&base_sci, 12.0, 12.0, 80.0, 4.5);
    push_cutout_case(
        &mut outcomes,
        "cutout_pos_bright_psf",
        true,
        &psf_bright,
        &base_ref,
        policy,
    );

    // Positive 2: Moderate off-center PSF transient (SNR ~ 14)
    let psf_mod = add_gaussian_psf(&base_sci, 8.0, 16.0, 45.0, 4.0);
    push_cutout_case(
        &mut outcomes,
        "cutout_pos_moderate_psf",
        true,
        &psf_mod,
        &base_ref,
        policy,
    );

    // Positive 3: Faint but genuine PSF transient (SNR ~ 9)
    let psf_faint = add_gaussian_psf(&base_sci, 16.0, 9.0, 30.0, 4.2);
    push_cutout_case(
        &mut outcomes,
        "cutout_pos_faint_psf",
        true,
        &psf_faint,
        &base_ref,
        policy,
    );

    // Negative 1: Pure uncorrelated sky noise (no transient)
    push_cutout_case(
        &mut outcomes,
        "cutout_neg_pure_sky_noise",
        false,
        &base_sci,
        &base_ref,
        policy,
    );

    // Negative 2: Sharp single-pixel cosmic-ray hit (must be rejected)
    let mut cr = base_sci.clone();
    cr.pixels[12 * cr.width + 12] += 250.0;
    push_cutout_case(
        &mut outcomes,
        "cutout_neg_cosmic_ray_spike",
        false,
        &cr,
        &base_ref,
        policy,
    );

    // --- 5 Light-curve cases (2 real single-transit dips + 3 traps: flat, 1-pt glitch, 2-pt glitch) ---
    // Positive 4: Deep 6-cadence TESS single-transit dip (1.5%)
    let lc_deep = synthetic_lightcurve(200, Some((90..96, -0.015)), 0x3333);
    push_lc_case(
        &mut outcomes,
        "lc_pos_deep_single_transit",
        true,
        &lc_deep,
        policy,
    );

    // Positive 5: Moderate 4-cadence single-transit dip (0.65%)
    let lc_mod = synthetic_lightcurve(200, Some((130..134, -0.0065)), 0x4444);
    push_lc_case(
        &mut outcomes,
        "lc_pos_moderate_single_transit",
        true,
        &lc_mod,
        policy,
    );

    // Negative 3: Quiet noisy stellar baseline (no dip)
    let lc_flat = synthetic_lightcurve(200, None, 0x5555);
    push_lc_case(
        &mut outcomes,
        "lc_neg_quiet_baseline",
        false,
        &lc_flat,
        policy,
    );

    // Negative 4: Single-cadence cosmic-ray / thruster-fire glitch (1 point)
    let lc_glitch1 = synthetic_lightcurve(200, Some((75..76, -0.025)), 0x6666);
    push_lc_case(
        &mut outcomes,
        "lc_neg_single_cadence_glitch",
        false,
        &lc_glitch1,
        policy,
    );

    // Negative 5: Two-cadence instrumental dropout (2 points < default min_transit_points=3)
    let lc_glitch2 = synthetic_lightcurve(200, Some((110..112, -0.018)), 0x7777);
    push_lc_case(
        &mut outcomes,
        "lc_neg_two_cadence_dropout",
        false,
        &lc_glitch2,
        policy,
    );

    let mut tp = 0usize;
    let mut fp = 0usize;
    let mut tn = 0usize;
    let mut fn_ = 0usize;
    let mut failed_cases = Vec::new();

    for o in outcomes {
        match (o.expected_positive, o.predicted_positive) {
            (true, true) => tp += 1,
            (false, true) => fp += 1,
            (false, false) => tn += 1,
            (true, false) => fn_ += 1,
        }
        if !o.correct {
            failed_cases.push(o);
        }
    }

    let precision = if tp + fp > 0 {
        tp as f64 / (tp + fp) as f64
    } else {
        0.0
    };
    let recall = if tp + fn_ > 0 {
        tp as f64 / (tp + fn_) as f64
    } else {
        0.0
    };
    let f1 = if precision + recall > 1e-12 {
        2.0 * precision * recall / (precision + recall)
    } else {
        0.0
    };
    let passed_gate = precision >= min_precision_gate && recall >= min_recall_gate;

    PolicyBenchmarkReport {
        policy_name: policy.name.clone(),
        total_cases: tp + fp + tn + fn_,
        true_positives: tp,
        false_positives: fp,
        true_negatives: tn,
        false_negatives: fn_,
        precision: round4(precision),
        recall: round4(recall),
        f1_score: round4(f1),
        min_precision_gate,
        min_recall_gate,
        passed_gate,
        failed_cases,
    }
}

fn push_cutout_case(
    out: &mut Vec<BenchmarkCaseOutcome>,
    id: &str,
    expected: bool,
    sci: &Image2D,
    reference: &Image2D,
    policy: &TriagePolicy,
) {
    let res = score_cutout_pair(sci, reference, policy).expect("synthetic frames match");
    out.push(BenchmarkCaseOutcome {
        case_id: id.to_string(),
        modality: "image_2d".to_string(),
        expected_positive: expected,
        predicted_positive: res.passes_threshold,
        surprise: res.score.surprise,
        snr: res.peak_snr,
        correct: expected == res.passes_threshold,
    });
}

fn push_lc_case(
    out: &mut Vec<BenchmarkCaseOutcome>,
    id: &str,
    expected: bool,
    lc: &TimeSeries,
    policy: &TriagePolicy,
) {
    let res = score_timeseries(lc, policy);
    out.push(BenchmarkCaseOutcome {
        case_id: id.to_string(),
        modality: "time_series".to_string(),
        expected_positive: expected,
        predicted_positive: res.passes_threshold,
        surprise: res.score.surprise,
        snr: res.score.snr,
        correct: expected == res.passes_threshold,
    });
}

fn synthetic_noise_frame(sz: usize, seed: u64) -> Image2D {
    let mut px = Vec::with_capacity(sz * sz);
    for y in 0..sz {
        for x in 0..sz {
            let n = splitmix_gaussian(x as u64, y as u64, seed) * 2.0;
            px.push(100.0 + n);
        }
    }
    Image2D::new(sz, sz, px).unwrap()
}

fn add_gaussian_psf(base: &Image2D, cx: f64, cy: f64, amp: f64, denom: f64) -> Image2D {
    let mut px = base.pixels.clone();
    for y in 0..base.height {
        for x in 0..base.width {
            let r2 = (x as f64 - cx).powi(2) + (y as f64 - cy).powi(2);
            px[y * base.width + x] += amp * (-r2 / denom).exp();
        }
    }
    Image2D::new(base.width, base.height, px).unwrap()
}

fn synthetic_lightcurve(
    n: usize,
    dip: Option<(std::ops::Range<usize>, f64)>,
    seed: u64,
) -> TimeSeries {
    let mut ts = Vec::with_capacity(n);
    let mut vals = Vec::with_capacity(n);
    for i in 0..n {
        let t = 2000.0 + i as f64 * 0.02;
        let noise = splitmix_gaussian(i as u64, 1, seed) * 0.0008;
        let d = match &dip {
            Some((range, depth)) if range.contains(&i) => *depth,
            _ => 0.0,
        };
        ts.push(t);
        vals.push(1.0 + noise + d);
    }
    TimeSeries::new(ts, vals).unwrap()
}

fn splitmix_gaussian(x: u64, y: u64, seed: u64) -> f64 {
    let mut sum = 0.0;
    for k in 0..4u64 {
        let mut z = x
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(y.wrapping_mul(0xBF58_476D_1CE4_E5B9))
            .wrapping_add(seed.wrapping_mul(0x94D0_49BB_1331_11EB))
            .wrapping_add(k.wrapping_mul(0x2545_F491_4F6C_DD1D));
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        sum += ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
    }
    (sum - 2.0) * 1.7320508075688772
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_policy_passes_benchmark_and_bad_policy_is_rejected() {
        let good = TriagePolicy::default();
        let good_report = evaluate_policy(&good, 0.80, 0.80);
        assert!(
            good_report.passed_gate,
            "default policy should pass benchmark: {good_report:?}"
        );
        assert!(good_report.precision >= 0.80);
        assert!(good_report.recall >= 0.80);

        // Overly loose policy triggers false positives on pure noise, cosmic rays & 1-pt glitches
        let noisy = TriagePolicy {
            name: "too_loose".into(),
            min_cutout_snr: 1.0,
            max_cosmic_ray_sharpness: 100.0,
            min_transit_dip_sigma: 1.5,
            min_transit_points: 1,
            min_surprise_emit: 0.05,
            ..Default::default()
        };
        let bad_report = evaluate_policy(&noisy, 0.80, 0.80);
        assert!(!bad_report.passed_gate);
        assert!(bad_report.false_positives >= 3);
    }
}
