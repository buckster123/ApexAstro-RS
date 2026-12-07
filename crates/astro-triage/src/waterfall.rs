//! Domain-Agnostic Radio / SDR Spectrogram Waterfall Anomaly Scorer.
//!
//! Demonstrates `astro-core`'s domain-agnostic `ObservationTensor` / `Spectrogram`
//! architecture: performs per-frequency-channel median/MAD background subtraction
//! (cancelling persistent narrowband terrestrial RFI carriers) and surfaces transient
//! meteor-scatter pings or broadband/dispersed radio bursts.

use anyhow::Result;
use astro_core::{AnomalyScore, Spectrogram};
use serde::{Deserialize, Serialize};

use crate::policy::TriagePolicy;

/// Compact AUX summary emitted by Layer 1 radio/SDR waterfall triage.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WaterfallTriageResult {
    pub n_time: usize,
    pub n_freq: usize,
    pub peak_time_sec: f64,
    pub peak_freq_mhz: f64,
    pub peak_snr: f64,
    /// Number of persistent RFI channels flagged & suppressed by per-channel baseline subtraction.
    pub persistent_rfi_channels: usize,
    /// Number of contiguous frequency channels participating in the peak transient burst.
    pub burst_bandwidth_channels: usize,
    pub score: AnomalyScore,
    pub passes_threshold: bool,
}

/// Score a 2D time-frequency `Spectrogram` for transient radio bursts while rejecting
/// persistent narrowband RFI carriers.
pub fn score_waterfall(spec: &Spectrogram, policy: &TriagePolicy) -> Result<WaterfallTriageResult> {
    anyhow::ensure!(
        spec.n_time >= 4 && spec.n_freq >= 4,
        "Spectrogram must be at least 4x4 (got {}x{})",
        spec.n_time,
        spec.n_freq
    );

    // 1. Compute per-frequency-channel median & MAD across time.
    //    Persistent terrestrial RFI has an elevated channel median across ALL time steps,
    //    so subtracting each channel's temporal median cancels static carriers cleanly.
    let mut ch_medians = vec![0.0_f64; spec.n_freq];
    let mut ch_sigmas = vec![1.0_f64; spec.n_freq];

    for f in 0..spec.n_freq {
        let mut col: Vec<f64> = (0..spec.n_time)
            .filter_map(|t| spec.get(t, f).filter(|v| v.is_finite()))
            .collect();
        if col.is_empty() {
            continue;
        }
        col.sort_by(|a, b| a.total_cmp(b));
        let med = percentile_sorted(&col, 50.0);
        let mut devs: Vec<f64> = col.iter().map(|v| (v - med).abs()).collect();
        devs.sort_by(|a, b| a.total_cmp(b));
        let sig = (percentile_sorted(&devs, 50.0) * 1.4826).max(1e-6);
        ch_medians[f] = med;
        ch_sigmas[f] = sig;
    }

    // Identify persistent RFI channels (channel median > global_median + 5 * global_sigma)
    let mut sorted_meds = ch_medians.clone();
    sorted_meds.sort_by(|a, b| a.total_cmp(b));
    let global_med = percentile_sorted(&sorted_meds, 50.0);
    let mut med_devs: Vec<f64> = sorted_meds.iter().map(|m| (m - global_med).abs()).collect();
    med_devs.sort_by(|a, b| a.total_cmp(b));
    let global_med_sig = (percentile_sorted(&med_devs, 50.0) * 1.4826).max(0.5);

    let mut persistent_rfi_channels = 0usize;
    let mut rfi_mask = vec![false; spec.n_freq];
    for f in 0..spec.n_freq {
        if (ch_medians[f] - global_med) > 5.0 * global_med_sig {
            rfi_mask[f] = true;
            persistent_rfi_channels += 1;
        }
    }

    // 2. Scan residual SNR map (skipping persistent RFI channels) for peak transient burst
    let mut peak_snr = 0.0_f64;
    let mut peak_t = 0usize;
    let mut peak_f = 0usize;

    for t in 0..spec.n_time {
        for f in 0..spec.n_freq {
            if rfi_mask[f] {
                continue;
            }
            if let Some(val) = spec.get(t, f) {
                if val.is_finite() {
                    let z = (val - ch_medians[f]) / ch_sigmas[f];
                    if z > peak_snr {
                        peak_snr = z;
                        peak_t = t;
                        peak_f = f;
                    }
                }
            }
        }
    }

    // Measure burst spectral width (channels > 4 sigma at peak_t)
    let mut bw_channels = 0usize;
    for f in 0..spec.n_freq {
        if rfi_mask[f] {
            continue;
        }
        if let Some(val) = spec.get(peak_t, f) {
            if (val - ch_medians[f]) / ch_sigmas[f] >= 4.0 {
                bw_channels += 1;
            }
        }
    }

    let mut flags = Vec::new();
    if persistent_rfi_channels > 0 {
        flags.push(format!("rfi_channels_suppressed:{persistent_rfi_channels}"));
    }
    if peak_snr >= policy.min_cutout_snr {
        if bw_channels <= 3 {
            flags.push("narrowband_meteor_ping".to_string());
        } else {
            flags.push("broadband_radio_transient".to_string());
        }
    }

    let surprise = ((peak_snr - policy.min_cutout_snr + 2.0) / 14.0)
        .tanh()
        .clamp(0.0, 1.0);
    let passes_threshold =
        peak_snr >= policy.min_cutout_snr && surprise >= policy.min_surprise_emit;

    Ok(WaterfallTriageResult {
        n_time: spec.n_time,
        n_freq: spec.n_freq,
        peak_time_sec: round3(spec.time_sec(peak_t)),
        peak_freq_mhz: round4(spec.freq_mhz(peak_f)),
        peak_snr: round2(peak_snr),
        persistent_rfi_channels,
        burst_bandwidth_channels: bw_channels,
        score: AnomalyScore {
            surprise: round4(surprise),
            snr: round2(peak_snr),
            detector: format!("waterfall:{}", policy.name),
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
fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn suppresses_persistent_rfi_and_detects_meteor_scatter_ping() {
        let nt = 40usize;
        let nf = 64usize;
        let mut power = Vec::with_capacity(nt * nf);
        for t in 0..nt {
            for f in 0..nf {
                let noise = (((t * 19 + f * 37) as f64).sin()) * 0.8;
                // Persistent terrestrial RFI carrier on channel 10 across ALL times
                let rfi = if f == 10 { 22.0 } else { 0.0 };
                // Brief meteor-scatter reflection ping around t=20..23, f=42
                let meteor = if (20..=22).contains(&t) && (41..=43).contains(&f) {
                    16.0
                } else {
                    0.0
                };
                power.push(-85.0 + noise + rfi + meteor);
            }
        }
        let spec = Spectrogram::new(nt, nf, 143.0, 0.005, 0.25, power).unwrap();
        let res = score_waterfall(&spec, &TriagePolicy::default()).unwrap();

        assert_eq!(res.persistent_rfi_channels, 1);
        assert!(res.passes_threshold);
        assert!((res.peak_freq_mhz - 143.21).abs() < 0.01);
        assert!(res
            .score
            .flags
            .iter()
            .any(|f| f == "narrowband_meteor_ping"));
    }
}
