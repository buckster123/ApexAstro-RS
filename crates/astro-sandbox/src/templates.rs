//! Parameterized ephemeral Python worker script templates for `astro-sandbox`.
//!
//! Keeps astronomical library glue (`lightkurve` PLD detrending, centroid-shift vetting)
//! deterministic, injection-safe, and strictly token-budgeted (compact JSON stdout).

use serde::{Deserialize, Serialize};

/// Configuration for the TESS `lightkurve` PLD detrending & single-transit dip worker.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TessPldRequest {
    /// TESS target identifier (e.g. `"TIC 25155310"`, `"Pi Mensae"`, `"TOI-700"`).
    pub target: String,
    /// Optional TESS sector number (omit to use the first available SPOC Target Pixel File).
    #[serde(default)]
    pub sector: Option<u32>,
    /// Minimum negative dip significance in robust MAD sigma (default `4.5`).
    #[serde(default = "default_dip_sigma")]
    pub dip_sigma: f64,
    /// Minimum contiguous cadences in a dip (default `3`).
    #[serde(default = "default_min_points")]
    pub min_points: usize,
    /// Maximum number of PLD principal components (default `5`).
    #[serde(default = "default_pld_components")]
    pub pld_components: usize,
}

fn default_dip_sigma() -> f64 {
    4.5
}
fn default_min_points() -> usize {
    3
}
fn default_pld_components() -> usize {
    5
}

/// Sanitize a target identifier so it is safe to embed as a JSON string literal.
fn sanitize_target(raw: &str) -> anyhow::Result<String> {
    let trimmed = raw.trim();
    anyhow::ensure!(!trimmed.is_empty(), "target identifier must not be empty");
    anyhow::ensure!(
        trimmed.len() <= 80,
        "target identifier too long (max 80 chars)"
    );
    anyhow::ensure!(
        trimmed
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '+' | '.' | ':')),
        "target identifier contains unsupported characters"
    );
    Ok(trimmed.to_string())
}

/// Generate a self-contained `lightkurve` PLD detrending + single-transit dip & centroid-shift
/// vetting Python script suitable for `run_python_script`.
pub fn render_tess_pld_single_transit_script(req: &TessPldRequest) -> anyhow::Result<String> {
    let target = sanitize_target(&req.target)?;
    let target_json = serde_json::to_string(&target)?;
    let sector_py = match req.sector {
        Some(s) => s.to_string(),
        None => "None".to_string(),
    };
    let dip_sigma = req.dip_sigma.clamp(2.0, 20.0);
    let min_points = req.min_points.clamp(2, 50);
    let pld_components = req.pld_components.clamp(1, 15);

    Ok(format!(
        r#"# ApexAstro-RS Sandbox Template: tess_pld_single_transit
# Runs TESS Pixel Level Decorrelation (PLD) detrending, MAD single-transit search,
# and in-transit centroid-shift vetting to flag background eclipsing binaries (BEBs).
import json
import sys

TARGET = {target_json}
SECTOR = {sector_py}
DIP_SIGMA = {dip_sigma:.3}
MIN_POINTS = {min_points}
PLD_COMPONENTS = {pld_components}

try:
    import numpy as np
    import lightkurve as lk
except Exception as exc:
    print(json.dumps({{
        "status": "missing_dependency",
        "template": "tess_pld_single_transit",
        "target": TARGET,
        "error": str(exc),
        "install_hint": "python3 -m venv ~/.apex-astro/.venv && ~/.apex-astro/.venv/bin/pip install astropy lightkurve astroquery"
    }}))
    sys.exit(0)

search = lk.search_targetpixelfile(TARGET, mission="TESS", author="SPOC", sector=SECTOR)
if len(search) == 0:
    search = lk.search_targetpixelfile(TARGET, mission="TESS", sector=SECTOR)
if len(search) == 0:
    print(json.dumps({{
        "status": "no_tpf_found",
        "template": "tess_pld_single_transit",
        "target": TARGET,
        "sector": SECTOR,
    }}))
    sys.exit(0)

tpf = search[0].download()
pld = tpf.to_corrector("pld")
lc = pld.correct(pca_components=PLD_COMPONENTS).remove_nans().normalize()

time = np.asarray(lc.time.value, dtype=float)
flux = np.asarray(lc.flux.value, dtype=float)
med = float(np.nanmedian(flux))
mad_sigma = float(max(np.nanmedian(np.abs(flux - med)) * 1.4826, 1e-9))

# Centroids from the TPF for background-eclipsing-binary (BEB) vetting
cx, cy = tpf.estimate_centroids()
cx_arr = np.asarray(cx.value, dtype=float)
cy_arr = np.asarray(cy.value, dtype=float)
tpf_time = np.asarray(tpf.time.value, dtype=float)
cx_med = float(np.nanmedian(cx_arr))
cy_med = float(np.nanmedian(cy_arr))

dips = []
run_start = None
for idx in range(len(flux) + 1):
    in_dip = (idx < len(flux)) and (((med - flux[idx]) / mad_sigma) >= DIP_SIGMA)
    if run_start is None and in_dip:
        run_start = idx
    elif run_start is not None and not in_dip:
        length = idx - run_start
        if length >= MIN_POINTS:
            t0 = float(time[run_start])
            t1 = float(time[idx - 1])
            seg = flux[run_start:idx]
            min_f = float(np.nanmin(seg))
            peak_sig = float((med - min_f) / mad_sigma)
            depth = float((med - min_f) / max(abs(med), 1e-9))
            in_mask = (tpf_time >= t0) & (tpf_time <= t1)
            if np.any(in_mask):
                dx = float(np.nanmedian(cx_arr[in_mask]) - cx_med)
                dy = float(np.nanmedian(cy_arr[in_mask]) - cy_med)
                centroid_shift_px = float(np.hypot(dx, dy))
            else:
                centroid_shift_px = None
            dips.append({{
                "start_btjd": round(t0, 5),
                "end_btjd": round(t1, 5),
                "duration_days": round(max(t1 - t0, 0.0), 5),
                "depth_ppm": round(depth * 1e6, 1),
                "peak_sigma": round(peak_sig, 2),
                "num_points": int(length),
                "centroid_shift_px": round(centroid_shift_px, 4) if centroid_shift_px is not None else None,
                "beb_warning": bool(centroid_shift_px is not None and centroid_shift_px > 0.25),
            }})
        run_start = None

dips.sort(key=lambda d: d["peak_sigma"], reverse=True)
print(json.dumps({{
    "status": "ok",
    "template": "tess_pld_single_transit",
    "target": TARGET,
    "sector": int(getattr(tpf, "sector", -1)),
    "n_cadences": int(len(flux)),
    "pld_components": PLD_COMPONENTS,
    "robust_sigma_ppm": round(mad_sigma * 1e6, 1),
    "dip_count": len(dips),
    "dips": dips[:10],
}}))
"#
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn renders_safe_tess_pld_template_and_rejects_injection() {
        let req = TessPldRequest {
            target: "TIC 25155310".to_string(),
            sector: Some(1),
            dip_sigma: 4.5,
            min_points: 3,
            pld_components: 5,
        };
        let script = render_tess_pld_single_transit_script(&req).unwrap();
        assert!(script.contains(r#"TARGET = "TIC 25155310""#));
        assert!(script.contains("SECTOR = 1"));
        assert!(script.contains("to_corrector(\"pld\")"));
        assert!(script.contains("beb_warning"));

        let bad = TessPldRequest {
            target: "TIC 123\"; import os; os.system('id')".to_string(),
            sector: None,
            dip_sigma: 4.5,
            min_points: 3,
            pld_components: 5,
        };
        assert!(render_tess_pld_single_transit_script(&bad).is_err());
    }
}
