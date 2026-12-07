//! Pure-Rust VLM Triplet Renderer (`[Science | Reference | Difference]`).
//!
//! Converts 2D astronomical cutouts into clean side-by-side PNG triplets using
//! robust percentile / zscale clipping + arcsinh stretching, panel dividers,
//! crosshair target reticles, and a North-up / East-left orientation marker so
//! Vision-Language Models can spot cosmic rays, satellite streaks, and genuine
//! transients immediately.

use std::path::Path;

use anyhow::{Context, Result};
use image::{Rgb, RgbImage};
use serde::{Deserialize, Serialize};

use crate::traits::{Image2D, Spectrogram};

/// Rendering configuration for `[Science | Reference | Difference]` PNG triplets.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripletOptions {
    /// Target output width/height per square panel in pixels (upscaled via nearest-neighbor if smaller).
    pub panel_size: u32,
    /// Arcsinh softening parameter (smaller = stronger boost for faint wings).
    pub asinh_a: f64,
    /// Lower percentile clip for Science/Reference frames (default 1.0%).
    pub low_percentile: f64,
    /// Upper percentile clip for Science/Reference frames (default 99.5%).
    pub high_percentile: f64,
    /// Draw subtle center target crosshair & N/E orientation ticks.
    pub annotate: bool,
}

impl Default for TripletOptions {
    fn default() -> Self {
        Self {
            panel_size: 192,
            asinh_a: 0.08,
            low_percentile: 1.0,
            high_percentile: 99.5,
            annotate: true,
        }
    }
}

/// Compact metadata returned alongside a saved single-frame archival cutout PNG.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CutoutPngMetadata {
    pub path: String,
    pub width: u32,
    pub height: u32,
    pub median: f64,
    pub sigma: f64,
}

/// Render a single 2D archival cutout (e.g. DESI Legacy / Hubble) to a VLM-ready PNG
/// with arcsinh stretch, target reticle, and N/E orientation compass.
pub fn render_cutout_png(
    image: &Image2D,
    output_path: impl AsRef<Path>,
    options: &TripletOptions,
) -> Result<CutoutPngMetadata> {
    let panel_sz = options.panel_size.max(32);
    let border = 4u32;
    let total = panel_sz + border * 2;
    let mut canvas = RgbImage::from_pixel(total, total, Rgb([20, 24, 34]));
    let panel = render_single_panel(image, panel_sz, options, ColorMap::Grayscale);
    for y in 0..panel_sz {
        for x in 0..panel_sz {
            canvas.put_pixel(border + x, border + y, *panel.get_pixel(x, y));
        }
    }
    if options.annotate {
        draw_reticle(&mut canvas, border + panel_sz / 2, border + panel_sz / 2);
        draw_compass(&mut canvas, border + 10, border + panel_sz - 12);
    }
    if let Some(parent) = output_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create cutout directory {}", parent.display())
            })?;
        }
    }
    canvas.save(output_path.as_ref()).with_context(|| {
        format!(
            "failed to save cutout PNG to {}",
            output_path.as_ref().display()
        )
    })?;

    let stats = robust_stats(&image.finite_valid_values());
    Ok(CutoutPngMetadata {
        path: output_path.as_ref().display().to_string(),
        width: total,
        height: total,
        median: (stats.median * 10_000.0).round() / 10_000.0,
        sigma: (stats.sigma * 10_000.0).round() / 10_000.0,
    })
}

/// Render a 2D radio/SDR `Spectrogram` waterfall to a VLM-ready PNG (plasma-like dark colormap).
pub fn render_waterfall_png(
    spec: &Spectrogram,
    output_path: impl AsRef<Path>,
    width: u32,
    height: u32,
) -> Result<CutoutPngMetadata> {
    let w = width.clamp(128, 1024);
    let h = height.clamp(96, 768);
    let mut valid: Vec<f64> = spec
        .power_db
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .collect();
    valid.sort_by(|a, b| a.total_cmp(b));
    let vmin = percentile_sorted(&valid, 5.0);
    let vmax = percentile_sorted(&valid, 99.5);
    let span = (vmax - vmin).max(1e-9);

    let mut canvas = RgbImage::new(w, h);
    for py in 0..h {
        let t_idx = ((py as usize * spec.n_time) / h as usize).min(spec.n_time.saturating_sub(1));
        for px in 0..w {
            let f_idx =
                ((px as usize * spec.n_freq) / w as usize).min(spec.n_freq.saturating_sub(1));
            let val = spec.get(t_idx, f_idx).unwrap_or(vmin);
            let norm = ((val - vmin) / span).clamp(0.0, 1.0);
            canvas.put_pixel(px, py, plasma_rgb(norm));
        }
    }

    if let Some(parent) = output_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed creating waterfall directory {}", parent.display())
            })?;
        }
    }
    canvas.save(output_path.as_ref()).with_context(|| {
        format!(
            "failed saving waterfall PNG to {}",
            output_path.as_ref().display()
        )
    })?;

    let stats = robust_stats(&valid);
    Ok(CutoutPngMetadata {
        path: output_path.as_ref().display().to_string(),
        width: w,
        height: h,
        median: (stats.median * 10_000.0).round() / 10_000.0,
        sigma: (stats.sigma * 10_000.0).round() / 10_000.0,
    })
}

fn plasma_rgb(t: f64) -> Rgb<u8> {
    let t = t.clamp(0.0, 1.0);
    let (r, g, b) = if t < 0.35 {
        let k = t / 0.35;
        (12.0 + 78.0 * k, 8.0 + 22.0 * k, 32.0 + 118.0 * k)
    } else if t < 0.70 {
        let k = (t - 0.35) / 0.35;
        (90.0 + 135.0 * k, 30.0 + 55.0 * k, 150.0 - 40.0 * k)
    } else {
        let k = (t - 0.70) / 0.30;
        (225.0 + 30.0 * k, 85.0 + 160.0 * k, 110.0 - 50.0 * k)
    };
    Rgb([r.round() as u8, g.round() as u8, b.round() as u8])
}

/// Compact metadata returned alongside the saved triplet PNG path (never raw pixels).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TripletMetadata {
    pub path: String,
    pub total_width: u32,
    pub total_height: u32,
    pub panel_size: u32,
    pub panels: [String; 3],
    pub science_median: f64,
    pub reference_median: f64,
    pub difference_peak_snr: f64,
}

/// Render `[Science | Reference | Difference]` to a PNG file on disk.
///
/// If `difference` is `None`, it is computed as `science - reference`.
pub fn render_triplet_png(
    science: &Image2D,
    reference: &Image2D,
    difference: Option<&Image2D>,
    output_path: impl AsRef<Path>,
    options: &TripletOptions,
) -> Result<TripletMetadata> {
    let computed_diff;
    let diff = match difference {
        Some(d) => d,
        None => {
            computed_diff = science.difference(reference)?;
            &computed_diff
        }
    };

    let panel_sz = options.panel_size.max(32);
    let divider = 4u32;
    let border = 4u32;
    let total_width = border * 2 + panel_sz * 3 + divider * 2;
    let total_height = border * 2 + panel_sz;

    let mut canvas = RgbImage::from_pixel(total_width, total_height, Rgb([20, 24, 34]));

    let sci_panel = render_single_panel(science, panel_sz, options, ColorMap::Grayscale);
    let ref_panel = render_single_panel(reference, panel_sz, options, ColorMap::Grayscale);
    let diff_panel = render_single_panel(diff, panel_sz, options, ColorMap::DivergingBlueRed);

    let offsets = [
        border,
        border + panel_sz + divider,
        border + panel_sz * 2 + divider * 2,
    ];
    for (panel, x_off) in [&sci_panel, &ref_panel, &diff_panel]
        .into_iter()
        .zip(offsets)
    {
        for y in 0..panel_sz {
            for x in 0..panel_sz {
                canvas.put_pixel(x_off + x, border + y, *panel.get_pixel(x, y));
            }
        }
        if options.annotate {
            draw_reticle(&mut canvas, x_off + panel_sz / 2, border + panel_sz / 2);
        }
    }

    if options.annotate {
        // Draw small North-up / East-left L-compass in bottom-left corner of Science panel
        draw_compass(&mut canvas, offsets[0] + 10, border + panel_sz - 12);
    }

    if let Some(parent) = output_path.as_ref().parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).with_context(|| {
                format!("failed to create triplet directory {}", parent.display())
            })?;
        }
    }
    canvas.save(output_path.as_ref()).with_context(|| {
        format!(
            "failed to save triplet PNG to {}",
            output_path.as_ref().display()
        )
    })?;

    let sci_stats = robust_stats(&science.finite_valid_values());
    let ref_stats = robust_stats(&reference.finite_valid_values());
    let diff_vals = diff.finite_valid_values();
    let diff_stats = robust_stats(&diff_vals);
    let peak_abs = diff_vals
        .iter()
        .map(|v| (v - diff_stats.median).abs())
        .fold(0.0_f64, f64::max);
    let diff_peak_snr = if diff_stats.sigma > 1e-12 {
        peak_abs / diff_stats.sigma
    } else {
        0.0
    };

    Ok(TripletMetadata {
        path: output_path.as_ref().display().to_string(),
        total_width,
        total_height,
        panel_size: panel_sz,
        panels: [
            "Science".to_string(),
            "Reference".to_string(),
            "Difference".to_string(),
        ],
        science_median: sci_stats.median,
        reference_median: ref_stats.median,
        difference_peak_snr: (diff_peak_snr * 100.0).round() / 100.0,
    })
}

#[derive(Clone, Copy)]
enum ColorMap {
    Grayscale,
    DivergingBlueRed,
}

fn render_single_panel(
    img: &Image2D,
    panel_size: u32,
    opts: &TripletOptions,
    cmap: ColorMap,
) -> RgbImage {
    let mut out = RgbImage::new(panel_size, panel_size);
    let mut valid = img.finite_valid_values();
    if valid.is_empty() || img.width == 0 || img.height == 0 {
        return out;
    }
    valid.sort_by(|a, b| a.total_cmp(b));

    let (vmin, vmax) = match cmap {
        ColorMap::Grayscale => (
            percentile_sorted(&valid, opts.low_percentile),
            percentile_sorted(&valid, opts.high_percentile),
        ),
        ColorMap::DivergingBlueRed => {
            let stats = robust_stats(&valid);
            let half = (stats.sigma * 6.0).max(
                valid
                    .iter()
                    .map(|v| (v - stats.median).abs())
                    .fold(0.0_f64, f64::max)
                    * 0.5,
            );
            let span = half.max(1e-9);
            (stats.median - span, stats.median + span)
        }
    };
    let span = (vmax - vmin).max(1e-12);
    let a = opts.asinh_a.clamp(1e-4, 10.0);
    let denom = (1.0 / a).asinh();

    for py in 0..panel_size {
        // Flip Y so astronomical North (increasing FITS row) is rendered upward
        let sy =
            img.height - 1 - ((py as usize * img.height) / panel_size as usize).min(img.height - 1);
        for px in 0..panel_size {
            let sx = ((px as usize * img.width) / panel_size as usize).min(img.width - 1);
            let idx = sy * img.width + sx;
            let masked = img.mask.as_ref().map(|m| !m[idx]).unwrap_or(false);
            let val = img.pixels[idx];
            if masked || !val.is_finite() {
                // Highlight masked/NaN pixels in subtle magenta so VLMs spot bad columns
                out.put_pixel(px, py, Rgb([140, 40, 120]));
                continue;
            }
            let rgb = match cmap {
                ColorMap::Grayscale => {
                    let norm = ((val - vmin) / span).clamp(0.0, 1.0);
                    let stretched = ((norm / a).asinh() / denom).clamp(0.0, 1.0);
                    let g = (stretched * 255.0).round() as u8;
                    Rgb([g, g, g])
                }
                ColorMap::DivergingBlueRed => {
                    let mid = 0.5 * (vmin + vmax);
                    let half = 0.5 * span;
                    let signed = ((val - mid) / half).clamp(-1.0, 1.0);
                    let mag = ((signed.abs() / a).asinh() / denom).clamp(0.0, 1.0);
                    if signed >= 0.0 {
                        let base = 28.0;
                        let r = (base + mag * (255.0 - base)).round() as u8;
                        let g = (base + mag * 120.0).round() as u8;
                        let b = (base * (1.0 - 0.5 * mag)).round() as u8;
                        Rgb([r, g, b])
                    } else {
                        let base = 28.0;
                        let r = (base * (1.0 - 0.5 * mag)).round() as u8;
                        let g = (base + mag * 145.0).round() as u8;
                        let b = (base + mag * (255.0 - base)).round() as u8;
                        Rgb([r, g, b])
                    }
                }
            };
            out.put_pixel(px, py, rgb);
        }
    }
    out
}

fn draw_reticle(img: &mut RgbImage, cx: u32, cy: u32) {
    let color = Rgb([56, 220, 180]);
    let gap = 7u32;
    let arm = 5u32;
    let (w, h) = img.dimensions();
    for d in gap..(gap + arm) {
        if cx + d < w {
            img.put_pixel(cx + d, cy, color);
        }
        if cx >= d {
            img.put_pixel(cx - d, cy, color);
        }
        if cy + d < h {
            img.put_pixel(cx, cy + d, color);
        }
        if cy >= d {
            img.put_pixel(cx, cy - d, color);
        }
    }
}

fn draw_compass(img: &mut RgbImage, ox: u32, oy: u32) {
    let color = Rgb([250, 210, 80]);
    let (w, h) = img.dimensions();
    // North (up) arm
    for dy in 0..14 {
        if oy >= dy && ox < w && oy - dy < h {
            img.put_pixel(ox, oy - dy, color);
        }
    }
    // East (left -> standard sky orientation) arm, drawn right if near edge
    for dx in 0..14 {
        let px = ox + dx;
        if px < w && oy < h {
            img.put_pixel(px, oy, color);
        }
    }
}

struct RobustStats {
    median: f64,
    sigma: f64,
}

fn robust_stats(values: &[f64]) -> RobustStats {
    if values.is_empty() {
        return RobustStats {
            median: 0.0,
            sigma: 0.0,
        };
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let median = percentile_sorted(&sorted, 50.0);
    let mut devs: Vec<f64> = sorted.iter().map(|v| (v - median).abs()).collect();
    devs.sort_by(|a, b| a.total_cmp(b));
    let mad = percentile_sorted(&devs, 50.0);
    RobustStats {
        median,
        sigma: mad * 1.4826,
    }
}

fn percentile_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let frac = (p / 100.0).clamp(0.0, 1.0);
    let idx = (frac * (sorted.len() - 1) as f64).round() as usize;
    sorted[idx.min(sorted.len() - 1)]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn renders_valid_triplet_png_with_synthetic_transient() {
        let sz = 32usize;
        let mut ref_px = vec![100.0; sz * sz];
        let mut sci_px = vec![100.0; sz * sz];
        // Add a background star at (8, 8) in both frames
        for y in 0..sz {
            for x in 0..sz {
                let d_star = ((x as f64 - 8.0).powi(2) + (y as f64 - 8.0).powi(2)) / 3.0;
                let star = 400.0 * (-d_star).exp();
                ref_px[y * sz + x] += star;
                sci_px[y * sz + x] += star;
                // Add a bright transient at center (16, 16) in Science only
                let d_tr = ((x as f64 - 16.0).powi(2) + (y as f64 - 16.0).powi(2)) / 2.5;
                sci_px[y * sz + x] += 600.0 * (-d_tr).exp();
            }
        }
        let sci = Image2D::new(sz, sz, sci_px).unwrap();
        let r = Image2D::new(sz, sz, ref_px).unwrap();

        let dir = tempdir().unwrap();
        let out_path = dir.path().join("triplet.png");
        let meta =
            render_triplet_png(&sci, &r, None, &out_path, &TripletOptions::default()).unwrap();

        assert!(out_path.exists());
        assert_eq!(meta.panels, ["Science", "Reference", "Difference"]);
        assert!(meta.total_width > meta.panel_size * 3);
        let decoded = image::open(&out_path).unwrap();
        assert_eq!(decoded.width(), meta.total_width);
        assert_eq!(decoded.height(), meta.total_height);
    }
}
