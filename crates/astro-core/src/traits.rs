use serde::{Deserialize, Serialize};

/// High-level modality of an observed scientific signal.
///
/// Designed to be domain-agnostic so astronomy (`Image2D`, `TimeSeries`),
/// radio/SDR (`Spectrogram`), and terrestrial sensor grids share the same
/// Layer 1 triage and Layer 2 MCP pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SignalModality {
    Image2d,
    TimeSeries,
    Spectrogram,
    CatalogRow,
}

/// Generic multidimensional observation tensor trait.
///
/// Allows `astro-triage` scorers (statistical, wavelet, ONNX) to operate on
/// FITS cutouts, radio waterfalls, or sensor matrices without coupling to
/// astronomy-only structs.
pub trait ObservationTensor {
    /// Dimension extents, e.g. `[height, width]` for a 2D cutout or `[freq, time]` for a spectrogram.
    fn shape(&self) -> &[usize];

    /// Flat row-major floating-point samples.
    fn as_slice(&self) -> &[f64];

    /// Optional boolean bad-pixel / quality mask (same length as `as_slice()`; `true` = valid).
    fn valid_mask(&self) -> Option<&[bool]> {
        None
    }

    /// Modality descriptor for routing to compatible triage scorers.
    fn modality(&self) -> SignalModality;

    /// Total number of elements in the tensor.
    fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Returns `true` if the tensor has no samples.
    fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

/// Generic 1D time-series observation trait (e.g., TESS light curves, flux histories, seismic traces).
pub trait TimeSeriesSignal {
    /// Sample timestamps in days (e.g. MJD, BTJD, or relative days).
    fn timestamps(&self) -> &[f64];

    /// Measured signal values (flux, magnitude, amplitude).
    fn values(&self) -> &[f64];

    /// Optional per-sample 1-sigma measurement uncertainties.
    fn errors(&self) -> Option<&[f64]> {
        None
    }

    /// Number of samples.
    fn len(&self) -> usize {
        self.timestamps().len().min(self.values().len())
    }

    /// Returns `true` if the time series has no samples.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Concrete 2D image tensor (e.g., FITS sky cutout, difference frame, or 2D spectrogram slice).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Image2D {
    pub width: usize,
    pub height: usize,
    pub pixels: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub mask: Option<Vec<bool>>,
    #[serde(skip)]
    shape_cache: [usize; 2],
}

impl Image2D {
    /// Create a new 2D image tensor, validating `pixels.len() == width * height`.
    pub fn new(width: usize, height: usize, pixels: Vec<f64>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            pixels.len() == width * height,
            "Image2D pixel length ({}) does not match {}x{} ({})",
            pixels.len(),
            width,
            height,
            width * height
        );
        Ok(Self {
            width,
            height,
            pixels,
            mask: None,
            shape_cache: [height, width],
        })
    }

    /// Attach a per-pixel validity mask (`true` = good pixel, `false` = masked/bad).
    pub fn with_mask(mut self, mask: Vec<bool>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            mask.len() == self.pixels.len(),
            "Image2D mask length ({}) does not match pixel count ({})",
            mask.len(),
            self.pixels.len()
        );
        self.mask = Some(mask);
        Ok(self)
    }

    /// Fetch pixel value at `(x, y)` (column `x`, row `y`).
    pub fn get(&self, x: usize, y: usize) -> Option<f64> {
        if x < self.width && y < self.height {
            self.pixels.get(y * self.width + x).copied()
        } else {
            None
        }
    }

    /// Compute pixel-wise difference (`self - other`) if dimensions match.
    pub fn difference(&self, reference: &Self) -> anyhow::Result<Self> {
        anyhow::ensure!(
            self.width == reference.width && self.height == reference.height,
            "Image2D dimension mismatch: {}x{} vs {}x{}",
            self.width,
            self.height,
            reference.width,
            reference.height
        );
        let diff: Vec<f64> = self
            .pixels
            .iter()
            .zip(reference.pixels.iter())
            .map(|(a, b)| a - b)
            .collect();
        let mask = match (&self.mask, &reference.mask) {
            (Some(a), Some(b)) => Some(a.iter().zip(b).map(|(x, y)| *x && *y).collect()),
            (Some(a), None) => Some(a.clone()),
            (None, Some(b)) => Some(b.clone()),
            (None, None) => None,
        };
        let mut out = Self::new(self.width, self.height, diff)?;
        out.mask = mask;
        Ok(out)
    }

    /// Return all finite, unmasked pixel values.
    pub fn finite_valid_values(&self) -> Vec<f64> {
        match &self.mask {
            Some(mask) => self
                .pixels
                .iter()
                .zip(mask.iter())
                .filter_map(|(&v, &ok)| if ok && v.is_finite() { Some(v) } else { None })
                .collect(),
            None => self
                .pixels
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .collect(),
        }
    }
}

impl ObservationTensor for Image2D {
    fn shape(&self) -> &[usize] {
        &self.shape_cache
    }

    fn as_slice(&self) -> &[f64] {
        &self.pixels
    }

    fn valid_mask(&self) -> Option<&[bool]> {
        self.mask.as_deref()
    }

    fn modality(&self) -> SignalModality {
        SignalModality::Image2d
    }
}

/// Concrete 1D time-series signal.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TimeSeries {
    pub timestamps: Vec<f64>,
    pub values: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub errors: Option<Vec<f64>>,
    #[serde(default)]
    pub unit: String,
}

impl TimeSeries {
    pub fn new(timestamps: Vec<f64>, values: Vec<f64>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            timestamps.len() == values.len(),
            "TimeSeries timestamps ({}) and values ({}) length mismatch",
            timestamps.len(),
            values.len()
        );
        Ok(Self {
            timestamps,
            values,
            errors: None,
            unit: "relative_flux".to_string(),
        })
    }

    pub fn with_errors(mut self, errors: Vec<f64>) -> anyhow::Result<Self> {
        anyhow::ensure!(
            errors.len() == self.values.len(),
            "TimeSeries errors ({}) and values ({}) length mismatch",
            errors.len(),
            self.values.len()
        );
        self.errors = Some(errors);
        Ok(self)
    }
}

impl TimeSeriesSignal for TimeSeries {
    fn timestamps(&self) -> &[f64] {
        &self.timestamps
    }

    fn values(&self) -> &[f64] {
        &self.values
    }

    fn errors(&self) -> Option<&[f64]> {
        self.errors.as_deref()
    }
}

/// Concrete 2D time-frequency spectrogram tensor (e.g., RTL-SDR radio astronomy,
/// meteor-scatter waterfalls, or seismic/infrasound feeds) implementing `ObservationTensor`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Spectrogram {
    /// Number of frequency bins (columns).
    pub n_freq: usize,
    /// Number of time steps (rows).
    pub n_time: usize,
    /// Start frequency of bin 0 in MHz.
    pub freq_start_mhz: f64,
    /// Frequency spacing per bin in MHz.
    pub freq_step_mhz: f64,
    /// Integration time per row in seconds.
    pub time_step_secs: f64,
    /// Row-major power values (`n_time * n_freq`, row = time, col = freq).
    pub power_db: Vec<f64>,
    #[serde(skip)]
    shape_cache: [usize; 2],
}

impl Spectrogram {
    pub fn new(
        n_time: usize,
        n_freq: usize,
        freq_start_mhz: f64,
        freq_step_mhz: f64,
        time_step_secs: f64,
        power_db: Vec<f64>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            power_db.len() == n_time * n_freq,
            "Spectrogram length ({}) does not match {}x{} ({})",
            power_db.len(),
            n_time,
            n_freq,
            n_time * n_freq
        );
        Ok(Self {
            n_freq,
            n_time,
            freq_start_mhz,
            freq_step_mhz,
            time_step_secs,
            power_db,
            shape_cache: [n_time, n_freq],
        })
    }

    pub fn get(&self, t_idx: usize, f_idx: usize) -> Option<f64> {
        if t_idx < self.n_time && f_idx < self.n_freq {
            self.power_db.get(t_idx * self.n_freq + f_idx).copied()
        } else {
            None
        }
    }

    pub fn freq_mhz(&self, f_idx: usize) -> f64 {
        self.freq_start_mhz + (f_idx as f64) * self.freq_step_mhz
    }

    pub fn time_sec(&self, t_idx: usize) -> f64 {
        (t_idx as f64) * self.time_step_secs
    }
}

impl ObservationTensor for Spectrogram {
    fn shape(&self) -> &[usize] {
        &self.shape_cache
    }

    fn as_slice(&self) -> &[f64] {
        &self.power_db
    }

    fn modality(&self) -> SignalModality {
        SignalModality::Spectrogram
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image2d_difference_and_mask_propagation() {
        let sci = Image2D::new(2, 2, vec![10.0, 20.0, 30.0, 40.0])
            .unwrap()
            .with_mask(vec![true, true, false, true])
            .unwrap();
        let ref_img = Image2D::new(2, 2, vec![9.0, 19.0, 25.0, 40.0]).unwrap();
        let diff = sci.difference(&ref_img).unwrap();
        assert_eq!(diff.as_slice(), &[1.0, 1.0, 5.0, 0.0]);
        assert_eq!(diff.finite_valid_values(), vec![1.0, 1.0, 0.0]);
        assert_eq!(diff.shape(), &[2, 2]);
        assert_eq!(diff.modality(), SignalModality::Image2d);
    }
}
