use chrono::{DateTime, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::traits::SignalModality;

/// Equatorial celestial coordinates (ICRS J2000) in decimal degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SkyCoord {
    /// Right Ascension in decimal degrees `[0.0, 360.0)`.
    pub ra_deg: f64,
    /// Declination in decimal degrees `[-90.0, 90.0]`.
    pub dec_deg: f64,
}

impl SkyCoord {
    /// Construct a validated `SkyCoord`, normalizing RA into `[0.0, 360.0)`.
    pub fn new(ra_deg: f64, dec_deg: f64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            ra_deg.is_finite() && dec_deg.is_finite(),
            "SkyCoord coordinates must be finite"
        );
        anyhow::ensure!(
            (-90.0..=90.0).contains(&dec_deg),
            "Declination {dec_deg} out of valid range [-90, 90]"
        );
        let ra_norm = ra_deg.rem_euclid(360.0);
        Ok(Self {
            ra_deg: ra_norm,
            dec_deg,
        })
    }

    /// Exact spherical angular separation between two sky positions in **arcseconds**
    /// using the numerically stable Vincenty formula on the unit sphere.
    pub fn separation_arcsec(&self, other: &Self) -> f64 {
        let ra1 = self.ra_deg.to_radians();
        let dec1 = self.dec_deg.to_radians();
        let ra2 = other.ra_deg.to_radians();
        let dec2 = other.dec_deg.to_radians();
        let dra = ra2 - ra1;

        let sin_dec1 = dec1.sin();
        let cos_dec1 = dec1.cos();
        let sin_dec2 = dec2.sin();
        let cos_dec2 = dec2.cos();
        let sin_dra = dra.sin();
        let cos_dra = dra.cos();

        let num_a = cos_dec2 * sin_dra;
        let num_b = cos_dec1 * sin_dec2 - sin_dec1 * cos_dec2 * cos_dra;
        let num = (num_a * num_a + num_b * num_b).sqrt();
        let den = sin_dec1 * sin_dec2 + cos_dec1 * cos_dec2 * cos_dra;

        num.atan2(den).to_degrees() * 3600.0
    }

    /// Format as sexagesimal `HH:MM:SS.ss ±DD:MM:SS.s` (ICRS).
    pub fn to_sexagesimal(&self) -> String {
        let total_hours = self.ra_deg / 15.0;
        let h = total_hours.floor() as u32;
        let rem_m = (total_hours - h as f64) * 60.0;
        let m = rem_m.floor() as u32;
        let s = (rem_m - m as f64) * 60.0;

        let sign = if self.dec_deg < 0.0 { '-' } else { '+' };
        let abs_dec = self.dec_deg.abs();
        let d = abs_dec.floor() as u32;
        let rem_dm = (abs_dec - d as f64) * 60.0;
        let dm = rem_dm.floor() as u32;
        let ds = (rem_dm - dm as f64) * 60.0;

        format!("{h:02}:{m:02}:{s:05.2} {sign}{d:02}:{dm:02}:{ds:04.1}")
    }
}

/// Astronomical observation epoch with exact MJD/JD/UTC conversions.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Epoch {
    /// Modified Julian Date (`JD - 2400000.5`).
    pub mjd: f64,
}

impl Epoch {
    /// Unix epoch `1970-01-01T00:00:00Z` corresponds to MJD 40587.0.
    const UNIX_EPOCH_MJD: f64 = 40587.0;
    const JD_MJD_OFFSET: f64 = 2_400_000.5;

    pub fn from_mjd(mjd: f64) -> Self {
        Self { mjd }
    }

    pub fn from_jd(jd: f64) -> Self {
        Self {
            mjd: jd - Self::JD_MJD_OFFSET,
        }
    }

    pub fn from_utc(dt: DateTime<Utc>) -> Self {
        let secs = dt.timestamp() as f64 + (dt.timestamp_subsec_nanos() as f64 * 1e-9);
        Self {
            mjd: Self::UNIX_EPOCH_MJD + secs / 86_400.0,
        }
    }

    pub fn now() -> Self {
        Self::from_utc(Utc::now())
    }

    pub fn jd(&self) -> f64 {
        self.mjd + Self::JD_MJD_OFFSET
    }

    pub fn to_utc(&self) -> Option<DateTime<Utc>> {
        let unix_secs = (self.mjd - Self::UNIX_EPOCH_MJD) * 86_400.0;
        if !unix_secs.is_finite() {
            return None;
        }
        let whole = unix_secs.floor() as i64;
        let nanos = ((unix_secs - whole as f64) * 1e9).round() as u32;
        Utc.timestamp_opt(whole, nanos.min(999_999_999)).single()
    }
}

/// Domain category tag for candidates (open to non-astronomy modalities).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DomainTag {
    OpticalTransient,
    SingleTransitExoplanet,
    ArchivalCutoutAnomaly,
    NearEarthObject,
    TauridSwarm,
    RadioWaterfall,
    SpaceWeather,
    SpacecraftTelemetry,
    TerrestrialSensor,
    Custom(String),
}

impl DomainTag {
    pub fn as_str(&self) -> &str {
        match self {
            Self::OpticalTransient => "optical_transient",
            Self::SingleTransitExoplanet => "single_transit_exoplanet",
            Self::ArchivalCutoutAnomaly => "archival_cutout_anomaly",
            Self::NearEarthObject => "near_earth_object",
            Self::TauridSwarm => "taurid_swarm",
            Self::RadioWaterfall => "radio_waterfall",
            Self::SpaceWeather => "space_weather",
            Self::SpacecraftTelemetry => "spacecraft_telemetry",
            Self::TerrestrialSensor => "terrestrial_sensor",
            Self::Custom(s) => s.as_str(),
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "optical_transient" => Self::OpticalTransient,
            "single_transit_exoplanet" => Self::SingleTransitExoplanet,
            "archival_cutout_anomaly" => Self::ArchivalCutoutAnomaly,
            "near_earth_object" => Self::NearEarthObject,
            "taurid_swarm" => Self::TauridSwarm,
            "radio_waterfall" => Self::RadioWaterfall,
            "space_weather" => Self::SpaceWeather,
            "spacecraft_telemetry" => Self::SpacecraftTelemetry,
            "terrestrial_sensor" => Self::TerrestrialSensor,
            other => Self::Custom(other.to_string()),
        }
    }
}

/// Output of Layer 1 triage scoring for a candidate observation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AnomalyScore {
    /// Normalized surprise score in `[0.0, 1.0]` (`1.0` = highest anomaly surprise).
    pub surprise: f64,
    /// Estimated peak signal-to-noise ratio.
    pub snr: f64,
    /// Name of the scorer / detector policy that produced this score.
    pub detector: String,
    /// Short machine- and agent-readable rationale tags (e.g. `["high_residual_snr", "not_cosmic_ray"]`).
    pub flags: Vec<String>,
}

/// Compact, token-budgeted candidate packet emitted by Layer 1 triage to Layer 2 agents.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CandidatePacket {
    pub id: String,
    /// Upstream alert/object identifier (e.g. Fink `objectId`, TIC ID, DESI brick ID).
    pub source_id: String,
    /// Connector name (e.g. `rubin_fink`, `tess_mast`, `desi_legacy`, `synthetic_demo`).
    pub source: String,
    pub domain: DomainTag,
    pub modality: SignalModality,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub coord: Option<SkyCoord>,
    pub epoch: Epoch,
    pub score: AnomalyScore,
    /// Concise semantic summary (never raw arrays).
    pub summary: String,
    /// Local filesystem paths to rendered PNG triplets, FITS slices, or Parquet files.
    #[serde(default)]
    pub artifact_paths: Vec<String>,
    /// Compact structured metrics (band, magnitude, dip depth, FWHM, etc.).
    #[serde(default)]
    pub metrics: serde_json::Value,
    pub created_at: DateTime<Utc>,
}

impl CandidatePacket {
    pub fn new(
        source_id: impl Into<String>,
        source: impl Into<String>,
        domain: DomainTag,
        modality: SignalModality,
        epoch: Epoch,
        score: AnomalyScore,
        summary: impl Into<String>,
    ) -> Self {
        Self {
            id: format!("cand-{}", Uuid::new_v4().simple()),
            source_id: source_id.into(),
            source: source.into(),
            domain,
            modality,
            coord: None,
            epoch,
            score,
            summary: summary.into(),
            artifact_paths: Vec::new(),
            metrics: serde_json::json!({}),
            created_at: Utc::now(),
        }
    }

    pub fn with_coord(mut self, coord: Option<SkyCoord>) -> Self {
        self.coord = coord;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn skycoord_separation_is_accurate() {
        let a = SkyCoord::new(180.0, 0.0).unwrap();
        let b = SkyCoord::new(180.0, 1.0 / 3600.0).unwrap();
        let sep = a.separation_arcsec(&b);
        assert!((sep - 1.0).abs() < 1e-6, "expected ~1.0\", got {sep}");

        let wrapped = SkyCoord::new(-10.0, 45.0).unwrap();
        assert!((wrapped.ra_deg - 350.0).abs() < 1e-9);
    }

    #[test]
    fn epoch_round_trip_utc() {
        let dt = Utc.with_ymd_and_hms(2026, 12, 6, 12, 0, 0).unwrap();
        let ep = Epoch::from_utc(dt);
        let back = ep.to_utc().unwrap();
        assert_eq!(back.timestamp(), dt.timestamp());
    }
}
