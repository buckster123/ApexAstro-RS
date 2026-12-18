//! `astro-ingest` — SSRF-guarded async astronomical connectors and catalog crossmatchers.

pub mod client;
pub mod crossmatch;
pub mod desi;
pub mod dsn;
pub mod fink;
pub mod mpc;
pub mod panstarrs;
pub mod seismo;
pub mod space_weather;
pub mod tess;

use anyhow::Result;
use astro_core::{CandidatePacket, DomainTag};
use async_trait::async_trait;

pub use client::{AstroHttpClient, DEFAULT_ALLOWED_HOSTS};
pub use crossmatch::{crossmatch_all, CatalogMatch, CrossmatchReport, NoveltyVerdict};
pub use desi::DesiCutoutFetcher;
pub use dsn::{
    DsnSignalLock, DsnSnapshot, SatNogsObservation, SpacecraftTelemetryConnector,
    SpacecraftTelemetryReport,
};
pub use fink::{FinkObjectMeta, FinkTransientConnector, FinkTripletCutout};
pub use mpc::{assess_taurid_swarm, MpcNeoEntry, MpcNeocpConnector, TauridAssessment};
pub use panstarrs::{
    fetch_archival_fits_batch, ArchivalCutoutSurvey, FetchedArchivalCutout, PanStarrsCutoutFetcher,
};
pub use seismo::{
    acoustic_bolide_arrival_window_secs, score_miniseed_shockwave, FdsnEvent, FdsnSeismoConnector,
    SeismoReport, WaveformShockwaveSummary,
};
pub use space_weather::{
    assess_space_weather, resolve_nordic_station, GroundMagnetometerSummary, PlanetaryKpSample,
    SolarWindMagSample, SolarWindPlasmaSample, SpaceWeatherAlertLevel, SpaceWeatherConnector,
    SpaceWeatherReport,
};
pub use tess::{parse_lightcurve_csv, MastTessConnector, TessLightCurveProduct, TicTarget};

/// Generic ingestion source trait so astronomy streams (Fink, TESS, DESI, MPC)
/// and future non-astronomy feeds (SDR, seismic, satellite telemetry) plug into
/// the exact same Layer 1 pipeline.
#[async_trait]
pub trait IngestSource: Send + Sync {
    fn name(&self) -> &str;
    fn domain(&self) -> DomainTag;
    async fn fetch_candidates(&self, limit: usize) -> Result<Vec<CandidatePacket>>;
}
