//! `astro-ingest` — SSRF-guarded async astronomical connectors and catalog crossmatchers.

pub mod client;
pub mod crossmatch;
pub mod desi;
pub mod fink;

use anyhow::Result;
use astro_core::{CandidatePacket, DomainTag};
use async_trait::async_trait;

pub use client::{AstroHttpClient, DEFAULT_ALLOWED_HOSTS};
pub use crossmatch::{crossmatch_all, CatalogMatch, CrossmatchReport, NoveltyVerdict};
pub use desi::DesiCutoutFetcher;
pub use fink::FinkTransientConnector;

/// Generic ingestion source trait so astronomy streams (Fink, TESS, DESI, MPC)
/// and future non-astronomy feeds (SDR, seismic, satellite telemetry) plug into
/// the exact same Layer 1 pipeline.
#[async_trait]
pub trait IngestSource: Send + Sync {
    fn name(&self) -> &str;
    fn domain(&self) -> DomainTag;
    async fn fetch_candidates(&self, limit: usize) -> Result<Vec<CandidatePacket>>;
}
