//! `astro-core` — Domain-agnostic scientific observation traits, astronomical primitives,
//! pure-Rust FITS I/O, VLM triplet PNG rendering, Agent-First UX (AUX) envelopes,
//! and a local SQLite candidate store.

pub mod aux;
pub mod colony;
pub mod digest;
pub mod fits;
pub mod miniseed;
pub mod primitives;
pub mod store;
pub mod tier;
pub mod traits;
pub mod triplet;

pub use aux::{AuxResponse, AuxStatus, HonestDiagnostic, NextAction};
pub use colony::{candidate_to_cerebro_memory, policy_to_cerebro_procedure, CerebroHandoffPayload};
pub use digest::{
    build_morning_digest, dedupe_latest_by_source, export_candidates_jsonl, DigestReport,
    DigestSection,
};
pub use primitives::{AnomalyScore, CandidatePacket, DomainTag, Epoch, SkyCoord};
pub use store::{CandidateFilter, CandidateStore};
pub use tier::HardwareTier;
pub use traits::{
    Image2D, ObservationTensor, SignalModality, Spectrogram, TimeSeries, TimeSeriesSignal,
};
pub use triplet::{
    render_cutout_png, render_triplet_png, render_waterfall_png, CutoutPngMetadata,
    TripletMetadata, TripletOptions,
};
