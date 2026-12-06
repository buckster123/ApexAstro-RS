//! `astro-core` — Domain-agnostic scientific observation traits, astronomical primitives,
//! pure-Rust FITS I/O, VLM triplet PNG rendering, Agent-First UX (AUX) envelopes,
//! and a local SQLite candidate store.

pub mod aux;
pub mod fits;
pub mod primitives;
pub mod store;
pub mod tier;
pub mod traits;
pub mod triplet;

pub use aux::{AuxResponse, AuxStatus, HonestDiagnostic, NextAction};
pub use primitives::{AnomalyScore, CandidatePacket, DomainTag, Epoch, SkyCoord};
pub use store::{CandidateFilter, CandidateStore};
pub use tier::HardwareTier;
pub use traits::{Image2D, ObservationTensor, SignalModality, TimeSeries, TimeSeriesSignal};
pub use triplet::{render_triplet_png, TripletMetadata, TripletOptions};
