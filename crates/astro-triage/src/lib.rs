//! `astro-triage` — Layer 1 pure-Rust continuous anomaly triage engine.

pub mod policy;
pub mod scoring;

pub use policy::{PolicyStore, TriagePolicy};
pub use scoring::{
    score_cutout_pair, score_timeseries, CutoutTriageResult, SingleTransitDip,
    TimeSeriesTriageResult,
};
