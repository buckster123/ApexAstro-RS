//! `astro-triage` — Layer 1 pure-Rust continuous anomaly triage engine.

pub mod benchmark;
pub mod embeddings;
pub mod onnx;
pub mod policy;
pub mod scoring;
pub mod waterfall;

pub use benchmark::{evaluate_policy, BenchmarkCaseOutcome, PolicyBenchmarkReport};
pub use embeddings::{
    cosine_distance, l2_normalize, CutoutAnomalyMiner, CutoutEmbedder, CutoutSample, MinedCutout,
    MorphologyEmbedder, MorphologyMetrics,
};
pub use onnx::{
    preprocess_image_nchw, resolve_cutout_embedder, EmbedderSelection, OnnxModelConfig,
};
pub use policy::{PolicyStore, TriagePolicy};
pub use scoring::{
    score_cutout_pair, score_difference_cutout, score_timeseries, CutoutTriageResult,
    SingleTransitDip, TimeSeriesTriageResult,
};
pub use waterfall::{score_waterfall, WaterfallTriageResult};
