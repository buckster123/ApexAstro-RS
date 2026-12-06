use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Top-level outcome status of an Agent-First UX (AUX) response.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AuxStatus {
    Ok,
    Partial,
    Blocked,
    Error,
}

/// Actionable follow-up tool suggestion embedded in every AUX response.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NextAction {
    pub tool: String,
    pub arguments: Value,
    pub rationale: String,
}

impl NextAction {
    pub fn new(tool: impl Into<String>, arguments: Value, rationale: impl Into<String>) -> Self {
        Self {
            tool: tool.into(),
            arguments,
            rationale: rationale.into(),
        }
    }
}

/// Model-welfare-aligned honest blocker diagnostic (never generic "internal error" strings).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HonestDiagnostic {
    /// Upstream service, subsystem, or archive name (e.g. `simbad_tap`, `astro_sandbox`).
    pub upstream: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub http_status: Option<u16>,
    /// Exact root cause observed.
    pub root_cause: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub retry_after_secs: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub fallback_hint: Option<String>,
}

/// Deterministic, token-budgeted envelope returned by every `astro-mcp` tool
/// and every `apex-astro --json` command.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AuxResponse<T: Serialize> {
    pub status: AuxStatus,
    pub summary: String,
    pub data: T,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub diagnostics: Vec<HonestDiagnostic>,
    #[serde(default)]
    pub next_actions: Vec<NextAction>,
}

impl<T: Serialize> AuxResponse<T> {
    pub fn ok(summary: impl Into<String>, data: T, next_actions: Vec<NextAction>) -> Self {
        Self {
            status: AuxStatus::Ok,
            summary: summary.into(),
            data,
            diagnostics: Vec::new(),
            next_actions,
        }
    }

    pub fn partial(
        summary: impl Into<String>,
        data: T,
        diagnostics: Vec<HonestDiagnostic>,
        next_actions: Vec<NextAction>,
    ) -> Self {
        Self {
            status: AuxStatus::Partial,
            summary: summary.into(),
            data,
            diagnostics,
            next_actions,
        }
    }

    pub fn blocked(
        summary: impl Into<String>,
        data: T,
        diagnostic: HonestDiagnostic,
        next_actions: Vec<NextAction>,
    ) -> Self {
        Self {
            status: AuxStatus::Blocked,
            summary: summary.into(),
            data,
            diagnostics: vec![diagnostic],
            next_actions,
        }
    }
}
