//! `astro-sandbox` — Confined ephemeral Python analysis worker.
//!
//! Python (`astropy`, `lightkurve`, `astroquery`) is permitted **only** inside this crate
//! as a stateless, resource-capped subprocess with strict wall-clock timeouts, a scrubbed
//! environment, and honest diagnostics when the Python venv or packages are absent.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use astro_core::HonestDiagnostic;
use serde::{Deserialize, Serialize};
use tokio::process::Command;

pub mod templates;
pub use templates::{render_tess_pld_single_transit_script, TessPldRequest};

/// Maximum stdout/stderr bytes returned in an AUX response (protects LLM context budgets).
const MAX_OUTPUT_BYTES: usize = 16 * 1024;

/// Configuration for the confined Python sandbox runner.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxConfig {
    /// Path to Python interpreter (e.g. `~/.apex-astro/.venv/bin/python` or `python3`).
    pub python_bin: PathBuf,
    /// Hard wall-clock timeout per script execution (clamped to `[1, 120]` seconds).
    pub timeout_secs: u64,
    /// Optional read-only data directory exposed to the script via `ASTRO_DATA_DIR`.
    pub data_dir: Option<PathBuf>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        let data_dir = astro_core::tier::default_data_dir();
        let venv_py = data_dir.join(".venv/bin/python");
        let python_bin = if venv_py.exists() {
            venv_py
        } else {
            PathBuf::from("python3")
        };
        Self {
            python_bin,
            timeout_secs: 30,
            data_dir: Some(data_dir),
        }
    }
}

/// Structured output from an ephemeral sandbox run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxOutput {
    pub exit_code: i32,
    pub duration_ms: u64,
    pub stdout: String,
    pub stderr: String,
    pub truncated: bool,
}

/// Probe whether the configured Python runtime and key astronomy packages are installed.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SandboxHealth {
    pub python_bin: String,
    pub python_available: bool,
    pub astropy: bool,
    pub lightkurve: bool,
    pub astroquery: bool,
    pub numpy: bool,
}

pub async fn probe_sandbox(config: &SandboxConfig) -> SandboxHealth {
    let check_script = r#"
import json
mods = ["astropy", "lightkurve", "astroquery", "numpy"]
res = {}
for m in mods:
    try:
        __import__(m)
        res[m] = True
    except Exception:
        res[m] = False
print(json.dumps(res))
"#;
    let mut cfg = config.clone();
    cfg.timeout_secs = 10;
    match run_python_script(&cfg, check_script).await {
        Ok(out) if out.exit_code == 0 => {
            let parsed: serde_json::Value =
                serde_json::from_str(out.stdout.trim()).unwrap_or_default();
            SandboxHealth {
                python_bin: config.python_bin.display().to_string(),
                python_available: true,
                astropy: parsed["astropy"].as_bool().unwrap_or(false),
                lightkurve: parsed["lightkurve"].as_bool().unwrap_or(false),
                astroquery: parsed["astroquery"].as_bool().unwrap_or(false),
                numpy: parsed["numpy"].as_bool().unwrap_or(false),
            }
        }
        _ => SandboxHealth {
            python_bin: config.python_bin.display().to_string(),
            python_available: false,
            astropy: false,
            lightkurve: false,
            astroquery: false,
            numpy: false,
        },
    }
}

/// Execute an ephemeral Python script inside a scrubbed environment and temp workdir.
pub async fn run_python_script(
    config: &SandboxConfig,
    script: &str,
) -> Result<SandboxOutput, HonestDiagnostic> {
    let workdir = tempfile::tempdir().map_err(|e| HonestDiagnostic {
        upstream: "astro_sandbox".to_string(),
        http_status: None,
        root_cause: format!("failed creating ephemeral sandbox directory: {e}"),
        retry_after_secs: None,
        fallback_hint: Some("Check /tmp free disk space and permissions.".into()),
    })?;

    let script_path = workdir.path().join("analysis.py");
    std::fs::write(&script_path, script).map_err(|e| HonestDiagnostic {
        upstream: "astro_sandbox".to_string(),
        http_status: None,
        root_cause: format!("failed writing script into sandbox: {e}"),
        retry_after_secs: None,
        fallback_hint: None,
    })?;

    let mut cmd = Command::new(&config.python_bin);
    cmd.arg("-I") // Isolated mode: ignore user site-packages & PYTHON* env vars
        .arg(&script_path)
        .current_dir(workdir.path())
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .env_clear()
        .env("PATH", "/usr/local/bin:/usr/bin:/bin")
        .env("PYTHONDONTWRITEBYTECODE", "1")
        .env("PYTHONNOUSERSITE", "1")
        .kill_on_drop(true);

    if let Some(data_dir) = &config.data_dir {
        if let Ok(canon) = canonical_or_raw(data_dir) {
            cmd.env("ASTRO_DATA_DIR", canon);
        }
    }

    let started = Instant::now();
    let child = cmd.spawn().map_err(|e| HonestDiagnostic {
        upstream: "astro_sandbox".to_string(),
        http_status: None,
        root_cause: format!(
            "failed to spawn Python interpreter '{}': {e}",
            config.python_bin.display()
        ),
        retry_after_secs: None,
        fallback_hint: Some(
            "Install Python 3 or create ~/.apex-astro/.venv with: python3 -m venv ~/.apex-astro/.venv && ~/.apex-astro/.venv/bin/pip install astropy lightkurve astroquery"
                .into(),
        ),
    })?;

    let timeout = Duration::from_secs(config.timeout_secs.clamp(1, 120));
    let output = tokio::time::timeout(timeout, child.wait_with_output())
        .await
        .map_err(|_| HonestDiagnostic {
            upstream: "astro_sandbox".to_string(),
            http_status: None,
            root_cause: format!(
                "sandbox script exceeded wall-clock timeout of {}s and was terminated",
                timeout.as_secs()
            ),
            retry_after_secs: None,
            fallback_hint: Some(
                "Downsample the dataset or split the analysis into smaller chunks.".into(),
            ),
        })?
        .map_err(|e| HonestDiagnostic {
            upstream: "astro_sandbox".to_string(),
            http_status: None,
            root_cause: format!("error waiting for sandbox subprocess: {e}"),
            retry_after_secs: None,
            fallback_hint: None,
        })?;

    let (stdout, trunc_out) = truncate_utf8(&output.stdout, MAX_OUTPUT_BYTES);
    let (stderr, trunc_err) = truncate_utf8(&output.stderr, MAX_OUTPUT_BYTES);

    Ok(SandboxOutput {
        exit_code: output.status.code().unwrap_or(-1),
        duration_ms: started.elapsed().as_millis() as u64,
        stdout,
        stderr,
        truncated: trunc_out || trunc_err,
    })
}

fn canonical_or_raw(p: &Path) -> std::io::Result<PathBuf> {
    p.canonicalize().or_else(|_| Ok(p.to_path_buf()))
}

fn truncate_utf8(bytes: &[u8], cap: usize) -> (String, bool) {
    if bytes.len() <= cap {
        (String::from_utf8_lossy(bytes).into_owned(), false)
    } else {
        let mut s = String::from_utf8_lossy(&bytes[..cap]).into_owned();
        s.push_str("\n... [truncated to AUX token budget]");
        (s, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn runs_ephemeral_python_and_enforces_timeout() {
        let cfg = SandboxConfig {
            python_bin: PathBuf::from("python3"),
            timeout_secs: 5,
            data_dir: None,
        };
        let out = run_python_script(&cfg, "print(21 * 2)").await.unwrap();
        assert_eq!(out.exit_code, 0);
        assert_eq!(out.stdout.trim(), "42");

        let tight = SandboxConfig {
            python_bin: PathBuf::from("python3"),
            timeout_secs: 1,
            data_dir: None,
        };
        let err = run_python_script(&tight, "import time; time.sleep(5)")
            .await
            .unwrap_err();
        assert!(err.root_cause.contains("timeout"));
    }
}
