//! Onboard CASTOR Astronomer Chat engine (Phase 6 Slice H3 + Astro-only ACP Session History).
//!
//! - **Primary (`AgyAcp`):** Auto-detects `agy` (`$PATH` or `~/.local/bin/agy`) and speaks
//!   standard Agent Client Protocol (ACP v1) over stdio (`agy acp --disable-telemetry`),
//!   piggybacking on the user's Antigravity subscription and full 16-tool `apex-astro` MCP.
//!   Supports native `session/load` to replay & resume previous Astro-only HUD sessions
//!   tracked in `<data_dir>/hud_sessions.json` (never mixing in coding sessions).
//! - **Fallback (`GeminiApi`):** Calls `generativelanguage.googleapis.com` directly using
//!   `GEMINI_API_KEY` or `GOOGLE_API_KEY` with the live `HudPublicState` telemetry injected.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::{Child, ChildStdin, Command};
use tokio::sync::mpsc;

use crate::state::HudSnapshot;

const MAX_SAVED_SESSIONS: usize = 50;

/// Chat backend selector inside the CASTOR Comms drawer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChatBackend {
    #[default]
    AgyAcp,
    GeminiApi,
}

impl ChatBackend {
    pub fn label(&self) -> &'static str {
        match self {
            Self::AgyAcp => "AGY ACP",
            Self::GeminiApi => "Gemini API",
        }
    }
}

/// Single chat message rendered in the CASTOR Comms drawer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String, // "user" | "assistant" | "system"
    pub text: String,
    pub timestamp_utc: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
}

/// Astro-HUD-only saved ACP session entry stored in `<data_dir>/hud_sessions.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HudChatSessionMeta {
    pub session_id: String,
    pub title: String,
    pub updated_at_utc: String,
    pub preview: String,
}

/// Pending ACP tool permission prompt awaiting one-click Allow/Deny in the HUD chat drawer.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PendingPermission {
    pub tool_name: String,
    pub detail: String,
}

/// Commands dispatched from the GUI to the background chat worker.
#[derive(Debug, Clone)]
pub enum ChatCommand {
    SendPrompt { text: String, backend: ChatBackend },
    ResolvePermission { allow: bool },
    LoadSession { session_id: String },
    DeleteSessionEntry { session_id: String },
    CancelTurn,
    ResetSession,
    Shutdown,
}

/// Locate the `agy` CLI binary on `$PATH` or `~/.local/bin/agy`.
pub fn detect_agy_binary() -> Option<PathBuf> {
    if let Ok(path_var) = std::env::var("PATH") {
        for dir in std::env::split_paths(&path_var) {
            for candidate in ["agy", "agy.exe"] {
                let full = dir.join(candidate);
                if full.is_file() {
                    return Some(full);
                }
            }
        }
    }
    if let Some(home) = dirs_next::home_dir() {
        let local = home.join(".local/bin/agy");
        if local.is_file() {
            return Some(local);
        }
    }
    None
}

/// Detect whether `GEMINI_API_KEY` or `GOOGLE_API_KEY` is configured in the environment.
pub fn detect_gemini_api_key() -> Option<String> {
    std::env::var("GEMINI_API_KEY")
        .ok()
        .or_else(|| std::env::var("GOOGLE_API_KEY").ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

/// Load Astro-HUD-only session index from `<data_dir>/hud_sessions.json`.
pub fn load_session_index(data_dir: &Path) -> Vec<HudChatSessionMeta> {
    let path = data_dir.join("hud_sessions.json");
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

/// Atomically persist Astro-HUD-only session index to `<data_dir>/hud_sessions.json`.
pub fn save_session_index(data_dir: &Path, sessions: &[HudChatSessionMeta]) {
    let path = data_dir.join("hud_sessions.json");
    let tmp = data_dir.join("hud_sessions.json.tmp");
    if let Ok(json_str) = serde_json::to_string_pretty(sessions) {
        if std::fs::write(&tmp, json_str).is_ok() {
            let _ = std::fs::rename(&tmp, &path);
        }
    }
}

/// Upsert a session entry into the index, moving it to the top (most recent first).
pub fn upsert_session_meta(
    sessions: &mut Vec<HudChatSessionMeta>,
    session_id: &str,
    title: Option<&str>,
    preview: Option<&str>,
) {
    let now = Utc::now().format("%Y-%m-%d %H:%M UTC").to_string();
    let existing = sessions
        .iter()
        .position(|s| s.session_id == session_id)
        .map(|idx| sessions.remove(idx));

    let prev_title = existing
        .as_ref()
        .map(|e| e.title.clone())
        .unwrap_or_else(|| "Astro Session".into());
    let prev_preview = existing.map(|e| e.preview).unwrap_or_default();

    let final_title = title
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .map(str::to_string)
        .unwrap_or(prev_title);
    let final_preview = preview
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .map(|p| truncate_chars(p, 72))
        .unwrap_or(prev_preview);

    sessions.insert(
        0,
        HudChatSessionMeta {
            session_id: session_id.to_string(),
            title: truncate_chars(&final_title, 56),
            updated_at_utc: now,
            preview: final_preview,
        },
    );
    sessions.truncate(MAX_SAVED_SESSIONS);
}

/// Strip the internal `[System context for CASTOR onboard astronomer ...]\n\nUser: ` wrapper
/// when replaying a saved session via ACP `session/load`.
pub fn strip_hud_system_prefix(text: &str) -> String {
    if text.starts_with("[System context for CASTOR onboard astronomer inside astro-hud") {
        if let Some((_, rest)) = text.split_once("\n\nUser: ") {
            return rest.to_string();
        }
    }
    text.to_string()
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let clean: String = s.split_whitespace().collect::<Vec<_>>().join(" ");
    if clean.chars().count() <= max_chars {
        clean
    } else {
        let mut out: String = clean.chars().take(max_chars.saturating_sub(3)).collect();
        out.push_str("...");
        out
    }
}

/// Parse a single ACP JSON-RPC notification or server-request line.
///
/// NOTE: JSON-RPC 2.0 `id` may be either an integer (e.g. our client requests `1, 2, 3`)
/// OR a string (e.g. `agy acp` server requests like `session/request_permission` with `"id": "1"`).
pub fn parse_acp_notification_line(line: &str) -> AcpLineEvent {
    let Ok(val) = serde_json::from_str::<Value>(line) else {
        return AcpLineEvent::Ignored;
    };
    if let Some(raw_id) = val.get("id") {
        if !raw_id.is_null() {
            if val.get("method").and_then(Value::as_str) == Some("session/request_permission") {
                let tc = &val["params"]["toolCall"];
                let tool_name = tc["title"]
                    .as_str()
                    .or_else(|| tc["name"].as_str())
                    .unwrap_or("tool")
                    .to_string();
                let server_name = tc["args"]["ServerName"]
                    .as_str()
                    .or_else(|| tc["rawInput"]["ServerName"].as_str())
                    .map(str::to_string);
                let detail = tc["args"]["CommandLine"]
                    .as_str()
                    .or_else(|| tc["rawInput"]["CommandLine"].as_str())
                    .or_else(|| tc["args"]["Path"].as_str())
                    .or_else(|| tc["title"].as_str())
                    .unwrap_or(&tool_name)
                    .to_string();
                let allow_option_id = val["params"]["options"]
                    .as_array()
                    .and_then(|opts| {
                        opts.iter().find_map(|o| {
                            let kind = o["kind"].as_str().unwrap_or("");
                            if kind == "allow_once" || kind == "allow_always" {
                                o["optionId"].as_str().map(str::to_string)
                            } else {
                                None
                            }
                        })
                    })
                    .unwrap_or_else(|| "allow".to_string());
                let reject_option_id = val["params"]["options"].as_array().and_then(|opts| {
                    opts.iter().find_map(|o| {
                        let kind = o["kind"].as_str().unwrap_or("");
                        if kind == "reject_once" || kind == "reject_always" {
                            o["optionId"].as_str().map(str::to_string)
                        } else {
                            None
                        }
                    })
                });
                return AcpLineEvent::PermissionRequest {
                    id: raw_id.clone(),
                    tool_name,
                    detail,
                    server_name,
                    allow_option_id,
                    reject_option_id,
                };
            }
            if let Some(num_id) = raw_id.as_u64() {
                return AcpLineEvent::Response {
                    id: num_id,
                    payload: val,
                };
            }
        }
    }
    if val.get("method").and_then(Value::as_str) == Some("session/update") {
        let upd = &val["params"]["update"];
        let kind = upd["sessionUpdate"].as_str().unwrap_or("");
        match kind {
            "agent_message_chunk" => {
                if let Some(txt) = upd["content"]["text"].as_str() {
                    return AcpLineEvent::TextChunk(txt.to_string());
                }
            }
            "user_message_chunk" => {
                if let Some(txt) = upd["content"]["text"].as_str() {
                    return AcpLineEvent::UserChunk(txt.to_string());
                }
            }
            "session_info_update" => {
                if let Some(title) = upd["title"].as_str() {
                    let trimmed = title.trim();
                    if !trimmed.is_empty() {
                        return AcpLineEvent::SessionTitle(trimmed.to_string());
                    }
                }
            }
            "tool_call" | "tool_call_update" => {
                let title = upd["title"]
                    .as_str()
                    .or_else(|| upd["name"].as_str())
                    .unwrap_or("tool");
                let status = upd["status"].as_str().unwrap_or("running");
                return AcpLineEvent::ToolActivity {
                    title: title.to_string(),
                    status: status.to_string(),
                };
            }
            _ => {}
        }
    }
    AcpLineEvent::Ignored
}

#[derive(Debug, Clone, PartialEq)]
pub enum AcpLineEvent {
    TextChunk(String),
    UserChunk(String),
    SessionTitle(String),
    ToolActivity {
        title: String,
        status: String,
    },
    PermissionRequest {
        id: Value,
        tool_name: String,
        detail: String,
        server_name: Option<String>,
        allow_option_id: String,
        reject_option_id: Option<String>,
    },
    Response {
        id: u64,
        payload: Value,
    },
    Ignored,
}

struct LiveAcpSession {
    child: Child,
    stdin: ChildStdin,
    stdout_lines: tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    session_id: String,
    next_id: u64,
    first_turn_sent: bool,
}

impl LiveAcpSession {
    async fn spawn_initialized(
        agy_bin: &Path,
    ) -> Result<(
        Child,
        ChildStdin,
        tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    )> {
        let mut child = Command::new(agy_bin)
            .arg("acp")
            .arg("--disable-telemetry")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("failed spawning '{} acp'", agy_bin.display()))?;

        let mut stdin = child.stdin.take().context("missing agy acp stdin")?;
        let stdout = child.stdout.take().context("missing agy acp stdout")?;
        let mut stdout_lines = BufReader::new(stdout).lines();

        let init_req = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": 1,
                "clientCapabilities": {},
                "clientInfo": { "name": "astro-hud", "version": env!("CARGO_PKG_VERSION") }
            }
        });
        write_json_line(&mut stdin, &init_req).await?;
        wait_for_response(&mut stdout_lines, 1).await?;

        Ok((child, stdin, stdout_lines))
    }

    async fn spawn_new(agy_bin: &Path, cwd: &Path) -> Result<Self> {
        let (child, mut stdin, mut stdout_lines) = Self::spawn_initialized(agy_bin).await?;

        let new_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/new",
            "params": {
                "cwd": cwd.display().to_string(),
                "mcpServers": []
            }
        });
        write_json_line(&mut stdin, &new_req).await?;
        let new_resp = wait_for_response(&mut stdout_lines, 2).await?;
        let session_id = new_resp["result"]["sessionId"]
            .as_str()
            .context("agy acp session/new missing sessionId")?
            .to_string();

        Ok(Self {
            child,
            stdin,
            stdout_lines,
            session_id,
            next_id: 3,
            first_turn_sent: false,
        })
    }

    /// Spawn `agy acp` and call ACP `session/load` on an existing Astro session ID,
    /// replaying all user + assistant turns and resuming the live conversation.
    async fn spawn_load(
        agy_bin: &Path,
        cwd: &Path,
        session_id: &str,
    ) -> Result<(Self, Vec<ChatMessage>, Option<String>)> {
        let (child, mut stdin, mut stdout_lines) = Self::spawn_initialized(agy_bin).await?;

        let load_req = json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session/load",
            "params": {
                "sessionId": session_id,
                "cwd": cwd.display().to_string(),
                "mcpServers": []
            }
        });
        write_json_line(&mut stdin, &load_req).await?;

        let mut replayed: Vec<ChatMessage> = Vec::new();
        let mut title: Option<String> = None;

        while let Some(line) = stdout_lines.next_line().await? {
            if line.trim().is_empty() {
                continue;
            }
            match parse_acp_notification_line(&line) {
                AcpLineEvent::UserChunk(chunk) => {
                    let clean = strip_hud_system_prefix(&chunk);
                    if let Some(last) = replayed.last_mut() {
                        if last.role == "user" {
                            last.text.push_str(&clean);
                            continue;
                        }
                    }
                    replayed.push(ChatMessage {
                        role: "user".into(),
                        text: clean,
                        timestamp_utc: "history".into(),
                        backend: None,
                    });
                }
                AcpLineEvent::TextChunk(chunk) => {
                    if let Some(last) = replayed.last_mut() {
                        if last.role == "assistant" {
                            last.text.push_str(&chunk);
                            continue;
                        }
                    }
                    replayed.push(ChatMessage {
                        role: "assistant".into(),
                        text: chunk,
                        timestamp_utc: "history".into(),
                        backend: Some("AGY ACP".into()),
                    });
                }
                AcpLineEvent::SessionTitle(t) => {
                    title = Some(t);
                }
                AcpLineEvent::Response { id: 2, payload } => {
                    if let Some(err) = payload.get("error") {
                        anyhow::bail!("agy acp session/load failed: {err}");
                    }
                    break;
                }
                _ => {}
            }
        }

        let sess = Self {
            child,
            stdin,
            stdout_lines,
            session_id: session_id.to_string(),
            next_id: 3,
            first_turn_sent: true,
        };
        Ok((sess, replayed, title))
    }

    async fn send_prompt_streaming(
        &mut self,
        prompt_text: &str,
        bridge_port: u16,
        data_dir: &Path,
        snapshot: &Arc<Mutex<HudSnapshot>>,
        chat_rx: &mut mpsc::Receiver<ChatCommand>,
    ) -> Result<TurnOutcome> {
        let req_id = self.next_id;
        self.next_id += 1;

        let full_prompt = if !self.first_turn_sent {
            self.first_turn_sent = true;
            format!(
                "[System context for CASTOR onboard astronomer inside astro-hud on 127.0.0.1:{bridge_port}: \
                 You are assisting the user directly inside the ApexAstro-RS Mission HUD side panel. \
                 Keep answers concise, nerdy, and scannable (prefer crisp bullet lists or compact 2-3 column tables). \
                 Prefer the `apex-astro`, `cerebro-cortex`, `prefrontal` MCP tools and `read_file` rather than shell `run_command` \
                 unless explicitly asked. You can call `astro_hud_control` on port {bridge_port} to pin sky plates, switch tabs, or post HUD banners live.]\n\nUser: {prompt_text}"
            )
        } else {
            prompt_text.to_string()
        };

        let req = json!({
            "jsonrpc": "2.0",
            "id": req_id,
            "method": "session/prompt",
            "params": {
                "sessionId": self.session_id,
                "prompt": [{ "type": "text", "text": full_prompt }]
            }
        });
        write_json_line(&mut self.stdin, &req).await?;

        // Push an empty streaming assistant bubble that we append chunks into
        {
            let mut g = snapshot.lock().unwrap();
            g.chat_messages.push(ChatMessage {
                role: "assistant".into(),
                text: String::new(),
                timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
                backend: Some("AGY ACP".into()),
            });
        }

        loop {
            tokio::select! {
                line_res = self.stdout_lines.next_line() => {
                    let Some(line) = line_res? else {
                        break;
                    };
                    if line.trim().is_empty() {
                        continue;
                    }
                    match parse_acp_notification_line(&line) {
                        AcpLineEvent::TextChunk(chunk) => {
                            let mut g = snapshot.lock().unwrap();
                            g.chat_status = Some("Streaming CASTOR reply...".into());
                            if let Some(last) = g.chat_messages.last_mut() {
                                if last.role == "assistant" {
                                    last.text.push_str(&chunk);
                                }
                            }
                        }
                        AcpLineEvent::SessionTitle(new_title) => {
                            let sessions_to_save = {
                                let mut g = snapshot.lock().unwrap();
                                upsert_session_meta(
                                    &mut g.chat_sessions,
                                    &self.session_id,
                                    Some(&new_title),
                                    None,
                                );
                                g.chat_sessions.clone()
                            };
                            save_session_index(data_dir, &sessions_to_save);
                        }
                        AcpLineEvent::ToolActivity { title, status } => {
                            let mut g = snapshot.lock().unwrap();
                            let short = if title.len() > 44 {
                                format!("{}...", &title[..44])
                            } else {
                                title
                            };
                            g.chat_status = Some(format!("ACP [{status}]: {short}"));
                        }
                        AcpLineEvent::PermissionRequest {
                            id,
                            tool_name,
                            detail,
                            server_name,
                            allow_option_id,
                            reject_option_id,
                        } => {
                            let lower_name = tool_name.to_ascii_lowercase();
                            let lower_srv = server_name
                                .as_deref()
                                .unwrap_or("")
                                .to_ascii_lowercase();
                            // Auto-approve apex-astro, cerebro-cortex, prefrontal, and read/search tools
                            let safe = lower_srv == "apex-astro"
                                || lower_srv == "prefrontal"
                                || lower_srv == "cerebro-cortex"
                                || lower_name.contains("astro")
                                || lower_name.contains("read")
                                || lower_name.contains("search")
                                || lower_name.contains("prefrontal");
                            let allow_this = if safe {
                                true
                            } else {
                                // Surface an interactive inline Allow/Deny card right in the HUD chat!
                                {
                                    let mut g = snapshot.lock().unwrap();
                                    g.pending_permission = Some(PendingPermission {
                                        tool_name: tool_name.clone(),
                                        detail: detail.clone(),
                                    });
                                    g.chat_status =
                                        Some(format!("Approval needed: {tool_name}"));
                                }
                                let decision = loop {
                                    match chat_rx.recv().await {
                                        Some(ChatCommand::ResolvePermission { allow }) => {
                                            break Ok(allow);
                                        }
                                        Some(ChatCommand::CancelTurn) => {
                                            break Err(TurnOutcome::Cancelled);
                                        }
                                        Some(ChatCommand::ResetSession) => {
                                            break Err(TurnOutcome::ResetRequested);
                                        }
                                        Some(ChatCommand::Shutdown) | None => {
                                            break Err(TurnOutcome::ShutdownRequested);
                                        }
                                        Some(ChatCommand::SendPrompt { .. })
                                        | Some(ChatCommand::LoadSession { .. })
                                        | Some(ChatCommand::DeleteSessionEntry { .. }) => {}
                                    }
                                };
                                {
                                    let mut g = snapshot.lock().unwrap();
                                    g.pending_permission = None;
                                }
                                match decision {
                                    Ok(allow) => allow,
                                    Err(outcome) => {
                                        if matches!(outcome, TurnOutcome::Cancelled) {
                                            self.cancel().await;
                                        }
                                        return Ok(outcome);
                                    }
                                }
                            };

                            let resp = if allow_this {
                                {
                                    let mut g = snapshot.lock().unwrap();
                                    g.chat_status = Some(format!("Running {tool_name}..."));
                                }
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "outcome": {
                                            "outcome": "selected",
                                            "optionId": allow_option_id
                                        }
                                    }
                                })
                            } else if let Some(rej) = reject_option_id {
                                {
                                    let mut g = snapshot.lock().unwrap();
                                    g.chat_status = Some(format!("Denied {tool_name}"));
                                }
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "outcome": {
                                            "outcome": "selected",
                                            "optionId": rej
                                        }
                                    }
                                })
                            } else {
                                json!({
                                    "jsonrpc": "2.0",
                                    "id": id,
                                    "result": {
                                        "outcome": { "outcome": "cancelled" }
                                    }
                                })
                            };
                            write_json_line(&mut self.stdin, &resp).await?;
                        }
                        AcpLineEvent::Response { id, payload } if id == req_id => {
                            if let Some(err) = payload.get("error") {
                                anyhow::bail!("agy acp error: {err}");
                            }
                            let stop_reason = payload["result"]["stopReason"]
                                .as_str()
                                .unwrap_or("end_turn");
                            let mut g = snapshot.lock().unwrap();
                            if let Some(last) = g.chat_messages.last_mut() {
                                if last.role == "assistant" && last.text.trim().is_empty() {
                                    last.text = format!(
                                        "*Turn ended (`{stop_reason}`) without text output — send a follow-up or click Allow on tool prompts.*"
                                    );
                                }
                            }
                            break;
                        }
                        _ => {}
                    }
                }
                maybe_cmd = chat_rx.recv() => {
                    match maybe_cmd {
                        Some(ChatCommand::CancelTurn) => {
                            self.cancel().await;
                            let mut g = snapshot.lock().unwrap();
                            g.pending_permission = None;
                            g.chat_status = Some("Cancelling turn...".into());
                            return Ok(TurnOutcome::Cancelled);
                        }
                        Some(ChatCommand::ResetSession) => {
                            snapshot.lock().unwrap().pending_permission = None;
                            return Ok(TurnOutcome::ResetRequested);
                        }
                        Some(ChatCommand::Shutdown) | None => {
                            snapshot.lock().unwrap().pending_permission = None;
                            return Ok(TurnOutcome::ShutdownRequested);
                        }
                        Some(ChatCommand::SendPrompt { .. })
                        | Some(ChatCommand::ResolvePermission { .. })
                        | Some(ChatCommand::LoadSession { .. })
                        | Some(ChatCommand::DeleteSessionEntry { .. }) => {
                            // Ignore overlapping commands while busy
                        }
                    }
                }
            }
        }
        Ok(TurnOutcome::Completed)
    }

    async fn cancel(&mut self) {
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "session/cancel",
            "params": { "sessionId": self.session_id }
        });
        let _ = write_json_line(&mut self.stdin, &notif).await;
    }

    async fn terminate(&mut self) {
        let _ = self.child.kill().await;
    }
}

enum TurnOutcome {
    Completed,
    Cancelled,
    ResetRequested,
    ShutdownRequested,
}

async fn write_json_line(stdin: &mut ChildStdin, val: &Value) -> Result<()> {
    let mut line = serde_json::to_string(val)?;
    line.push('\n');
    stdin.write_all(line.as_bytes()).await?;
    stdin.flush().await?;
    Ok(())
}

async fn wait_for_response(
    lines: &mut tokio::io::Lines<BufReader<tokio::process::ChildStdout>>,
    expected_id: u64,
) -> Result<Value> {
    while let Some(line) = lines.next_line().await? {
        if line.trim().is_empty() {
            continue;
        }
        if let Ok(val) = serde_json::from_str::<Value>(&line) {
            if val.get("id").and_then(Value::as_u64) == Some(expected_id) {
                if let Some(err) = val.get("error") {
                    anyhow::bail!("ACP request {expected_id} failed: {err}");
                }
                return Ok(val);
            }
        }
    }
    anyhow::bail!("agy acp closed stdout before answering request {expected_id}")
}

/// Spawn the background CASTOR Astronomer chat worker supporting `AGY ACP` (with Astro-only
/// session history & `session/load` resume) and `Gemini API` fallback.
pub fn spawn_chat_worker(
    data_dir: PathBuf,
    workspace_dir: PathBuf,
    bridge_port: u16,
    snapshot: Arc<Mutex<HudSnapshot>>,
    mut chat_rx: mpsc::Receiver<ChatCommand>,
) {
    let agy_bin = detect_agy_binary();
    let has_gemini_key = detect_gemini_api_key().is_some();
    let saved_sessions = load_session_index(&data_dir);

    {
        let mut g = snapshot.lock().unwrap();
        g.agy_available = agy_bin.is_some();
        g.gemini_key_available = has_gemini_key;
        g.chat_sessions = saved_sessions;
        if agy_bin.is_none() && has_gemini_key {
            g.chat_backend = ChatBackend::GeminiApi;
        }
        let intro = if let Some(bin) = &agy_bin {
            format!(
                "CASTOR onboard astronomer ready via AGY ACP ({}). Uses your Antigravity subscription + all 16 apex-astro MCP tools. Use Hist to resume past Astro sessions.",
                bin.display()
            )
        } else if has_gemini_key {
            "CASTOR onboard astronomer ready via Gemini API fallback (GEMINI_API_KEY detected). Install `agy` to unlock full ACP + MCP tools.".into()
        } else {
            "No `agy` CLI or GEMINI_API_KEY found yet. Install Antigravity CLI (`agy`) for subscription ACP chat, or set GEMINI_API_KEY for API fallback.".into()
        };
        g.chat_messages.push(ChatMessage {
            role: "system".into(),
            text: intro,
            timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
            backend: None,
        });
    }

    tokio::spawn(async move {
        let mut acp_session: Option<LiveAcpSession> = None;
        let http = reqwest::Client::builder()
            .timeout(std::time::Duration::from_secs(60))
            .build()
            .expect("chat reqwest client");

        while let Some(cmd) = chat_rx.recv().await {
            match cmd {
                ChatCommand::Shutdown => {
                    if let Some(mut s) = acp_session.take() {
                        s.terminate().await;
                    }
                    break;
                }
                ChatCommand::ResolvePermission { .. } => {
                    snapshot.lock().unwrap().pending_permission = None;
                }
                ChatCommand::CancelTurn => {
                    if let Some(s) = acp_session.as_mut() {
                        s.cancel().await;
                    }
                    let mut g = snapshot.lock().unwrap();
                    g.chat_busy = false;
                    g.chat_status = Some("Turn cancelled".into());
                }
                ChatCommand::DeleteSessionEntry { session_id } => {
                    let sessions_to_save = {
                        let mut g = snapshot.lock().unwrap();
                        g.chat_sessions.retain(|s| s.session_id != session_id);
                        g.chat_sessions.clone()
                    };
                    save_session_index(&data_dir, &sessions_to_save);
                }
                ChatCommand::LoadSession { session_id } => {
                    let Some(bin) = &agy_bin else {
                        push_assistant_error(
                            &snapshot,
                            "AGY CLI (`agy`) is required to resume saved ACP sessions.",
                        );
                        continue;
                    };
                    if let Some(mut old) = acp_session.take() {
                        old.terminate().await;
                    }
                    {
                        let mut g = snapshot.lock().unwrap();
                        g.chat_busy = true;
                        g.chat_backend = ChatBackend::AgyAcp;
                        g.chat_status = Some("Loading saved Astro session via ACP...".into());
                    }
                    match LiveAcpSession::spawn_load(bin, &workspace_dir, &session_id).await {
                        Ok((sess, replayed, title)) => {
                            let sessions_to_save = {
                                let mut g = snapshot.lock().unwrap();
                                g.active_session_id = Some(sess.session_id.clone());
                                g.chat_messages = replayed;
                                let preview = g
                                    .chat_messages
                                    .iter()
                                    .rev()
                                    .find(|m| m.role == "user")
                                    .map(|m| m.text.clone());
                                upsert_session_meta(
                                    &mut g.chat_sessions,
                                    &sess.session_id,
                                    title.as_deref(),
                                    preview.as_deref(),
                                );
                                g.chat_busy = false;
                                g.chat_status = None;
                                g.chat_sessions.clone()
                            };
                            save_session_index(&data_dir, &sessions_to_save);
                            acp_session = Some(sess);
                        }
                        Err(e) => {
                            push_assistant_error(
                                &snapshot,
                                &format!("Could not resume session {session_id}: {e}"),
                            );
                        }
                    }
                }
                ChatCommand::ResetSession => {
                    if let Some(mut s) = acp_session.take() {
                        s.terminate().await;
                    }
                    let mut g = snapshot.lock().unwrap();
                    g.active_session_id = None;
                    g.chat_messages.clear();
                    g.chat_messages.push(ChatMessage {
                        role: "system".into(),
                        text: "Started fresh CASTOR astronomer session.".into(),
                        timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
                        backend: None,
                    });
                    g.chat_busy = false;
                    g.chat_status = None;
                }
                ChatCommand::SendPrompt { text, backend } => {
                    let trimmed = text.trim().to_string();
                    if trimmed.is_empty() {
                        continue;
                    }
                    {
                        let mut g = snapshot.lock().unwrap();
                        g.chat_busy = true;
                        g.chat_status = Some(format!("Thinking via {}...", backend.label()));
                        g.chat_messages.push(ChatMessage {
                            role: "user".into(),
                            text: trimmed.clone(),
                            timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
                            backend: None,
                        });
                    }

                    match backend {
                        ChatBackend::AgyAcp => {
                            let Some(bin) = &agy_bin else {
                                push_assistant_error(
                                    &snapshot,
                                    "AGY CLI (`agy`) not found on PATH. Switch to 'Gemini API' or install `agy`.",
                                );
                                continue;
                            };
                            if acp_session.is_none() {
                                {
                                    let mut g = snapshot.lock().unwrap();
                                    g.chat_status = Some("Booting agy acp session...".into());
                                }
                                match LiveAcpSession::spawn_new(bin, &workspace_dir).await {
                                    Ok(s) => {
                                        let sessions_to_save = {
                                            let mut g = snapshot.lock().unwrap();
                                            g.active_session_id = Some(s.session_id.clone());
                                            upsert_session_meta(
                                                &mut g.chat_sessions,
                                                &s.session_id,
                                                Some(&truncate_chars(&trimmed, 48)),
                                                Some(&trimmed),
                                            );
                                            g.chat_sessions.clone()
                                        };
                                        save_session_index(&data_dir, &sessions_to_save);
                                        acp_session = Some(s);
                                    }
                                    Err(e) => {
                                        push_assistant_error(
                                            &snapshot,
                                            &format!("Could not start `agy acp`: {e}"),
                                        );
                                        continue;
                                    }
                                }
                            } else if let Some(s) = acp_session.as_ref() {
                                // Update preview & timestamp on ongoing session
                                let sessions_to_save = {
                                    let mut g = snapshot.lock().unwrap();
                                    upsert_session_meta(
                                        &mut g.chat_sessions,
                                        &s.session_id,
                                        None,
                                        Some(&trimmed),
                                    );
                                    g.chat_sessions.clone()
                                };
                                save_session_index(&data_dir, &sessions_to_save);
                            }

                            let res = acp_session
                                .as_mut()
                                .unwrap()
                                .send_prompt_streaming(
                                    &trimmed,
                                    bridge_port,
                                    &data_dir,
                                    &snapshot,
                                    &mut chat_rx,
                                )
                                .await;
                            match res {
                                Ok(TurnOutcome::Completed) => {
                                    let mut g = snapshot.lock().unwrap();
                                    g.chat_busy = false;
                                    g.chat_status = None;
                                }
                                Ok(TurnOutcome::Cancelled) => {
                                    if let Some(mut s) = acp_session.take() {
                                        s.terminate().await;
                                    }
                                    let mut g = snapshot.lock().unwrap();
                                    g.chat_busy = false;
                                    g.chat_status = Some("Turn cancelled".into());
                                }
                                Ok(TurnOutcome::ResetRequested) => {
                                    if let Some(mut s) = acp_session.take() {
                                        s.terminate().await;
                                    }
                                    let mut g = snapshot.lock().unwrap();
                                    g.active_session_id = None;
                                    g.chat_messages.clear();
                                    g.chat_messages.push(ChatMessage {
                                        role: "system".into(),
                                        text: "Started fresh CASTOR astronomer session.".into(),
                                        timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
                                        backend: None,
                                    });
                                    g.chat_busy = false;
                                    g.chat_status = None;
                                }
                                Ok(TurnOutcome::ShutdownRequested) => {
                                    if let Some(mut s) = acp_session.take() {
                                        s.terminate().await;
                                    }
                                    break;
                                }
                                Err(e) => {
                                    if let Some(mut s) = acp_session.take() {
                                        s.terminate().await;
                                    }
                                    push_assistant_error(
                                        &snapshot,
                                        &format!("ACP turn error: {e}"),
                                    );
                                }
                            }
                        }
                        ChatBackend::GeminiApi => {
                            let Some(api_key) = detect_gemini_api_key() else {
                                push_assistant_error(
                                    &snapshot,
                                    "GEMINI_API_KEY / GOOGLE_API_KEY is not set in environment. Switch to 'AGY ACP' or export GEMINI_API_KEY.",
                                );
                                continue;
                            };
                            let state_json = {
                                let g = snapshot.lock().unwrap();
                                serde_json::to_string_pretty(&g.to_public_state())
                                    .unwrap_or_default()
                            };
                            match call_gemini_rest(&http, &api_key, &trimmed, &state_json).await {
                                Ok(reply) => {
                                    let mut g = snapshot.lock().unwrap();
                                    g.chat_messages.push(ChatMessage {
                                        role: "assistant".into(),
                                        text: reply,
                                        timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
                                        backend: Some("Gemini API".into()),
                                    });
                                    g.chat_busy = false;
                                    g.chat_status = None;
                                }
                                Err(e) => {
                                    push_assistant_error(
                                        &snapshot,
                                        &format!("Gemini API error: {e}"),
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    });
}

fn push_assistant_error(snapshot: &Arc<Mutex<HudSnapshot>>, msg: &str) {
    let mut g = snapshot.lock().unwrap();
    g.chat_messages.push(ChatMessage {
        role: "system".into(),
        text: msg.to_string(),
        timestamp_utc: Utc::now().format("%H:%M:%S").to_string(),
        backend: None,
    });
    g.chat_busy = false;
    g.chat_status = None;
}

async fn call_gemini_rest(
    http: &reqwest::Client,
    api_key: &str,
    user_prompt: &str,
    live_state_json: &str,
) -> Result<String> {
    let url =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let body = json!({
        "systemInstruction": {
            "parts": [{
                "text": format!(
                    "You are CASTOR, the onboard astronomer assistant inside ApexAstro-RS Mission HUD. \
                     Be concise, accurate, and space-nerd friendly. Here is the live telemetry currently \
                     displayed in the HUD:\n```json\n{live_state_json}\n```"
                )
            }]
        },
        "contents": [{
            "role": "user",
            "parts": [{ "text": user_prompt }]
        }]
    });
    let resp = http
        .post(url)
        .header("x-goog-api-key", api_key)
        .json(&body)
        .send()
        .await?;
    let status = resp.status();
    let val: Value = resp.json().await?;
    if !status.is_success() {
        let msg = val["error"]["message"]
            .as_str()
            .unwrap_or("HTTP error from Gemini API");
        anyhow::bail!("HTTP {}: {msg}", status.as_u16());
    }
    let reply = val["candidates"][0]["content"]["parts"][0]["text"]
        .as_str()
        .unwrap_or("(empty response)")
        .to_string();
    Ok(reply)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_live_acp_agent_message_chunk_and_tool_updates() {
        let chunk_line = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"abc","update":{"sessionUpdate":"agent_message_chunk","content":{"type":"text","text":"CASTOR ACP ONLINE"}}}}"#;
        assert_eq!(
            parse_acp_notification_line(chunk_line),
            AcpLineEvent::TextChunk("CASTOR ACP ONLINE".to_string())
        );

        let user_line = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"abc","update":{"sessionUpdate":"user_message_chunk","content":{"type":"text","text":"Check NEOs"}}}}"#;
        assert_eq!(
            parse_acp_notification_line(user_line),
            AcpLineEvent::UserChunk("Check NEOs".to_string())
        );

        let title_line = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"abc","update":{"sessionUpdate":"session_info_update","title":"Sky Observations and Astronomical Events"}}}"#;
        assert_eq!(
            parse_acp_notification_line(title_line),
            AcpLineEvent::SessionTitle("Sky Observations and Astronomical Events".to_string())
        );

        let tool_line = r#"{"jsonrpc":"2.0","method":"session/update","params":{"sessionId":"abc","update":{"sessionUpdate":"tool_call","title":"MCP Tool astro_space_weather","status":"in_progress"}}}"#;
        assert_eq!(
            parse_acp_notification_line(tool_line),
            AcpLineEvent::ToolActivity {
                title: "MCP Tool astro_space_weather".to_string(),
                status: "in_progress".to_string(),
            }
        );

        let perm_line = r#"{"jsonrpc":"2.0","method":"session/request_permission","params":{"sessionId":"0b90b2ee","toolCall":{"sessionUpdate":"tool_call","name":"call_mcp_tool","args":{"ServerName":"apex-astro","ToolName":"astro_space_weather"},"title":"MCP Tool astro_space_weather"},"options":[{"optionId":"allow","name":"Allow","kind":"allow_once"},{"optionId":"deny","name":"Deny","kind":"reject_once"}]},"id":"1"}"#;
        assert_eq!(
            parse_acp_notification_line(perm_line),
            AcpLineEvent::PermissionRequest {
                id: Value::String("1".into()),
                tool_name: "MCP Tool astro_space_weather".into(),
                detail: "MCP Tool astro_space_weather".into(),
                server_name: Some("apex-astro".into()),
                allow_option_id: "allow".into(),
                reject_option_id: Some("deny".into()),
            }
        );
    }

    #[test]
    fn strips_hud_system_prefix_and_round_trips_session_index() {
        let wrapped = "[System context for CASTOR onboard astronomer inside astro-hud on 127.0.0.1:7420: foo]\n\nUser: hey fren, check NEOs";
        assert_eq!(strip_hud_system_prefix(wrapped), "hey fren, check NEOs");
        assert_eq!(
            strip_hud_system_prefix("plain follow-up"),
            "plain follow-up"
        );

        let mut list = Vec::new();
        upsert_session_meta(&mut list, "sess-1", Some("Initial Title"), Some("hello"));
        upsert_session_meta(&mut list, "sess-2", Some("NEO Hunt"), Some("A11LaYm"));
        upsert_session_meta(&mut list, "sess-1", Some("Updated Title"), None);
        assert_eq!(list.len(), 2);
        assert_eq!(list[0].session_id, "sess-1");
        assert_eq!(list[0].title, "Updated Title");
        assert_eq!(list[0].preview, "hello");
    }
}
