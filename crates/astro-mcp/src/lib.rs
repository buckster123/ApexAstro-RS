//! `astro-mcp` — Pure-Rust Agent-First (AUX) MCP-over-stdio server.
//!
//! Designed to work seamlessly with Antigravity CLI (including `server/discover`
//! fallback), Claude Code, and `ApexOS-RS` `plugins.toml`.

pub mod dispatch;
pub mod tools;
pub mod transport;

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use astro_core::HardwareTier;
use astro_ingest::AstroHttpClient;
use tracing::info;

use crate::transport::{Frame, StdioTransport};

/// Shared runtime context for the `astro-mcp` server.
#[derive(Debug, Clone)]
pub struct AstroMcpContext {
    pub data_dir: PathBuf,
    pub tier: HardwareTier,
    pub http: AstroHttpClient,
}

impl AstroMcpContext {
    pub fn from_env() -> Result<Self> {
        Ok(Self {
            data_dir: astro_core::tier::default_data_dir(),
            tier: HardwareTier::from_env(),
            http: AstroHttpClient::new(25)?,
        })
    }

    pub fn with_data_dir(data_dir: PathBuf) -> Result<Self> {
        Ok(Self {
            data_dir,
            tier: HardwareTier::from_env(),
            http: AstroHttpClient::new(25)?,
        })
    }

    pub fn db_path(&self) -> PathBuf {
        self.data_dir.join("candidates.db")
    }

    pub fn artifacts_dir(&self) -> PathBuf {
        self.data_dir.join("artifacts")
    }

    pub fn policies_dir(&self) -> PathBuf {
        self.data_dir.join("policies")
    }
}

/// Run the MCP server over stdio until stdin reaches EOF.
pub async fn serve_stdio(ctx: Arc<AstroMcpContext>) -> Result<()> {
    info!(
        data_dir = %ctx.data_dir.display(),
        tier = ctx.tier.as_str(),
        "astro-mcp starting on stdio"
    );

    let mut transport = StdioTransport::new();
    let mut initialized = false;

    loop {
        let msg = match transport.read().await {
            Err(e) => {
                tracing::error!("astro-mcp transport IO error: {e}");
                break;
            }
            Ok(Frame::Eof) => break,
            Ok(Frame::ParseError(e)) => {
                tracing::warn!("dropping malformed JSON-RPC frame: {e}");
                transport.write(&dispatch::parse_error()).await?;
                continue;
            }
            Ok(Frame::Oversized { bytes }) => {
                tracing::warn!("dropping oversized JSON-RPC frame ({bytes} bytes)");
                transport.write(&dispatch::parse_error()).await?;
                continue;
            }
            Ok(Frame::Value(v)) => v,
        };

        let is_notification = msg["id"].is_null()
            || msg["method"]
                .as_str()
                .map(|m| m.starts_with("notifications/"))
                .unwrap_or(false);
        if is_notification {
            continue;
        }

        let method = msg["method"].as_str().unwrap_or("");
        let resp = match method {
            "initialize" => {
                initialized = true;
                dispatch::handle_initialize(&msg)
            }
            "ping" => dispatch::handle_ping(&msg),
            _ if !initialized => dispatch::method_not_found(&msg),
            "tools/list" => dispatch::tools_list(&msg),
            "tools/call" => dispatch::dispatch_tool(msg, Arc::clone(&ctx)).await,
            _ => dispatch::method_not_found(&msg),
        };
        transport.write(&resp).await?;
    }

    info!("astro-mcp exiting");
    Ok(())
}
