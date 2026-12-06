use std::sync::Arc;

use anyhow::Result;
use astro_mcp::{serve_stdio, AstroMcpContext};

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let ctx = Arc::new(AstroMcpContext::from_env()?);
    serve_stdio(ctx).await
}
