//! Minimal loopback-only (`127.0.0.1`) HTTP/1.1 JSON control bridge for two-way Agent <-> HUD co-op.
//!
//! Endpoints:
//! - `GET /health`  -> `{"ok": true, "version": "...", "mode": "compact"|"console"}`
//! - `GET /state`   -> `HudPublicState` JSON
//! - `POST /command` -> accepts `HudControlCommand` JSON and forwards into `HudAction::ApplyCommand`

use std::net::SocketAddr;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use serde_json::json;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;

use crate::state::{HudAction, HudControlCommand, HudSnapshot};

const MAX_REQ_BYTES: usize = 64 * 1024;

/// Spawn the loopback-only HTTP control server on `127.0.0.1:<port>` and return the bound address.
pub async fn spawn_loopback_bridge(
    port: u16,
    snapshot: Arc<Mutex<HudSnapshot>>,
    action_tx: mpsc::Sender<HudAction>,
) -> Result<SocketAddr> {
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    let local_addr = listener.local_addr()?;
    tracing::info!(addr = %local_addr, "astro-hud loopback control bridge listening");

    tokio::spawn(async move {
        loop {
            match listener.accept().await {
                Ok((stream, _peer)) => {
                    let snap = Arc::clone(&snapshot);
                    let tx = action_tx.clone();
                    tokio::spawn(async move {
                        let _ = handle_connection(stream, snap, tx).await;
                    });
                }
                Err(e) => {
                    tracing::warn!(error = %e, "hud bridge accept error");
                    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                }
            }
        }
    });

    Ok(local_addr)
}

async fn handle_connection(
    mut stream: TcpStream,
    snapshot: Arc<Mutex<HudSnapshot>>,
    action_tx: mpsc::Sender<HudAction>,
) -> Result<()> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 2048];
    let mut header_end: Option<usize> = None;
    let mut content_length: usize = 0;

    loop {
        let n = stream.read(&mut tmp).await?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > MAX_REQ_BYTES {
            write_json_response(
                &mut stream,
                413,
                "Payload Too Large",
                &json!({ "ok": false, "error": "request exceeds 64 KiB limit" }),
            )
            .await?;
            return Ok(());
        }
        if header_end.is_none() {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                header_end = Some(pos + 4);
                let hdr_str = std::str::from_utf8(&buf[..pos]).unwrap_or("");
                for line in hdr_str.lines() {
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse::<usize>().unwrap_or(0);
                        }
                    }
                }
            }
        }
        if let Some(hend) = header_end {
            if buf.len() >= hend + content_length {
                break;
            }
        }
    }

    let Some(hend) = header_end else {
        return Ok(());
    };
    let head = std::str::from_utf8(&buf[..hend]).unwrap_or("");
    let first_line = head.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or(raw_path);
    let body = &buf[hend..buf.len().min(hend + content_length)];

    match (method, path) {
        ("GET", "/health") => {
            let mode = {
                let g = snapshot.lock().unwrap();
                if g.compact_mode {
                    "compact"
                } else {
                    "console"
                }
            };
            write_json_response(
                &mut stream,
                200,
                "OK",
                &json!({
                    "ok": true,
                    "service": "astro-hud",
                    "version": env!("CARGO_PKG_VERSION"),
                    "mode": mode,
                }),
            )
            .await?;
        }
        ("GET", "/state") => {
            let public_state = {
                let g = snapshot.lock().unwrap();
                g.to_public_state()
            };
            write_json_response(&mut stream, 200, "OK", &json!(public_state)).await?;
        }
        ("POST", "/command") => match serde_json::from_slice::<HudControlCommand>(body) {
            Ok(cmd) => {
                let op_echo = serde_json::to_value(&cmd).unwrap_or_default();
                let sent = action_tx.send(HudAction::ApplyCommand(cmd)).await.is_ok();
                if sent {
                    write_json_response(
                        &mut stream,
                        200,
                        "OK",
                        &json!({ "ok": true, "accepted": op_echo }),
                    )
                    .await?;
                } else {
                    write_json_response(
                        &mut stream,
                        503,
                        "Service Unavailable",
                        &json!({ "ok": false, "error": "HUD worker channel closed" }),
                    )
                    .await?;
                }
            }
            Err(e) => {
                write_json_response(
                    &mut stream,
                    400,
                    "Bad Request",
                    &json!({ "ok": false, "error": format!("invalid HudControlCommand JSON: {e}") }),
                )
                .await?;
            }
        },
        _ => {
            write_json_response(
                &mut stream,
                404,
                "Not Found",
                &json!({ "ok": false, "error": format!("unknown route {method} {path}") }),
            )
            .await?;
        }
    }

    Ok(())
}

async fn write_json_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    payload: &serde_json::Value,
) -> Result<()> {
    let body = serde_json::to_vec(payload)?;
    let resp = format!(
        "HTTP/1.1 {code} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(resp.as_bytes()).await?;
    stream.write_all(&body).await?;
    stream.flush().await?;
    Ok(())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|win| win == needle)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn loopback_bridge_serves_state_and_accepts_commands() {
        let snap = Arc::new(Mutex::new(HudSnapshot::default()));
        let (tx, mut rx) = mpsc::channel(16);
        let addr = spawn_loopback_bridge(0, Arc::clone(&snap), tx)
            .await
            .unwrap();

        // GET /state
        let mut s = TcpStream::connect(addr).await.unwrap();
        s.write_all(b"GET /state HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
            .await
            .unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).await.unwrap();
        assert!(out.contains("200 OK"));
        assert!(out.contains("\"nordic_station\":\"ABK\""));

        // POST /command
        let body = r#"{"op":"post_banner","level":"watch","message":"Aurora substorm!"}"#;
        let req = format!(
            "POST /command HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            body.len(),
            body
        );
        let mut s2 = TcpStream::connect(addr).await.unwrap();
        s2.write_all(req.as_bytes()).await.unwrap();
        let mut out2 = String::new();
        s2.read_to_string(&mut out2).await.unwrap();
        assert!(out2.contains("\"ok\":true"));

        let received = rx.recv().await.unwrap();
        assert!(matches!(
            received,
            HudAction::ApplyCommand(HudControlCommand::PostBanner { .. })
        ));
    }
}
