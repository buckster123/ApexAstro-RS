//! Bounded newline-delimited JSON-RPC transport over stdio.

use anyhow::Result;
use serde_json::Value;
use tokio::io::{
    stdin, stdout, AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader,
};

const MAX_FRAME_BYTES: u64 = 16 * 1024 * 1024;

pub enum Frame {
    Value(Value),
    Eof,
    ParseError(serde_json::Error),
    Oversized { bytes: u64 },
}

pub async fn read_frame<R: AsyncBufRead + Unpin>(reader: &mut R, max_bytes: u64) -> Result<Frame> {
    let mut line = String::new();
    let n = {
        let mut limited = reader.take(max_bytes);
        limited.read_line(&mut line).await? as u64
    };
    if n == 0 {
        return Ok(Frame::Eof);
    }
    if n >= max_bytes && !line.ends_with('\n') {
        let mut drained = n;
        loop {
            let buf = reader.fill_buf().await?;
            if buf.is_empty() {
                break;
            }
            if let Some(pos) = buf.iter().position(|&b| b == b'\n') {
                drained += (pos + 1) as u64;
                reader.consume(pos + 1);
                break;
            }
            let len = buf.len();
            drained += len as u64;
            reader.consume(len);
        }
        return Ok(Frame::Oversized { bytes: drained });
    }
    match serde_json::from_str(line.trim()) {
        Ok(v) => Ok(Frame::Value(v)),
        Err(e) => Ok(Frame::ParseError(e)),
    }
}

pub struct StdioTransport {
    reader: BufReader<tokio::io::Stdin>,
    writer: tokio::io::Stdout,
}

impl Default for StdioTransport {
    fn default() -> Self {
        Self::new()
    }
}

impl StdioTransport {
    pub fn new() -> Self {
        Self {
            reader: BufReader::new(stdin()),
            writer: stdout(),
        }
    }

    pub async fn read(&mut self) -> Result<Frame> {
        read_frame(&mut self.reader, MAX_FRAME_BYTES).await
    }

    pub async fn write(&mut self, value: &Value) -> Result<()> {
        let mut buf = serde_json::to_string(value)?;
        buf.push('\n');
        self.writer.write_all(buf.as_bytes()).await?;
        self.writer.flush().await?;
        Ok(())
    }
}
