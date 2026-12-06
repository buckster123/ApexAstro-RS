//! Minimal pure-Rust FITS primary-HDU 2D image reader & writer (for tests/fixtures).
//!
//! Supports standard 2880-byte FITS header/data blocks with `BITPIX` in `{8, 16, 32, -32, -64}`,
//! `BSCALE`/`BZERO` physical value scaling, and `CRVAL1`/`CRVAL2` WCS coordinate extraction.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::primitives::SkyCoord;
use crate::traits::Image2D;

const FITS_BLOCK_SIZE: usize = 2880;
const FITS_CARD_SIZE: usize = 80;

/// Parsed primary HDU metadata from a FITS file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FitsHeader {
    pub bitpix: i32,
    pub naxis: usize,
    pub naxis1: usize,
    pub naxis2: usize,
    pub bscale: f64,
    pub bzero: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub center_coord: Option<SkyCoord>,
    pub keywords: HashMap<String, String>,
}

/// Parsed 2D FITS image plus its header metadata.
#[derive(Debug, Clone)]
pub struct FitsImage {
    pub header: FitsHeader,
    pub image: Image2D,
}

/// Parse a 2D primary-HDU FITS image from raw bytes.
pub fn parse_fits_2d(bytes: &[u8]) -> Result<FitsImage> {
    anyhow::ensure!(
        bytes.len() >= FITS_BLOCK_SIZE,
        "FITS payload too short ({} bytes < 2880)",
        bytes.len()
    );

    let mut keywords = HashMap::new();
    let mut header_end_block = None;

    for (block_idx, block) in bytes.chunks(FITS_BLOCK_SIZE).enumerate() {
        if block.len() < FITS_BLOCK_SIZE {
            break;
        }
        for card in block.chunks_exact(FITS_CARD_SIZE) {
            let card_str = std::str::from_utf8(card).unwrap_or("");
            let key = card_str[..8].trim();
            if key == "END" {
                header_end_block = Some(block_idx + 1);
                break;
            }
            if card_str.len() >= 10 && &card_str[8..10] == "= " {
                let raw_val = card_str[10..].split('/').next().unwrap_or("").trim();
                let clean_val = raw_val.trim_matches('\'').trim().to_string();
                if !key.is_empty() {
                    keywords.insert(key.to_string(), clean_val);
                }
            }
        }
        if header_end_block.is_some() {
            break;
        }
    }

    let data_offset =
        header_end_block.context("FITS header missing END keyword")? * FITS_BLOCK_SIZE;

    let bitpix: i32 = keywords
        .get("BITPIX")
        .context("FITS header missing BITPIX")?
        .parse()
        .context("invalid BITPIX")?;
    let naxis: usize = keywords
        .get("NAXIS")
        .context("FITS header missing NAXIS")?
        .parse()
        .context("invalid NAXIS")?;
    anyhow::ensure!(
        naxis >= 2,
        "Expected 2D FITS image (NAXIS >= 2), got NAXIS={naxis}"
    );

    let naxis1: usize = keywords
        .get("NAXIS1")
        .context("FITS header missing NAXIS1")?
        .parse()
        .context("invalid NAXIS1")?;
    let naxis2: usize = keywords
        .get("NAXIS2")
        .context("FITS header missing NAXIS2")?
        .parse()
        .context("invalid NAXIS2")?;

    let bscale: f64 = keywords
        .get("BSCALE")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    let bzero: f64 = keywords
        .get("BZERO")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.0);

    let center_coord = match (
        keywords.get("CRVAL1").and_then(|s| s.parse::<f64>().ok()),
        keywords.get("CRVAL2").and_then(|s| s.parse::<f64>().ok()),
    ) {
        (Some(ra), Some(dec)) => SkyCoord::new(ra, dec).ok(),
        _ => None,
    };

    let npixels = naxis1
        .checked_mul(naxis2)
        .context("FITS dimensions overflow")?;
    let bytes_per_pixel: usize = match bitpix {
        8 => 1,
        16 => 2,
        32 | -32 => 4,
        -64 => 8,
        other => anyhow::bail!("Unsupported FITS BITPIX={other}"),
    };
    let needed = npixels
        .checked_mul(bytes_per_pixel)
        .context("FITS data size overflow")?;
    let data = bytes
        .get(data_offset..data_offset + needed)
        .with_context(|| {
            format!(
                "FITS data truncated: need {} bytes after header, have {}",
                needed,
                bytes.len().saturating_sub(data_offset)
            )
        })?;

    let mut pixels = Vec::with_capacity(npixels);
    match bitpix {
        8 => {
            for &b in data {
                pixels.push(bzero + bscale * (b as f64));
            }
        }
        16 => {
            for chunk in data.chunks_exact(2) {
                let raw = i16::from_be_bytes([chunk[0], chunk[1]]);
                pixels.push(bzero + bscale * (raw as f64));
            }
        }
        32 => {
            for chunk in data.chunks_exact(4) {
                let raw = i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                pixels.push(bzero + bscale * (raw as f64));
            }
        }
        -32 => {
            for chunk in data.chunks_exact(4) {
                let raw = f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                pixels.push(bzero + bscale * (raw as f64));
            }
        }
        -64 => {
            for chunk in data.chunks_exact(8) {
                let raw = f64::from_be_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                pixels.push(bzero + bscale * raw);
            }
        }
        _ => unreachable!(),
    }

    let image = Image2D::new(naxis1, naxis2, pixels)?;
    Ok(FitsImage {
        header: FitsHeader {
            bitpix,
            naxis,
            naxis1,
            naxis2,
            bscale,
            bzero,
            center_coord,
            keywords,
        },
        image,
    })
}

/// Read and parse a 2D FITS file from disk.
pub fn read_fits_2d(path: impl AsRef<Path>) -> Result<FitsImage> {
    let bytes = std::fs::read(path.as_ref())
        .with_context(|| format!("failed to read FITS file {}", path.as_ref().display()))?;
    parse_fits_2d(&bytes)
}

/// Encode a 2D `Image2D` into a standards-compliant 32-bit float (`BITPIX = -32`) FITS buffer.
///
/// Useful for generating synthetic offline test fixtures and saving local FITS slices.
pub fn encode_fits_f32(image: &Image2D, coord: Option<SkyCoord>) -> Vec<u8> {
    let mut cards: Vec<String> = vec![
        format!("{:<8}= {:>20}", "SIMPLE", "T"),
        format!("{:<8}= {:>20}", "BITPIX", -32),
        format!("{:<8}= {:>20}", "NAXIS", 2),
        format!("{:<8}= {:>20}", "NAXIS1", image.width),
        format!("{:<8}= {:>20}", "NAXIS2", image.height),
    ];
    if let Some(c) = coord {
        cards.push(format!("{:<8}= {:>20.8}", "CRVAL1", c.ra_deg));
        cards.push(format!("{:<8}= {:>20.8}", "CRVAL2", c.dec_deg));
    }
    cards.push("END".to_string());

    let mut out = Vec::new();
    for card in &cards {
        let mut padded = format!("{card:<80}");
        padded.truncate(FITS_CARD_SIZE);
        out.extend_from_slice(padded.as_bytes());
    }
    let rem_hdr = out.len() % FITS_BLOCK_SIZE;
    if rem_hdr != 0 {
        out.resize(out.len() + (FITS_BLOCK_SIZE - rem_hdr), b' ');
    }

    for &px in &image.pixels {
        out.extend_from_slice(&(px as f32).to_be_bytes());
    }
    let rem_data = out.len() % FITS_BLOCK_SIZE;
    if rem_data != 0 {
        out.resize(out.len() + (FITS_BLOCK_SIZE - rem_data), 0u8);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fits_round_trip_f32_preserves_pixels_and_wcs() {
        let img = Image2D::new(4, 3, (0..12).map(|i| i as f64 * 1.5).collect()).unwrap();
        let coord = SkyCoord::new(150.123456, 2.345678).unwrap();
        let bytes = encode_fits_f32(&img, Some(coord));
        assert_eq!(bytes.len() % FITS_BLOCK_SIZE, 0);

        let parsed = parse_fits_2d(&bytes).unwrap();
        assert_eq!(parsed.header.bitpix, -32);
        assert_eq!(parsed.header.naxis1, 4);
        assert_eq!(parsed.header.naxis2, 3);
        let parsed_coord = parsed.header.center_coord.unwrap();
        assert!(parsed_coord.separation_arcsec(&coord) < 0.01);
        for (a, b) in img.pixels.iter().zip(parsed.image.pixels.iter()) {
            assert!((a - b).abs() < 1e-4);
        }
    }
}
