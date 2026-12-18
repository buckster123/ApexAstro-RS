//! Minimal pure-Rust FITS primary-HDU 2D image reader & writer (for tests/fixtures).
//!
//! Supports standard 2880-byte FITS header/data blocks with `BITPIX` in `{8, 16, 32, -32, -64}`,
//! `BSCALE`/`BZERO` physical value scaling, and `CRVAL1`/`CRVAL2` WCS coordinate extraction.

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::primitives::SkyCoord;
use crate::traits::{Image2D, TimeSeries};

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

/// Parse a NASA TESS / Kepler FITS `BINTABLE` light curve (`EXTNAME = LIGHTCURVE` or first
/// `BINTABLE` with `TIME` + `PDCSAP_FLUX`/`SAP_FLUX`) into a normalized `TimeSeries`.
///
/// Filters out non-zero `QUALITY` flags and non-finite/non-positive flux cadences, then
/// normalizes flux by its median so baseline sits around `1.0`.
pub fn parse_fits_lightcurve(bytes: &[u8]) -> Result<TimeSeries> {
    anyhow::ensure!(
        bytes.len() >= FITS_BLOCK_SIZE,
        "FITS payload too short ({} bytes < 2880)",
        bytes.len()
    );

    let mut offset = 0usize;
    let mut best_table: Option<(HashMap<String, String>, usize, usize)> = None;

    while offset + FITS_BLOCK_SIZE <= bytes.len() {
        let (kw, data_offset) = parse_hdu_header(bytes, offset)?;
        let data_bytes = hdu_data_byte_len(&kw)?;
        let padded_data = data_bytes.div_ceil(FITS_BLOCK_SIZE) * FITS_BLOCK_SIZE;
        let next_offset = data_offset.saturating_add(padded_data);

        let is_bintable = kw
            .get("XTENSION")
            .map(|s| s.eq_ignore_ascii_case("BINTABLE"))
            .unwrap_or(false);
        if is_bintable {
            let extname = kw.get("EXTNAME").map(String::as_str).unwrap_or("");
            let is_lc = extname.eq_ignore_ascii_case("LIGHTCURVE");
            if is_lc {
                best_table = Some((kw, data_offset, data_bytes));
                break;
            }
            if best_table.is_none() {
                best_table = Some((kw, data_offset, data_bytes));
            }
        }
        if next_offset <= offset {
            break;
        }
        offset = next_offset;
    }

    let (kw, data_offset, data_bytes) =
        best_table.context("FITS file contains no BINTABLE light-curve extension")?;

    let row_bytes: usize = kw
        .get("NAXIS1")
        .context("BINTABLE missing NAXIS1")?
        .parse()
        .context("invalid BINTABLE NAXIS1")?;
    let n_rows: usize = kw
        .get("NAXIS2")
        .context("BINTABLE missing NAXIS2")?
        .parse()
        .context("invalid BINTABLE NAXIS2")?;
    let tfields: usize = kw
        .get("TFIELDS")
        .context("BINTABLE missing TFIELDS")?
        .parse()
        .context("invalid BINTABLE TFIELDS")?;

    let table_data = bytes
        .get(data_offset..data_offset + data_bytes)
        .context("FITS BINTABLE data truncated")?;

    #[derive(Clone, Copy)]
    struct ColSpec {
        byte_offset: usize,
        code: char,
    }

    let mut cols: HashMap<String, ColSpec> = HashMap::new();
    let mut cur_col_off = 0usize;
    for i in 1..=tfields {
        let name = kw
            .get(&format!("TTYPE{i}"))
            .map(|s| s.trim().to_ascii_uppercase())
            .unwrap_or_default();
        let form = kw
            .get(&format!("TFORM{i}"))
            .context("BINTABLE missing TFORM")?;
        let (repeat, code) = parse_tform(form)?;
        let elem_size = tform_elem_bytes(code)?;
        if repeat == 1 && !name.is_empty() {
            cols.insert(
                name,
                ColSpec {
                    byte_offset: cur_col_off,
                    code,
                },
            );
        }
        cur_col_off += repeat * elem_size;
    }

    let time_col = *cols
        .get("TIME")
        .context("FITS LIGHTCURVE BINTABLE missing TIME column")?;
    let (flux_col, err_col) = if let Some(&pdc) = cols.get("PDCSAP_FLUX") {
        (pdc, cols.get("PDCSAP_FLUX_ERR").copied())
    } else if let Some(&sap) = cols.get("SAP_FLUX") {
        (sap, cols.get("SAP_FLUX_ERR").copied())
    } else {
        anyhow::bail!("FITS LIGHTCURVE BINTABLE missing PDCSAP_FLUX and SAP_FLUX columns");
    };
    let quality_col = cols.get("QUALITY").copied();

    let mut ts = Vec::with_capacity(n_rows);
    let mut raw_flux = Vec::with_capacity(n_rows);
    let mut raw_err = Vec::with_capacity(n_rows);
    let mut has_valid_err = err_col.is_some();

    for r in 0..n_rows {
        let row_start = r * row_bytes;
        let Some(row) = table_data.get(row_start..row_start + row_bytes) else {
            break;
        };
        if let Some(qcol) = quality_col {
            if read_bintable_i64(row, qcol.byte_offset, qcol.code).unwrap_or(0) != 0 {
                continue;
            }
        }
        let Some(t) = read_bintable_f64(row, time_col.byte_offset, time_col.code) else {
            continue;
        };
        let Some(f) = read_bintable_f64(row, flux_col.byte_offset, flux_col.code) else {
            continue;
        };
        if !t.is_finite() || !f.is_finite() || f <= 0.0 {
            continue;
        }
        ts.push(t);
        raw_flux.push(f);
        if let Some(ecol) = err_col {
            if let Some(e) = read_bintable_f64(row, ecol.byte_offset, ecol.code) {
                if e.is_finite() && e >= 0.0 {
                    raw_err.push(e);
                } else {
                    has_valid_err = false;
                }
            } else {
                has_valid_err = false;
            }
        }
    }

    anyhow::ensure!(
        !ts.is_empty(),
        "FITS LIGHTCURVE contained no valid finite quality-0 cadences"
    );

    let mut sorted_f = raw_flux.clone();
    sorted_f.sort_by(|a, b| a.total_cmp(b));
    let med = sorted_f[sorted_f.len() / 2];
    anyhow::ensure!(med.is_finite() && med > 0.0, "invalid median flux {med}");

    let norm_flux: Vec<f64> = raw_flux.iter().map(|&f| f / med).collect();
    let mut series = TimeSeries::new(ts, norm_flux)?;
    if has_valid_err && raw_err.len() == series.values.len() {
        let norm_err: Vec<f64> = raw_err.iter().map(|&e| e / med).collect();
        series = series.with_errors(norm_err)?;
    }
    Ok(series)
}

/// Bin a `TimeSeries` (timestamps in days) into fixed-width `bin_minutes` bins using bin medians
/// so high-cadence TESS 2-minute curves get ~2.7x lower scatter in pure Rust.
pub fn bin_timeseries(series: &TimeSeries, bin_minutes: f64) -> Result<TimeSeries> {
    anyhow::ensure!(
        bin_minutes.is_finite() && bin_minutes > 0.0,
        "bin_minutes must be positive"
    );
    let bin_days = bin_minutes / 1440.0;
    let mut pairs: Vec<(f64, f64)> = series
        .timestamps
        .iter()
        .zip(series.values.iter())
        .filter(|(t, v)| t.is_finite() && v.is_finite())
        .map(|(&t, &v)| (t, v))
        .collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    anyhow::ensure!(!pairs.is_empty(), "cannot bin empty TimeSeries");

    let t0 = pairs[0].0;
    let mut out_t = Vec::new();
    let mut out_v = Vec::new();

    let mut cur_bin = 0i64;
    let mut buf_t = Vec::new();
    let mut buf_v = Vec::new();

    let flush = |bt: &mut Vec<f64>, bv: &mut Vec<f64>, ot: &mut Vec<f64>, ov: &mut Vec<f64>| {
        if bt.is_empty() {
            return;
        }
        let mean_t = bt.iter().sum::<f64>() / bt.len() as f64;
        bv.sort_by(|a, b| a.total_cmp(b));
        let med_v = bv[bv.len() / 2];
        ot.push(mean_t);
        ov.push(med_v);
        bt.clear();
        bv.clear();
    };

    for (t, v) in pairs {
        let b = ((t - t0) / bin_days).floor() as i64;
        if b != cur_bin {
            flush(&mut buf_t, &mut buf_v, &mut out_t, &mut out_v);
            cur_bin = b;
        }
        buf_t.push(t);
        buf_v.push(v);
    }
    flush(&mut buf_t, &mut buf_v, &mut out_t, &mut out_v);

    TimeSeries::new(out_t, out_v)
}

fn parse_hdu_header(bytes: &[u8], start: usize) -> Result<(HashMap<String, String>, usize)> {
    let mut keywords = HashMap::new();
    let mut header_blocks = None;
    for (block_idx, block) in bytes[start..].chunks(FITS_BLOCK_SIZE).enumerate() {
        if block.len() < FITS_BLOCK_SIZE {
            break;
        }
        for card in block.chunks_exact(FITS_CARD_SIZE) {
            let card_str = std::str::from_utf8(card).unwrap_or("");
            let key = card_str[..8].trim();
            if key == "END" {
                header_blocks = Some(block_idx + 1);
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
        if header_blocks.is_some() {
            break;
        }
    }
    let blocks = header_blocks.context("FITS HDU header missing END keyword")?;
    Ok((keywords, start + blocks * FITS_BLOCK_SIZE))
}

fn hdu_data_byte_len(kw: &HashMap<String, String>) -> Result<usize> {
    let naxis: usize = kw.get("NAXIS").and_then(|s| s.parse().ok()).unwrap_or(0);
    if naxis == 0 {
        return Ok(0);
    }
    let bitpix: i32 = kw.get("BITPIX").and_then(|s| s.parse().ok()).unwrap_or(8);
    let elem_bytes = (bitpix.unsigned_abs() / 8) as usize;
    let mut prod = 1usize;
    for axis in 1..=naxis {
        let dim: usize = kw
            .get(&format!("NAXIS{axis}"))
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        prod = prod.saturating_mul(dim);
    }
    let pcount: usize = kw.get("PCOUNT").and_then(|s| s.parse().ok()).unwrap_or(0);
    let gcount: usize = kw.get("GCOUNT").and_then(|s| s.parse().ok()).unwrap_or(1);
    Ok(elem_bytes
        .saturating_mul(gcount)
        .saturating_mul(prod.saturating_add(pcount)))
}

fn parse_tform(raw: &str) -> Result<(usize, char)> {
    let s = raw.trim();
    let idx = s
        .find(|c: char| c.is_ascii_alphabetic())
        .with_context(|| format!("invalid FITS TFORM '{raw}'"))?;
    let repeat = if idx == 0 {
        1usize
    } else {
        s[..idx]
            .parse::<usize>()
            .with_context(|| format!("invalid TFORM repeat in '{raw}'"))?
    };
    let code = s[idx..].chars().next().unwrap().to_ascii_uppercase();
    Ok((repeat, code))
}

fn tform_elem_bytes(code: char) -> Result<usize> {
    match code {
        'L' | 'X' | 'B' | 'A' => Ok(1),
        'I' => Ok(2),
        'J' | 'E' => Ok(4),
        'K' | 'D' | 'C' => Ok(8),
        'M' => Ok(16),
        other => anyhow::bail!("unsupported FITS BINTABLE TFORM code '{other}'"),
    }
}

fn read_bintable_f64(row: &[u8], off: usize, code: char) -> Option<f64> {
    match code {
        'D' => row
            .get(off..off + 8)
            .map(|b| f64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])),
        'E' => row
            .get(off..off + 4)
            .map(|b| f32::from_be_bytes([b[0], b[1], b[2], b[3]]) as f64),
        _ => None,
    }
}

fn read_bintable_i64(row: &[u8], off: usize, code: char) -> Option<i64> {
    match code {
        'J' => row
            .get(off..off + 4)
            .map(|b| i32::from_be_bytes([b[0], b[1], b[2], b[3]]) as i64),
        'I' => row
            .get(off..off + 2)
            .map(|b| i16::from_be_bytes([b[0], b[1]]) as i64),
        'K' => row
            .get(off..off + 8)
            .map(|b| i64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])),
        _ => None,
    }
}

/// Encode a minimal synthetic TESS-style `LIGHTCURVE` FITS `BINTABLE` (`TIME`, `PDCSAP_FLUX`,
/// `PDCSAP_FLUX_ERR`, `QUALITY`) for deterministic offline tests.
pub fn encode_fits_lightcurve_bintable(rows: &[(f64, f32, f32, i32)]) -> Vec<u8> {
    let mut out = Vec::new();
    let push_hdu_cards = |buf: &mut Vec<u8>, cards: &[String]| {
        for card in cards {
            let mut padded = format!("{card:<80}");
            padded.truncate(FITS_CARD_SIZE);
            buf.extend_from_slice(padded.as_bytes());
        }
        let rem = buf.len() % FITS_BLOCK_SIZE;
        if rem != 0 {
            buf.resize(buf.len() + (FITS_BLOCK_SIZE - rem), b' ');
        }
    };

    // Primary HDU (NAXIS = 0)
    push_hdu_cards(
        &mut out,
        &[
            format!("{:<8}= {:>20}", "SIMPLE", "T"),
            format!("{:<8}= {:>20}", "BITPIX", 8),
            format!("{:<8}= {:>20}", "NAXIS", 0),
            format!("{:<8}= {:>20}", "EXTEND", "T"),
            "END".to_string(),
        ],
    );

    // BINTABLE LIGHTCURVE extension: row = 8 + 4 + 4 + 4 = 20 bytes
    push_hdu_cards(
        &mut out,
        &[
            format!("{:<8}= 'BINTABLE'", "XTENSION"),
            format!("{:<8}= {:>20}", "BITPIX", 8),
            format!("{:<8}= {:>20}", "NAXIS", 2),
            format!("{:<8}= {:>20}", "NAXIS1", 20),
            format!("{:<8}= {:>20}", "NAXIS2", rows.len()),
            format!("{:<8}= {:>20}", "PCOUNT", 0),
            format!("{:<8}= {:>20}", "GCOUNT", 1),
            format!("{:<8}= {:>20}", "TFIELDS", 4),
            format!("{:<8}= 'TIME    '", "TTYPE1"),
            format!("{:<8}= 'D       '", "TFORM1"),
            format!("{:<8}= 'PDCSAP_FLUX'", "TTYPE2"),
            format!("{:<8}= 'E       '", "TFORM2"),
            format!("{:<8}= 'PDCSAP_FLUX_ERR'", "TTYPE3"),
            format!("{:<8}= 'E       '", "TFORM3"),
            format!("{:<8}= 'QUALITY '", "TTYPE4"),
            format!("{:<8}= 'J       '", "TFORM4"),
            format!("{:<8}= 'LIGHTCURVE'", "EXTNAME"),
            "END".to_string(),
        ],
    );

    for &(t, f, e, q) in rows {
        out.extend_from_slice(&t.to_be_bytes());
        out.extend_from_slice(&f.to_be_bytes());
        out.extend_from_slice(&e.to_be_bytes());
        out.extend_from_slice(&q.to_be_bytes());
    }
    let rem = out.len() % FITS_BLOCK_SIZE;
    if rem != 0 {
        out.resize(out.len() + (FITS_BLOCK_SIZE - rem), 0u8);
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

    #[test]
    fn fits_bintable_lightcurve_filters_quality_and_bins() {
        let rows = vec![
            (1330.000, 1000.0_f32, 1.0_f32, 0),
            (1330.002, 1002.0_f32, 1.0_f32, 0),
            (1330.004, 500.0_f32, 1.0_f32, 128), // flagged bad quality -> dropped
            (1330.006, 998.0_f32, 1.0_f32, 0),
            (1330.014, 990.0_f32, 1.0_f32, 0), // 1% dip (both inside bin 1: 0.0104..0.0208d)
            (1330.016, 990.0_f32, 1.0_f32, 0),
        ];
        let bytes = encode_fits_lightcurve_bintable(&rows);
        let lc = parse_fits_lightcurve(&bytes).unwrap();
        assert_eq!(lc.timestamps.len(), 5);
        assert!(lc.errors.is_some());
        assert!((lc.values[0] - 1.0).abs() < 0.01);

        let binned = bin_timeseries(&lc, 15.0).unwrap();
        assert_eq!(binned.timestamps.len(), 2);
        assert!(binned.values[1] < 0.995);
    }
}
