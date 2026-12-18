//! Pure-Rust miniSEED 2.0 seismic & infrasound waveform decoder (Phase 5 Module E).
//!
//! Decodes standard FDSN `fdsnws/dataselect/1` miniSEED records (Blockette 1000) supporting
//! STEIM-1 (`encoding=10`), STEIM-2 (`encoding=11`), INT32 (`3`), FLOAT32 (`4`), and FLOAT64 (`5`)
//! in both big-endian and little-endian byte orders, converting directly into `TimeSeries`.

use anyhow::{Context, Result};
use chrono::{NaiveDate, NaiveDateTime, NaiveTime, TimeZone, Utc};
use serde::{Deserialize, Serialize};

use crate::traits::TimeSeries;

/// Decoded miniSEED continuous trace metadata and samples.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MiniSeedTrace {
    pub network: String,
    pub station: String,
    pub location: String,
    pub channel: String,
    pub start_utc: String,
    pub sample_rate_hz: f64,
    pub encoding: u8,
    pub n_records: usize,
    pub samples: Vec<f64>,
}

impl MiniSeedTrace {
    /// Convert decoded samples into a `TimeSeries` with relative timestamps in **seconds**.
    pub fn to_timeseries_seconds(&self) -> Result<TimeSeries> {
        let dt = if self.sample_rate_hz > 0.0 {
            1.0 / self.sample_rate_hz
        } else {
            1.0
        };
        let ts: Vec<f64> = (0..self.samples.len()).map(|i| i as f64 * dt).collect();
        TimeSeries::new(ts, self.samples.clone())
    }
}

/// Parse one or more concatenated miniSEED 2.0 records into a single `MiniSeedTrace`.
pub fn parse_miniseed(bytes: &[u8]) -> Result<MiniSeedTrace> {
    anyhow::ensure!(
        bytes.len() >= 128,
        "miniSEED payload too short ({} bytes)",
        bytes.len()
    );

    let mut offset = 0usize;
    let mut n_records = 0usize;
    let mut all_samples: Vec<f64> = Vec::new();
    let mut meta: Option<(String, String, String, String, String, f64, u8)> = None;

    while offset + 48 <= bytes.len() {
        let rec = &bytes[offset..];
        let indicator = rec[6] as char;
        if !matches!(indicator, 'D' | 'R' | 'Q' | 'M') {
            break;
        }

        let station = std::str::from_utf8(&rec[8..13])
            .unwrap_or("")
            .trim()
            .to_string();
        let location = std::str::from_utf8(&rec[13..15])
            .unwrap_or("")
            .trim()
            .to_string();
        let channel = std::str::from_utf8(&rec[15..18])
            .unwrap_or("")
            .trim()
            .to_string();
        let network = std::str::from_utf8(&rec[18..20])
            .unwrap_or("")
            .trim()
            .to_string();

        // Detect header byte order from BTIME year (plausible 1950..2150)
        let year_be = u16::from_be_bytes([rec[20], rec[21]]);
        let year_le = u16::from_le_bytes([rec[20], rec[21]]);
        let hdr_be = (1950..=2150).contains(&year_be) || !(1950..=2150).contains(&year_le);

        let year = read_u16(rec, 20, hdr_be);
        let doy = read_u16(rec, 22, hdr_be);
        let hour = rec[24];
        let min = rec[25];
        let sec = rec[26];
        let frac_100us = read_u16(rec, 28, hdr_be);
        let nsamples = read_u16(rec, 30, hdr_be) as usize;
        let rate_factor = read_i16(rec, 32, hdr_be);
        let rate_mult = read_i16(rec, 34, hdr_be);
        let n_blockettes = rec[39] as usize;
        let data_offset = read_u16(rec, 44, hdr_be) as usize;
        let mut blk_off = read_u16(rec, 46, hdr_be) as usize;

        let mut encoding = 11u8;
        let mut data_be = hdr_be;
        let mut rec_len = 512usize;

        for _ in 0..n_blockettes {
            if blk_off == 0 || blk_off + 8 > rec.len() {
                break;
            }
            let btype = read_u16(rec, blk_off, hdr_be);
            let next_blk = read_u16(rec, blk_off + 2, hdr_be) as usize;
            if btype == 1000 {
                encoding = rec[blk_off + 4];
                data_be = rec[blk_off + 5] != 0;
                let pow = rec[blk_off + 6];
                if (7..=16).contains(&pow) {
                    rec_len = 1usize << pow;
                }
            }
            blk_off = next_blk;
        }

        anyhow::ensure!(
            offset + rec_len <= bytes.len(),
            "miniSEED record truncated at offset {offset} (need {rec_len} bytes)"
        );
        let record_slice = &bytes[offset..offset + rec_len];
        anyhow::ensure!(
            data_offset <= rec_len,
            "miniSEED data_offset {data_offset} exceeds record length {rec_len}"
        );
        let data = &record_slice[data_offset..];

        let mut rec_samples = decode_record_samples(data, nsamples, encoding, data_be)?;
        all_samples.append(&mut rec_samples);

        if meta.is_none() {
            let sr = compute_sample_rate(rate_factor, rate_mult);
            let start_utc = format_btime(year, doy, hour, min, sec, frac_100us);
            meta = Some((network, station, location, channel, start_utc, sr, encoding));
        }

        n_records += 1;
        offset += rec_len;
    }

    let (network, station, location, channel, start_utc, sample_rate_hz, encoding) =
        meta.context("no valid miniSEED data records found")?;
    anyhow::ensure!(
        !all_samples.is_empty(),
        "miniSEED records decoded zero samples"
    );

    Ok(MiniSeedTrace {
        network,
        station,
        location,
        channel,
        start_utc,
        sample_rate_hz,
        encoding,
        n_records,
        samples: all_samples,
    })
}

fn decode_record_samples(data: &[u8], nsamples: usize, encoding: u8, be: bool) -> Result<Vec<f64>> {
    match encoding {
        3 => {
            // 32-bit signed integers
            let mut out = Vec::with_capacity(nsamples);
            for chunk in data.chunks_exact(4).take(nsamples) {
                let v = if be {
                    i32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                } else {
                    i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                };
                out.push(v as f64);
            }
            Ok(out)
        }
        4 => {
            // IEEE 32-bit floats
            let mut out = Vec::with_capacity(nsamples);
            for chunk in data.chunks_exact(4).take(nsamples) {
                let v = if be {
                    f32::from_be_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                } else {
                    f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                };
                out.push(v as f64);
            }
            Ok(out)
        }
        5 => {
            // IEEE 64-bit floats
            let mut out = Vec::with_capacity(nsamples);
            for chunk in data.chunks_exact(8).take(nsamples) {
                let v = if be {
                    f64::from_be_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                } else {
                    f64::from_le_bytes([
                        chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6],
                        chunk[7],
                    ])
                };
                out.push(v);
            }
            Ok(out)
        }
        10 => decode_steim(data, nsamples, be, false),
        11 => decode_steim(data, nsamples, be, true),
        other => anyhow::bail!("unsupported miniSEED encoding code {other}"),
    }
}

/// Decode STEIM-1 (`steim2=false`) or STEIM-2 (`steim2=true`) 64-byte compression frames.
fn decode_steim(data: &[u8], nsamples: usize, be: bool, steim2: bool) -> Result<Vec<f64>> {
    let mut diffs: Vec<i32> = Vec::with_capacity(nsamples);
    let mut x0: i32 = 0;

    for (frame_idx, frame) in data.chunks_exact(64).enumerate() {
        let nibbles = read_u32(frame, 0, be);
        let start_word = if frame_idx == 0 {
            x0 = read_i32(frame, 4, be);
            3usize // skip nibbles (0), x0 (1), xn (2)
        } else {
            1usize
        };

        for w_idx in start_word..16 {
            let code = (nibbles >> (30 - 2 * w_idx)) & 0x3;
            let w = read_u32(frame, w_idx * 4, be);
            match (steim2, code) {
                (_, 0) => {}
                (_, 1) => {
                    // Four 8-bit signed differences
                    diffs.push(((w >> 24) & 0xff) as u8 as i8 as i32);
                    diffs.push(((w >> 16) & 0xff) as u8 as i8 as i32);
                    diffs.push(((w >> 8) & 0xff) as u8 as i8 as i32);
                    diffs.push((w & 0xff) as u8 as i8 as i32);
                }
                (false, 2) => {
                    // STEIM-1: Two 16-bit signed differences
                    diffs.push(((w >> 16) & 0xffff) as u16 as i16 as i32);
                    diffs.push((w & 0xffff) as u16 as i16 as i32);
                }
                (false, 3) => {
                    // STEIM-1: One 32-bit signed difference
                    diffs.push(w as i32);
                }
                (true, 2) => {
                    let dnib = (w >> 30) & 0x3;
                    match dnib {
                        1 => diffs.push(sign_extend(w & 0x3fff_ffff, 30)),
                        2 => {
                            diffs.push(sign_extend((w >> 15) & 0x7fff, 15));
                            diffs.push(sign_extend(w & 0x7fff, 15));
                        }
                        3 => {
                            diffs.push(sign_extend((w >> 20) & 0x3ff, 10));
                            diffs.push(sign_extend((w >> 10) & 0x3ff, 10));
                            diffs.push(sign_extend(w & 0x3ff, 10));
                        }
                        _ => {}
                    }
                }
                (true, 3) => {
                    let dnib = (w >> 30) & 0x3;
                    match dnib {
                        0 => {
                            for k in (0..5).rev() {
                                diffs.push(sign_extend((w >> (k * 6)) & 0x3f, 6));
                            }
                        }
                        1 => {
                            for k in (0..6).rev() {
                                diffs.push(sign_extend((w >> (k * 5)) & 0x1f, 5));
                            }
                        }
                        2 => {
                            for k in (0..7).rev() {
                                diffs.push(sign_extend((w >> (k * 4)) & 0x0f, 4));
                            }
                        }
                        _ => {}
                    }
                }
                _ => {}
            }
            if diffs.len() >= nsamples {
                break;
            }
        }
        if diffs.len() >= nsamples {
            break;
        }
    }

    let mut out = Vec::with_capacity(nsamples);
    if nsamples == 0 {
        return Ok(out);
    }
    let mut cur = x0;
    out.push(cur as f64);
    for &d in diffs.iter().skip(1).take(nsamples.saturating_sub(1)) {
        cur = cur.wrapping_add(d);
        out.push(cur as f64);
    }
    Ok(out)
}

fn sign_extend(val: u32, bits: u32) -> i32 {
    let shift = 32 - bits;
    ((val << shift) as i32) >> shift
}

fn read_u16(buf: &[u8], off: usize, be: bool) -> u16 {
    if be {
        u16::from_be_bytes([buf[off], buf[off + 1]])
    } else {
        u16::from_le_bytes([buf[off], buf[off + 1]])
    }
}

fn read_i16(buf: &[u8], off: usize, be: bool) -> i16 {
    read_u16(buf, off, be) as i16
}

fn read_u32(buf: &[u8], off: usize, be: bool) -> u32 {
    if be {
        u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    } else {
        u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
    }
}

fn read_i32(buf: &[u8], off: usize, be: bool) -> i32 {
    read_u32(buf, off, be) as i32
}

fn compute_sample_rate(factor: i16, mult: i16) -> f64 {
    let f = factor as f64;
    let m = mult as f64;
    if factor > 0 && mult > 0 {
        f * m
    } else if factor > 0 && mult < 0 {
        -f / m
    } else if factor < 0 && mult > 0 {
        -m / f
    } else if factor < 0 && mult < 0 {
        1.0 / (f * m)
    } else {
        1.0
    }
}

fn format_btime(year: u16, doy: u16, hour: u8, min: u8, sec: u8, frac_100us: u16) -> String {
    if let Some(date) = NaiveDate::from_yo_opt(year as i32, doy.max(1) as u32) {
        if let Some(time) = NaiveTime::from_hms_micro_opt(
            hour as u32,
            min as u32,
            sec.min(59) as u32,
            frac_100us as u32 * 100,
        ) {
            let dt = Utc.from_utc_datetime(&NaiveDateTime::new(date, time));
            return dt.format("%Y-%m-%dT%H:%M:%S%.3fZ").to_string();
        }
    }
    format!("{year:04}-{doy:03}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Encode a minimal big-endian INT32 miniSEED 2.0 512-byte record for offline unit testing.
pub fn encode_miniseed_i32(
    network: &str,
    station: &str,
    channel: &str,
    sample_rate_hz: i16,
    samples: &[i32],
) -> Vec<u8> {
    let mut rec = vec![0u8; 512];
    rec[0..6].copy_from_slice(b"000001");
    rec[6] = b'D';
    rec[7] = b' ';
    let sta = format!("{station:<5}");
    rec[8..13].copy_from_slice(&sta.as_bytes()[..5]);
    rec[13..15].copy_from_slice(b"00");
    let cha = format!("{channel:<3}");
    rec[15..18].copy_from_slice(&cha.as_bytes()[..3]);
    let net = format!("{network:<2}");
    rec[18..20].copy_from_slice(&net.as_bytes()[..2]);
    rec[20..22].copy_from_slice(&2026u16.to_be_bytes());
    rec[22..24].copy_from_slice(&352u16.to_be_bytes());
    rec[24] = 1;
    rec[25] = 0;
    rec[26] = 0;
    let n = samples.len().min(112) as u16;
    rec[30..32].copy_from_slice(&n.to_be_bytes());
    rec[32..34].copy_from_slice(&sample_rate_hz.to_be_bytes());
    rec[34..36].copy_from_slice(&1i16.to_be_bytes());
    rec[39] = 1; // 1 blockette
    rec[44..46].copy_from_slice(&64u16.to_be_bytes()); // data offset
    rec[46..48].copy_from_slice(&48u16.to_be_bytes()); // blockette 1000 offset

    // Blockette 1000 at offset 48
    rec[48..50].copy_from_slice(&1000u16.to_be_bytes());
    rec[50..52].copy_from_slice(&0u16.to_be_bytes());
    rec[52] = 3; // INT32
    rec[53] = 1; // big-endian
    rec[54] = 9; // 2^9 = 512 bytes

    for (i, &s) in samples.iter().take(n as usize).enumerate() {
        let off = 64 + i * 4;
        rec[off..off + 4].copy_from_slice(&s.to_be_bytes());
    }
    rec
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_int32_miniseed_record() {
        let samples = vec![10, 12, 15, 250, -180, 14, 11];
        let raw = encode_miniseed_i32("IU", "KONO", "BHZ", 20, &samples);
        let trace = parse_miniseed(&raw).unwrap();
        assert_eq!(trace.network, "IU");
        assert_eq!(trace.station, "KONO");
        assert_eq!(trace.channel, "BHZ");
        assert_eq!(trace.sample_rate_hz, 20.0);
        assert_eq!(trace.samples.len(), samples.len());
        assert_eq!(trace.samples[3], 250.0);
        let ts = trace.to_timeseries_seconds().unwrap();
        assert!((ts.timestamps[1] - 0.05).abs() < 1e-9);
    }

    #[test]
    fn decodes_steim2_frame_accurately() {
        // Construct a 64-byte STEIM-2 frame:
        // x0 = 100, diffs: d0=0 (ignored), d1=+5, d2=-3, d3=+10 -> [100, 105, 102, 112]
        let mut frame = [0u8; 64];
        // Word 0 nibbles: word 3 uses code=1 (four 8-bit diffs) -> shift = 30 - 6 = 24
        let nibbles: u32 = 1u32 << 24;
        frame[0..4].copy_from_slice(&nibbles.to_be_bytes());
        frame[4..8].copy_from_slice(&100i32.to_be_bytes()); // x0
        frame[8..12].copy_from_slice(&112i32.to_be_bytes()); // xn
        let w3: u32 = ((0i8 as u8 as u32) << 24)
            | ((5i8 as u8 as u32) << 16)
            | (((-3i8) as u8 as u32) << 8)
            | (10i8 as u8 as u32);
        frame[12..16].copy_from_slice(&w3.to_be_bytes());

        let decoded = decode_steim(&frame, 4, true, true).unwrap();
        assert_eq!(decoded, vec![100.0, 105.0, 102.0, 112.0]);
    }
}
