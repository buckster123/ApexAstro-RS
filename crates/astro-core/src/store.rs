//! Local SQLite candidate queue store (standalone mode & local triage cache).

use std::path::Path;

use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use rusqlite::{params, Connection};
use serde::{Deserialize, Serialize};

use crate::primitives::{AnomalyScore, CandidatePacket, DomainTag, Epoch, SkyCoord};
use crate::traits::SignalModality;

/// Filter parameters for polling ranked candidates from `CandidateStore`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CandidateFilter {
    pub limit: Option<usize>,
    pub min_surprise: Option<f64>,
    pub domain: Option<String>,
    pub source: Option<String>,
}

/// SQLite-backed candidate store with WAL journaling.
pub struct CandidateStore {
    conn: Connection,
}

impl CandidateStore {
    /// Open (or create) the SQLite candidate store at `path`.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        if let Some(parent) = path.as_ref().parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).with_context(|| {
                    format!("failed to create store directory {}", parent.display())
                })?;
            }
        }
        let conn = Connection::open(path.as_ref())
            .with_context(|| format!("failed to open SQLite store {}", path.as_ref().display()))?;
        conn.execute_batch(
            "PRAGMA journal_mode=WAL;
             PRAGMA foreign_keys=ON;
             PRAGMA synchronous=NORMAL;
             CREATE TABLE IF NOT EXISTS candidates (
                 id             TEXT PRIMARY KEY,
                 source_id      TEXT NOT NULL,
                 source         TEXT NOT NULL,
                 domain         TEXT NOT NULL,
                 modality       TEXT NOT NULL,
                 ra_deg         REAL,
                 dec_deg        REAL,
                 epoch_mjd      REAL NOT NULL,
                 surprise       REAL NOT NULL,
                 snr            REAL NOT NULL,
                 detector       TEXT NOT NULL,
                 flags_json     TEXT NOT NULL,
                 summary        TEXT NOT NULL,
                 artifacts_json TEXT NOT NULL,
                 metrics_json   TEXT NOT NULL,
                 created_at     TEXT NOT NULL
             );
             CREATE INDEX IF NOT EXISTS idx_candidates_surprise ON candidates(surprise DESC);
             CREATE INDEX IF NOT EXISTS idx_candidates_domain   ON candidates(domain);",
        )?;
        Ok(Self { conn })
    }

    /// Open an in-memory SQLite store (handy for offline unit tests).
    pub fn open_in_memory() -> Result<Self> {
        let conn = Connection::open_in_memory()?;
        conn.execute_batch(
            "CREATE TABLE candidates (
                 id             TEXT PRIMARY KEY,
                 source_id      TEXT NOT NULL,
                 source         TEXT NOT NULL,
                 domain         TEXT NOT NULL,
                 modality       TEXT NOT NULL,
                 ra_deg         REAL,
                 dec_deg        REAL,
                 epoch_mjd      REAL NOT NULL,
                 surprise       REAL NOT NULL,
                 snr            REAL NOT NULL,
                 detector       TEXT NOT NULL,
                 flags_json     TEXT NOT NULL,
                 summary        TEXT NOT NULL,
                 artifacts_json TEXT NOT NULL,
                 metrics_json   TEXT NOT NULL,
                 created_at     TEXT NOT NULL
             );",
        )?;
        Ok(Self { conn })
    }

    /// Insert or replace a `CandidatePacket`.
    pub fn upsert(&self, candidate: &CandidatePacket) -> Result<()> {
        let modality_str = serde_json::to_string(&candidate.modality)?;
        let flags_json = serde_json::to_string(&candidate.score.flags)?;
        let artifacts_json = serde_json::to_string(&candidate.artifact_paths)?;
        let metrics_json = serde_json::to_string(&candidate.metrics)?;

        self.conn.execute(
            "INSERT OR REPLACE INTO candidates (
                id, source_id, source, domain, modality, ra_deg, dec_deg, epoch_mjd,
                surprise, snr, detector, flags_json, summary, artifacts_json, metrics_json, created_at
             ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13, ?14, ?15, ?16)",
            params![
                candidate.id,
                candidate.source_id,
                candidate.source,
                candidate.domain.as_str(),
                modality_str,
                candidate.coord.map(|c| c.ra_deg),
                candidate.coord.map(|c| c.dec_deg),
                candidate.epoch.mjd,
                candidate.score.surprise,
                candidate.score.snr,
                candidate.score.detector,
                flags_json,
                candidate.summary,
                artifacts_json,
                metrics_json,
                candidate.created_at.to_rfc3339(),
            ],
        )?;
        Ok(())
    }

    /// Poll top-ranked candidates ordered by descending surprise score.
    pub fn poll(&self, filter: &CandidateFilter) -> Result<Vec<CandidatePacket>> {
        let limit = filter.limit.unwrap_or(10).min(100) as i64;
        let min_surprise = filter.min_surprise.unwrap_or(0.0);

        let mut sql = String::from(
            "SELECT id, source_id, source, domain, modality, ra_deg, dec_deg, epoch_mjd,
                    surprise, snr, detector, flags_json, summary, artifacts_json, metrics_json, created_at
             FROM candidates
             WHERE surprise >= ?1",
        );
        let mut binds: Vec<rusqlite::types::Value> = vec![min_surprise.into()];

        if let Some(domain) = &filter.domain {
            sql.push_str(" AND domain = ?");
            binds.push(domain.clone().into());
        }
        if let Some(source) = &filter.source {
            sql.push_str(" AND source = ?");
            binds.push(source.clone().into());
        }
        sql.push_str(" ORDER BY surprise DESC, created_at DESC LIMIT ?");
        binds.push(limit.into());

        let mut stmt = self.conn.prepare(&sql)?;
        let rows = stmt.query_map(rusqlite::params_from_iter(binds), |row| {
            let id: String = row.get(0)?;
            let source_id: String = row.get(1)?;
            let source: String = row.get(2)?;
            let domain_str: String = row.get(3)?;
            let modality_str: String = row.get(4)?;
            let ra: Option<f64> = row.get(5)?;
            let dec: Option<f64> = row.get(6)?;
            let epoch_mjd: f64 = row.get(7)?;
            let surprise: f64 = row.get(8)?;
            let snr: f64 = row.get(9)?;
            let detector: String = row.get(10)?;
            let flags_json: String = row.get(11)?;
            let summary: String = row.get(12)?;
            let artifacts_json: String = row.get(13)?;
            let metrics_json: String = row.get(14)?;
            let created_str: String = row.get(15)?;

            let coord = match (ra, dec) {
                (Some(r), Some(d)) => SkyCoord::new(r, d).ok(),
                _ => None,
            };
            let modality: SignalModality =
                serde_json::from_str(&modality_str).unwrap_or(SignalModality::Image2d);
            let flags: Vec<String> = serde_json::from_str(&flags_json).unwrap_or_default();
            let artifact_paths: Vec<String> =
                serde_json::from_str(&artifacts_json).unwrap_or_default();
            let metrics: serde_json::Value =
                serde_json::from_str(&metrics_json).unwrap_or_else(|_| serde_json::json!({}));
            let created_at = DateTime::parse_from_rfc3339(&created_str)
                .map(|dt| dt.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            Ok(CandidatePacket {
                id,
                source_id,
                source,
                domain: DomainTag::parse(&domain_str),
                modality,
                coord,
                epoch: Epoch::from_mjd(epoch_mjd),
                score: AnomalyScore {
                    surprise,
                    snr,
                    detector,
                    flags,
                },
                summary,
                artifact_paths,
                metrics,
                created_at,
            })
        })?;

        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    /// Count total stored candidates.
    pub fn count(&self) -> Result<usize> {
        let count: i64 = self
            .conn
            .query_row("SELECT COUNT(*) FROM candidates", [], |r| r.get(0))?;
        Ok(count.max(0) as usize)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn store_upserts_and_polls_by_surprise() {
        let store = CandidateStore::open_in_memory().unwrap();
        let low = CandidatePacket::new(
            "ZTF-LOW",
            "rubin_fink",
            DomainTag::OpticalTransient,
            SignalModality::Image2d,
            Epoch::from_mjd(61000.5),
            AnomalyScore {
                surprise: 0.35,
                snr: 4.2,
                detector: "cutout_v1".into(),
                flags: vec![],
            },
            "Low surprise test alert",
        )
        .with_coord(SkyCoord::new(10.0, 20.0).ok());
        let high = CandidatePacket::new(
            "ZTF-HIGH",
            "rubin_fink",
            DomainTag::OpticalTransient,
            SignalModality::Image2d,
            Epoch::from_mjd(61001.2),
            AnomalyScore {
                surprise: 0.94,
                snr: 18.5,
                detector: "cutout_v1".into(),
                flags: vec!["high_residual_snr".into()],
            },
            "High surprise transient candidate",
        )
        .with_coord(SkyCoord::new(150.1, 2.2).ok());
        store.upsert(&low).unwrap();
        store.upsert(&high).unwrap();

        assert_eq!(store.count().unwrap(), 2);
        let top = store
            .poll(&CandidateFilter {
                min_surprise: Some(0.5),
                ..Default::default()
            })
            .unwrap();
        assert_eq!(top.len(), 1);
        assert_eq!(top[0].source_id, "ZTF-HIGH");
    }
}
