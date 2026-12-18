//! Shared state, control commands, and 64-byte WGSL uniform contract for `astro-hud`.

use astro_core::CandidatePacket;
use astro_ingest::{
    CrossmatchReport, SeismoReport, SpaceWeatherAlertLevel, SpaceWeatherReport,
    SpacecraftTelemetryReport, TessLightCurveProduct,
};
use astro_triage::TimeSeriesTriageResult;
use bytemuck::{Pod, Zeroable};
use serde::{Deserialize, Serialize};

use crate::chat::{ChatBackend, ChatMessage, HudChatSessionMeta, PendingPermission};

/// Active tab inside the Mission Control Console.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HudTab {
    #[default]
    Helio,
    Dsn,
    SkyPlate,
    Tess,
    Watch,
}

impl HudTab {
    pub fn parse_str(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "helio" | "overview" | "space_weather" | "earth" => Some(Self::Helio),
            "dsn" | "sats" | "spacecraft" => Some(Self::Dsn),
            "sky_plate" | "skyplate" | "transients" | "plates" => Some(Self::SkyPlate),
            "tess" | "exoplanets" | "lightcurve" => Some(Self::Tess),
            "watch" | "log" | "scheduler" => Some(Self::Watch),
            _ => None,
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Helio => "HELIO & EARTH",
            Self::Dsn => "DSN & SATS",
            Self::SkyPlate => "SKY PLATE",
            Self::Tess => "TESS HUNTER",
            Self::Watch => "WATCH & LOG",
        }
    }
}

/// Pinned FITS-rendered PNG sky plate displayed in the HUD's GPU texture inspector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PinnedPlate {
    pub path: String,
    pub title: String,
    pub subtitle: String,
    pub pinned_at_utc: String,
}

/// Top-of-HUD agent or alert banner callout.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BannerMessage {
    pub level: String, // "info" | "watch" | "alert"
    pub message: String,
    pub posted_at_utc: String,
}

/// Auto-refresh cadence configuration (in seconds; 0 disables auto-polling for that domain).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WatchSchedule {
    pub space_weather_secs: u64,
    pub dsn_secs: u64,
    pub seismo_secs: u64,
    pub queue_secs: u64,
}

impl Default for WatchSchedule {
    fn default() -> Self {
        Self {
            space_weather_secs: 120,
            dsn_secs: 60,
            seismo_secs: 180,
            queue_secs: 15,
        }
    }
}

/// Latest pure-Rust TESS light-curve hunt result held for interactive plotting.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TessHuntView {
    pub product: TessLightCurveProduct,
    pub n_raw_cadences: usize,
    pub bin_minutes: f64,
    pub triage: TimeSeriesTriageResult,
    /// Downsampled `(btjd, normalized_flux)` pairs for crisp 60fps vector plotting.
    pub plot_points: Vec<(f64, f64)>,
}

/// Live snapshot shared between the background Tokio telemetry runtime and the OS main-thread GUI.
#[derive(Debug, Clone)]
pub struct HudSnapshot {
    pub active_tab: HudTab,
    pub compact_mode: bool,
    pub always_on_top: bool,
    pub opacity: f32,
    pub ui_scale: f32,
    pub shader_enabled: bool,
    pub chat_open: bool,
    pub chat_backend: ChatBackend,
    pub agy_available: bool,
    pub gemini_key_available: bool,
    pub chat_busy: bool,
    pub chat_status: Option<String>,
    pub pending_permission: Option<PendingPermission>,
    pub active_session_id: Option<String>,
    pub chat_sessions: Vec<HudChatSessionMeta>,
    pub chat_messages: Vec<ChatMessage>,
    pub nordic_station: String,
    pub watch: WatchSchedule,
    pub busy_status: Option<String>,
    pub alert_pulse_rev: u64,
    pub banner: Option<BannerMessage>,
    pub pinned_plate: Option<PinnedPlate>,
    pub space_weather: Option<SpaceWeatherReport>,
    pub telemetry: Option<SpacecraftTelemetryReport>,
    pub seismo: Option<SeismoReport>,
    /// Downsampled relative seismic waveform `(offset_sec, z_sigma)` from Kongsberg/FDSN.
    pub seismo_trace: Vec<(f64, f64)>,
    pub tess_hunt: Option<TessHuntView>,
    pub last_crossmatch: Option<CrossmatchReport>,
    pub candidates: Vec<CandidatePacket>,
    pub selected_candidate_id: Option<String>,
    pub human_notes: Vec<String>,
    pub event_log: Vec<String>,
}

impl Default for HudSnapshot {
    fn default() -> Self {
        Self {
            active_tab: HudTab::Helio,
            compact_mode: false,
            always_on_top: true,
            opacity: 0.92,
            ui_scale: 1.05,
            shader_enabled: true,
            chat_open: true,
            chat_backend: ChatBackend::AgyAcp,
            agy_available: false,
            gemini_key_available: false,
            chat_busy: false,
            chat_status: None,
            pending_permission: None,
            active_session_id: None,
            chat_sessions: Vec::new(),
            chat_messages: Vec::new(),
            nordic_station: "ABK".to_string(),
            watch: WatchSchedule::default(),
            busy_status: Some("Booting live telemetry feeds...".into()),
            alert_pulse_rev: 0,
            banner: None,
            pinned_plate: None,
            space_weather: None,
            telemetry: None,
            seismo: None,
            seismo_trace: Vec::new(),
            tess_hunt: None,
            last_crossmatch: None,
            candidates: Vec::new(),
            selected_candidate_id: None,
            human_notes: Vec::new(),
            event_log: vec!["HUD initialized — awaiting live feeds".into()],
        }
    }
}

impl HudSnapshot {
    pub fn push_log(&mut self, msg: impl Into<String>) {
        let ts = chrono::Utc::now().format("%H:%M:%S UTC");
        self.event_log.insert(0, format!("[{ts}] {}", msg.into()));
        self.event_log.truncate(60);
    }

    /// Build a compact JSON-serializable state card for `GET /state` & `astro_hud_control`.
    pub fn to_public_state(&self) -> HudPublicState {
        let sw = self.space_weather.as_ref().map(|r| {
            serde_json::json!({
                "alert_level": r.alert_level,
                "kiosk_alert_recommended": r.kiosk_alert_recommended,
                "bz_nt": r.latest_mag.as_ref().map(|m| m.bz_gsm_nt),
                "min_bz_60m_nt": r.min_bz_60m_nt,
                "speed_kms": r.latest_plasma.as_ref().map(|p| p.speed_kms),
                "kp": r.latest_kp.as_ref().map(|k| k.kp),
                "station": r.magnetometer.as_ref().map(|g| &g.station),
                "max_db_dt_nt_min": r.magnetometer.as_ref().map(|g| g.max_abs_db_dt_60m_nt_min),
                "delta_h_nt": r.magnetometer.as_ref().map(|g| g.delta_h_nt),
            })
        });
        let dsn = self
            .telemetry
            .as_ref()
            .and_then(|t| t.dsn.as_ref())
            .map(|d| {
                let active: Vec<String> = d
                    .active_links
                    .iter()
                    .take(8)
                    .map(|l| format!("{}:{}({}-band)", l.dish, l.spacecraft, l.band))
                    .collect();
                serde_json::json!({
                    "active_link_count": d.active_links.len(),
                    "active_links": active,
                })
            });
        let seismo = self.seismo.as_ref().map(|s| {
            serde_json::json!({
                "region": s.region,
                "event_count": s.events.len(),
                "station": s.waveform.as_ref().map(|w| format!("{}.{}", w.network, w.station)),
                "peak_sigma": s.waveform.as_ref().map(|w| w.peak_sigma),
                "max_sta_lta": s.waveform.as_ref().map(|w| w.max_sta_lta_ratio),
                "shockwave_detected": s.waveform.as_ref().map(|w| w.shockwave_detected),
            })
        });
        HudPublicState {
            active_tab: self.active_tab,
            compact_mode: self.compact_mode,
            always_on_top: self.always_on_top,
            opacity: self.opacity,
            ui_scale: self.ui_scale,
            shader_enabled: self.shader_enabled,
            chat_open: self.chat_open,
            chat_backend: self.chat_backend,
            agy_available: self.agy_available,
            gemini_key_available: self.gemini_key_available,
            chat_busy: self.chat_busy,
            pending_permission: self.pending_permission.clone(),
            active_session_id: self.active_session_id.clone(),
            saved_session_count: self.chat_sessions.len(),
            nordic_station: self.nordic_station.clone(),
            watch: self.watch.clone(),
            busy_status: self.busy_status.clone(),
            banner: self.banner.clone(),
            pinned_plate: self.pinned_plate.clone(),
            selected_candidate_id: self.selected_candidate_id.clone(),
            queue_count: self.candidates.len(),
            human_notes: self.human_notes.clone(),
            space_weather_summary: sw,
            dsn_summary: dsn,
            seismo_summary: seismo,
            recent_log: self.event_log.iter().take(8).cloned().collect(),
        }
    }
}

/// Compact token-budgeted JSON payload returned by `GET /state`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HudPublicState {
    pub active_tab: HudTab,
    pub compact_mode: bool,
    pub always_on_top: bool,
    pub opacity: f32,
    pub ui_scale: f32,
    pub shader_enabled: bool,
    pub chat_open: bool,
    pub chat_backend: ChatBackend,
    pub agy_available: bool,
    pub gemini_key_available: bool,
    pub chat_busy: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pending_permission: Option<PendingPermission>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub active_session_id: Option<String>,
    pub saved_session_count: usize,
    pub nordic_station: String,
    pub watch: WatchSchedule,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub busy_status: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub banner: Option<BannerMessage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pinned_plate: Option<PinnedPlate>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub selected_candidate_id: Option<String>,
    pub queue_count: usize,
    pub human_notes: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub space_weather_summary: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub dsn_summary: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seismo_summary: Option<serde_json::Value>,
    pub recent_log: Vec<String>,
}

/// Typed control command accepted on `POST /command` (from `astro_hud_control` MCP or local scripts).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum HudControlCommand {
    FocusTab {
        tab: String,
    },
    SetMode {
        compact: Option<bool>,
        always_on_top: Option<bool>,
        opacity: Option<f32>,
        shader_enabled: Option<bool>,
        chat_open: Option<bool>,
        ui_scale: Option<f32>,
    },
    PinImage {
        path: String,
        title: Option<String>,
        subtitle: Option<String>,
    },
    PostBanner {
        level: Option<String>,
        message: String,
    },
    ClearBanner,
    RefreshNow {
        target: Option<String>,
    },
    SetStation {
        station: String,
    },
    InspectFink {
        object_id: String,
    },
    HuntTess {
        tic_id: String,
        sector: Option<u32>,
        bin_minutes: Option<f64>,
    },
    Crossmatch {
        ra_deg: f64,
        dec_deg: f64,
        radius_arcsec: Option<f64>,
    },
    ScheduleWatch {
        space_weather_secs: Option<u64>,
        dsn_secs: Option<u64>,
        seismo_secs: Option<u64>,
    },
}

/// Actions dispatched from either the GUI or the loopback HTTP bridge to the background worker.
#[derive(Debug, Clone)]
pub enum HudAction {
    RefreshAll,
    RefreshSpaceWeather,
    RefreshDsn,
    RefreshSeismo,
    RefreshQueue,
    SetStation(String),
    InspectFink(String),
    HuntTess {
        tic_id: String,
        sector: Option<u32>,
        bin_minutes: f64,
    },
    Crossmatch {
        ra_deg: f64,
        dec_deg: f64,
        radius_arcsec: f64,
    },
    ApplyCommand(HudControlCommand),
    Quit,
}

/// 64-byte `#[repr(C)]` GPU uniform block for `shaders/heliosphere.wgsl`.
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct HelioUniforms {
    /// `(time_secs, bz_south_norm, wind_norm, kp_norm)`
    pub time_solar: [f32; 4],
    /// `(dbdt_norm, seismo_norm, dsn_active_norm, alert_level_0_4)`
    pub earth_dsn: [f32; 4],
    /// `(opacity_0_1, compact_0_or_1, pulse_0_1, hover_0_1)`
    pub ui_state: [f32; 4],
    /// `(width_px, height_px, 0.0, 0.0)`
    pub viewport: [f32; 4],
}

impl HelioUniforms {
    pub fn from_snapshot(
        snap: &HudSnapshot,
        time_secs: f32,
        width: f32,
        height: f32,
        pulse: f32,
        hover: f32,
    ) -> Self {
        let bz_south = snap
            .space_weather
            .as_ref()
            .and_then(|s| {
                s.min_bz_60m_nt
                    .or_else(|| s.latest_mag.as_ref().map(|m| m.bz_gsm_nt))
            })
            .map(|bz| ((-bz).max(0.0) / 18.0).clamp(0.0, 1.0) as f32)
            .unwrap_or(0.08);
        let wind = snap
            .space_weather
            .as_ref()
            .and_then(|s| s.latest_plasma.as_ref().map(|p| p.speed_kms))
            .map(|v| ((v - 250.0).max(0.0) / 500.0).clamp(0.0, 1.0) as f32)
            .unwrap_or(0.2);
        let kp = snap
            .space_weather
            .as_ref()
            .and_then(|s| s.latest_kp.as_ref().map(|k| k.kp))
            .map(|k| (k / 9.0).clamp(0.0, 1.0) as f32)
            .unwrap_or(0.15);
        let dbdt = snap
            .space_weather
            .as_ref()
            .and_then(|s| s.magnetometer.as_ref().map(|m| m.max_abs_db_dt_60m_nt_min))
            .map(|d| (d / 40.0).clamp(0.0, 1.0) as f32)
            .unwrap_or(0.05);
        let seismo = snap
            .seismo
            .as_ref()
            .and_then(|s| s.waveform.as_ref().map(|w| w.max_sta_lta_ratio))
            .map(|r| ((r - 1.0).max(0.0) / 6.0).clamp(0.0, 1.0) as f32)
            .unwrap_or(0.1);
        let dsn = snap
            .telemetry
            .as_ref()
            .and_then(|t| t.dsn.as_ref())
            .map(|d| (d.active_links.len() as f32 / 15.0).clamp(0.0, 1.0))
            .unwrap_or(0.2);
        let alert = snap
            .space_weather
            .as_ref()
            .map(|s| match s.alert_level {
                SpaceWeatherAlertLevel::Quiet => 0.0,
                SpaceWeatherAlertLevel::Unsettled => 1.0,
                SpaceWeatherAlertLevel::AuroraWatch => 2.0,
                SpaceWeatherAlertLevel::SubstormAlert => 3.0,
                SpaceWeatherAlertLevel::SevereGeomagneticStorm => 4.0,
            })
            .unwrap_or(0.0);

        Self {
            time_solar: [time_secs, bz_south, wind, kp],
            earth_dsn: [dbdt, seismo, dsn, alert],
            ui_state: [
                snap.opacity.clamp(0.35, 1.0),
                if snap.compact_mode { 1.0 } else { 0.0 },
                pulse.clamp(0.0, 1.0),
                hover.clamp(0.0, 1.0),
            ],
            viewport: [width.max(1.0), height.max(1.0), 0.0, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn helio_uniforms_is_exact_64_bytes() {
        assert_eq!(std::mem::size_of::<HelioUniforms>(), 64);
        assert_eq!(std::mem::align_of::<HelioUniforms>(), 4);
    }

    #[test]
    fn hud_control_command_round_trips_json() {
        let raw = r#"{"op":"pin_image","path":"/tmp/ztf.png","title":"ZTF26aclervq"}"#;
        let cmd: HudControlCommand = serde_json::from_str(raw).unwrap();
        match cmd {
            HudControlCommand::PinImage { path, title, .. } => {
                assert_eq!(path, "/tmp/ztf.png");
                assert_eq!(title.as_deref(), Some("ZTF26aclervq"));
            }
            _ => panic!("unexpected variant"),
        }
        assert_eq!(HudTab::parse_str("sky_plate"), Some(HudTab::SkyPlate));
    }
}
