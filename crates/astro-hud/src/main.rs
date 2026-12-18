//! `astro-hud` — OS main-thread launcher for ApexAstro-RS Mission HUD & loopback control bridge.
//!
//! Deliberately avoids `#[tokio::main]` so `eframe::run_native` owns the OS main thread
//! (required by Wayland, macOS, and Windows), while background Tokio worker threads drive
//! live astronomy telemetry and the `127.0.0.1:7420` agent bridge.

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use anyhow::Result;
use astro_hud::{
    run_hud_native, spawn_chat_worker, spawn_hud_worker, spawn_loopback_bridge, HudLaunchConfig,
    HudSnapshot,
};
use clap::Parser;
use tokio::sync::mpsc;

#[derive(Parser)]
#[command(
    name = "astro-hud",
    version,
    about = "Native GPU SolarHam floating widget, Mission Control Console & two-way agent HUD for ApexAstro-RS"
)]
struct HudCli {
    /// Override data directory (defaults to APEX_ASTRO_DATA_DIR or ~/.apex-astro)
    #[arg(long, env = "APEX_ASTRO_DATA_DIR")]
    data_dir: Option<PathBuf>,

    /// Start in compact always-on-top SolarHam floating widget mode
    #[arg(long, default_value_t = false)]
    compact: bool,

    /// Loopback HTTP port for two-way agent control (`astro_hud_control`)
    #[arg(long, env = "ASTRO_HUD_PORT", default_value_t = 7420)]
    port: u16,

    /// Initial Nordic INTERMAGNET magnetometer station (`ABK`, `SOD`, `NUR`, `LER`)
    #[arg(long, default_value = "ABK")]
    station: String,

    /// Initial background opacity (0.35 .. 1.0)
    #[arg(long, default_value_t = 0.92)]
    opacity: f32,

    /// Initial UI zoom factor (0.85 .. 1.50; default 1.05 for comfortable readability)
    #[arg(long, default_value_t = 1.05)]
    scale: f32,

    /// Disable the 60fps WGSL GPU shader (use zero-GPU pure-egui vector fallback)
    #[arg(long, default_value_t = false)]
    no_shader: bool,

    /// Disable always-on-top window level on startup
    #[arg(long, default_value_t = false)]
    no_top: bool,
}

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_writer(std::io::stderr)
        .init();

    let cli = HudCli::parse();
    let data_dir = cli
        .data_dir
        .unwrap_or_else(astro_core::tier::default_data_dir);
    std::fs::create_dir_all(&data_dir)?;

    let snapshot = Arc::new(Mutex::new(HudSnapshot {
        compact_mode: cli.compact,
        always_on_top: !cli.no_top,
        opacity: cli.opacity.clamp(0.35, 1.0),
        ui_scale: cli.scale.clamp(0.85, 1.50),
        shader_enabled: !cli.no_shader,
        nordic_station: cli.station.trim().to_ascii_uppercase(),
        ..Default::default()
    }));

    let (action_tx, action_rx) = mpsc::channel(64);
    let (chat_tx, chat_rx) = mpsc::channel(32);
    let workspace_dir = std::env::current_dir().unwrap_or_else(|_| data_dir.clone());

    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .worker_threads(3)
        .build()?;

    let bound_port = rt.block_on(async {
        let addr =
            spawn_loopback_bridge(cli.port, Arc::clone(&snapshot), action_tx.clone()).await?;
        spawn_hud_worker(
            data_dir.clone(),
            Arc::clone(&snapshot),
            action_rx,
            action_tx.clone(),
        );
        spawn_chat_worker(
            data_dir,
            workspace_dir,
            addr.port(),
            Arc::clone(&snapshot),
            chat_rx,
        );
        Ok::<u16, anyhow::Error>(addr.port())
    })?;

    let config = HudLaunchConfig {
        compact_mode: cli.compact,
        always_on_top: !cli.no_top,
        shader_enabled: !cli.no_shader,
        opacity: cli.opacity.clamp(0.35, 1.0),
        bridge_port: bound_port,
        title: "ApexAstro-RS Mission HUD".into(),
    };

    run_hud_native(snapshot, action_tx, chat_tx, config)
}
