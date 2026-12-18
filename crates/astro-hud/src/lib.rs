//! `astro-hud` — Native GPU SolarHam floating widget, Mission Control Console, and
//! two-way loopback agent bridge (`127.0.0.1:7420`) for `ApexAstro-RS`.

pub mod app;
pub mod bridge;
pub mod shader_widget;
pub mod state;
pub mod worker;

pub use app::{run_hud_native, AstroHudApp, HudLaunchConfig};
pub use bridge::spawn_loopback_bridge;
pub use state::{
    BannerMessage, HelioUniforms, HudAction, HudControlCommand, HudPublicState, HudSnapshot,
    HudTab, PinnedPlate, TessHuntView, WatchSchedule,
};
pub use worker::spawn_hud_worker;
