//! Frameless transparent SolarHam floating HUD & 5-tab Mission Control Console (`eframe::App`).

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use astro_ingest::SpaceWeatherAlertLevel;
use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, Frame, Layout, Margin, Pos2, Rect, RichText,
    ScrollArea, Sense, Stroke, TextureHandle, TextureOptions, Vec2, ViewportBuilder,
    ViewportCommand, WindowLevel,
};
use tokio::sync::mpsc;

use crate::shader_widget::{paint_heliosphere, HelioWgpuPipeline};
use crate::state::{HudAction, HudSnapshot, HudTab, PinnedPlate};

const COMPACT_SIZE: Vec2 = Vec2::new(384.0, 232.0);
const CONSOLE_SIZE: Vec2 = Vec2::new(1180.0, 740.0);

/// Startup options for `astro-hud`.
#[derive(Debug, Clone)]
pub struct HudLaunchConfig {
    pub compact_mode: bool,
    pub always_on_top: bool,
    pub shader_enabled: bool,
    pub opacity: f32,
    pub bridge_port: u16,
    pub title: String,
}

impl Default for HudLaunchConfig {
    fn default() -> Self {
        Self {
            compact_mode: false,
            always_on_top: true,
            shader_enabled: true,
            opacity: 0.90,
            bridge_port: 7420,
            title: "ApexAstro-RS Mission HUD".into(),
        }
    }
}

/// Interactive native GPU HUD application implementing `eframe::App`.
pub struct AstroHudApp {
    snapshot: Arc<Mutex<HudSnapshot>>,
    action_tx: mpsc::Sender<HudAction>,
    has_wgpu_pipeline: bool,
    bridge_port: u16,
    start_time: Instant,
    last_window_size: Vec2,
    last_always_on_top: bool,
    last_pulse_rev: u64,
    pulse_until: Option<Instant>,
    loaded_plate_path: Option<String>,
    loaded_plate_tex: Option<TextureHandle>,
    loaded_plate_err: Option<String>,
    fink_input: String,
    tess_tic_input: String,
    tess_sector_input: String,
    note_draft: String,
    quit_sent: bool,
}

impl AstroHudApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        snapshot: Arc<Mutex<HudSnapshot>>,
        action_tx: mpsc::Sender<HudAction>,
        config: HudLaunchConfig,
    ) -> Self {
        let has_wgpu_pipeline = if let Some(render_state) = cc.wgpu_render_state.as_ref() {
            HelioWgpuPipeline::register(render_state);
            true
        } else {
            false
        };

        configure_telemetry_theme(&cc.egui_ctx);

        let initial_size = if config.compact_mode {
            COMPACT_SIZE
        } else {
            CONSOLE_SIZE
        };

        Self {
            snapshot,
            action_tx,
            has_wgpu_pipeline,
            bridge_port: config.bridge_port,
            start_time: Instant::now(),
            last_window_size: initial_size,
            last_always_on_top: config.always_on_top,
            last_pulse_rev: 0,
            pulse_until: None,
            loaded_plate_path: None,
            loaded_plate_tex: None,
            loaded_plate_err: None,
            fink_input: "ZTF26aclervq".into(),
            tess_tic_input: "25155310".into(),
            tess_sector_input: "27".into(),
            note_draft: String::new(),
            quit_sent: false,
        }
    }

    fn send_action(&self, action: HudAction) {
        let _ = self.action_tx.try_send(action);
    }

    fn ensure_plate_texture(&mut self, ctx: &egui::Context, plate: Option<&PinnedPlate>) {
        let desired = plate.map(|p| p.path.as_str());
        if self.loaded_plate_path.as_deref() == desired {
            return;
        }
        self.loaded_plate_path = desired.map(str::to_string);
        self.loaded_plate_tex = None;
        self.loaded_plate_err = None;

        let Some(path_str) = desired else {
            return;
        };
        match load_png_as_color_image(Path::new(path_str)) {
            Ok(img) => {
                let tex =
                    ctx.load_texture(format!("sky_plate:{path_str}"), img, TextureOptions::LINEAR);
                self.loaded_plate_tex = Some(tex);
            }
            Err(e) => {
                self.loaded_plate_err = Some(format!("Could not load '{path_str}': {e}"));
            }
        }
    }
}

impl eframe::App for AstroHudApp {
    fn clear_color(&self, _visuals: &egui::Visuals) -> [f32; 4] {
        [0.0, 0.0, 0.0, 0.0]
    }

    fn update(&mut self, ctx: &egui::Context, _frame: &mut eframe::Frame) {
        let snap = {
            let g = self.snapshot.lock().unwrap();
            g.clone()
        };

        // Sync window size & always-on-top if changed by user or remote agent command
        let target_size = if snap.compact_mode {
            COMPACT_SIZE
        } else {
            CONSOLE_SIZE
        };
        if (target_size - self.last_window_size).length() > 1.0 {
            self.last_window_size = target_size;
            ctx.send_viewport_cmd(ViewportCommand::InnerSize(target_size));
        }
        if snap.always_on_top != self.last_always_on_top {
            self.last_always_on_top = snap.always_on_top;
            ctx.send_viewport_cmd(ViewportCommand::WindowLevel(if snap.always_on_top {
                WindowLevel::AlwaysOnTop
            } else {
                WindowLevel::Normal
            }));
        }

        if snap.alert_pulse_rev != self.last_pulse_rev {
            self.last_pulse_rev = snap.alert_pulse_rev;
            self.pulse_until = Some(Instant::now() + Duration::from_secs(6));
        }
        let pulse = self
            .pulse_until
            .and_then(|until| until.checked_duration_since(Instant::now()))
            .map(|rem| (rem.as_secs_f32() / 6.0).clamp(0.0, 1.0))
            .unwrap_or(0.0);

        self.ensure_plate_texture(ctx, snap.pinned_plate.as_ref());

        let time_secs = self.start_time.elapsed().as_secs_f32();
        let panel_alpha = (snap.opacity.clamp(0.35, 1.0) * 245.0) as u8;

        if snap.compact_mode {
            self.render_compact_widget(ctx, &snap, time_secs, pulse, panel_alpha);
        } else {
            self.render_mission_console(ctx, &snap, time_secs, pulse, panel_alpha);
        }

        // Smooth 30fps animation when GPU shader is active, featherweight 4fps when vector/idle
        let delay = if snap.shader_enabled && self.has_wgpu_pipeline {
            Duration::from_millis(33)
        } else {
            Duration::from_millis(250)
        };
        ctx.request_repaint_after(delay);
    }

    fn on_exit(&mut self) {
        if !self.quit_sent {
            self.quit_sent = true;
            self.send_action(HudAction::Quit);
        }
    }
}

impl AstroHudApp {
    /// Compact frameless always-on-top SolarHam floating HUD widget (`384 × 232 px`).
    fn render_compact_widget(
        &mut self,
        ctx: &egui::Context,
        snap: &HudSnapshot,
        time_secs: f32,
        pulse: f32,
        _panel_alpha: u8,
    ) {
        let frame = Frame::NONE
            .fill(Color32::TRANSPARENT)
            .corner_radius(CornerRadius::same(12))
            .stroke(Stroke::new(
                1.2_f32,
                alert_color(snap.space_weather.as_ref().map(|s| s.alert_level))
                    .linear_multiply(0.75),
            ));

        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            let full_rect = ui.max_rect();
            paint_heliosphere(
                ui,
                full_rect,
                snap,
                time_secs,
                pulse,
                0.0,
                self.has_wgpu_pipeline,
            );

            // Drag handle across top bar
            let drag_rect =
                Rect::from_min_size(full_rect.min, Vec2::new(full_rect.width() - 120.0, 28.0));
            let drag_resp = ui.interact(drag_rect, ui.id().with("compact_drag"), Sense::drag());
            if drag_resp.drag_started() {
                ctx.send_viewport_cmd(ViewportCommand::StartDrag);
            }

            ui.scope_builder(
                egui::UiBuilder::new().max_rect(full_rect.shrink(10.0)),
                |ui| {
                    ui.horizontal(|ui| {
                        let lvl = snap
                            .space_weather
                            .as_ref()
                            .map(|s| s.alert_level)
                            .unwrap_or(SpaceWeatherAlertLevel::Quiet);
                        ui.label(RichText::new("●").color(alert_color(Some(lvl))).size(13.0));
                        ui.label(
                            RichText::new("APEX-ASTRO HUD")
                                .monospace()
                                .strong()
                                .color(Color32::from_rgb(215, 240, 255))
                                .size(12.5),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("✕").on_hover_text("Quit HUD").clicked() {
                                self.quit_sent = true;
                                self.send_action(HudAction::Quit);
                                ctx.send_viewport_cmd(ViewportCommand::Close);
                            }
                            if ui
                                .small_button("⤢")
                                .on_hover_text("Expand Mission Control Console")
                                .clicked()
                            {
                                self.snapshot.lock().unwrap().compact_mode = false;
                            }
                            if ui
                                .small_button(if snap.always_on_top { "📌" } else { "○" })
                                .on_hover_text("Toggle Always-On-Top")
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.always_on_top = !g.always_on_top;
                            }
                            if ui
                                .small_button("↻")
                                .on_hover_text("Refresh All Feeds")
                                .clicked()
                            {
                                self.send_action(HudAction::RefreshAll);
                            }
                        });
                    });

                    ui.add_space(4.0);

                    // Row 1: SolarHam L1 + Nordic Mag strip
                    let bz_s = snap
                        .space_weather
                        .as_ref()
                        .and_then(|s| s.latest_mag.as_ref())
                        .map(|m| format!("{:+.1}nT", m.bz_gsm_nt))
                        .unwrap_or_else(|| "--".into());
                    let v_s = snap
                        .space_weather
                        .as_ref()
                        .and_then(|s| s.latest_plasma.as_ref())
                        .map(|p| format!("{:.0}km/s", p.speed_kms))
                        .unwrap_or_else(|| "--".into());
                    let kp_s = snap
                        .space_weather
                        .as_ref()
                        .and_then(|s| s.latest_kp.as_ref())
                        .map(|k| format!("{:.1}", k.kp))
                        .unwrap_or_else(|| "--".into());
                    let mag_s = snap
                        .space_weather
                        .as_ref()
                        .and_then(|s| s.magnetometer.as_ref())
                        .map(|g| {
                            format!(
                                "{} ΔH:{:+.0} | dB/dt:{:.1}",
                                g.station, g.delta_h_nt, g.max_abs_db_dt_60m_nt_min
                            )
                        })
                        .unwrap_or_else(|| format!("{} --", snap.nordic_station));

                    compact_metric_row(
                        ui,
                        "L1 SOLAR",
                        &format!("Bz {bz_s}  V {v_s}  Kp {kp_s}"),
                        Color32::from_rgb(70, 235, 175),
                    );
                    compact_metric_row(ui, "NORDIC  ", &mag_s, Color32::from_rgb(95, 205, 255));

                    // Row 2: NASA DSN top active lock
                    let dsn_s = snap
                        .telemetry
                        .as_ref()
                        .and_then(|t| t.dsn.as_ref())
                        .map(|d| {
                            let highlight = d
                                .active_links
                                .iter()
                                .find(|l| l.spacecraft == "VGR1" || l.spacecraft == "JWST")
                                .or_else(|| d.active_links.first());
                            match highlight {
                                Some(l) => format!(
                                    "{} {} {}-band {} ({} locks)",
                                    l.dish,
                                    l.spacecraft,
                                    l.band,
                                    l.power_dbm
                                        .map(|p| format!("{p:.0}dBm"))
                                        .unwrap_or_default(),
                                    d.active_links.len()
                                ),
                                None => format!("{} dishes standby", d.total_dishes),
                            }
                        })
                        .unwrap_or_else(|| "polling DSN...".into());
                    compact_metric_row(ui, "NASA DSN", &dsn_s, Color32::from_rgb(255, 196, 85));

                    // Row 3: Kongsberg Seismo + Queue count
                    let seis_s = snap
                        .seismo
                        .as_ref()
                        .and_then(|s| s.waveform.as_ref())
                        .map(|w| {
                            format!(
                                "{} {:.1}σ STA/LTA:{:.2} | Q:{}",
                                w.station,
                                w.peak_sigma,
                                w.max_sta_lta_ratio,
                                snap.candidates.len()
                            )
                        })
                        .unwrap_or_else(|| format!("KONO -- | Q:{}", snap.candidates.len()));
                    compact_metric_row(ui, "SEISMO  ", &seis_s, Color32::from_rgb(190, 155, 255));

                    if let Some(banner) = &snap.banner {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!("▸ {}", banner.message))
                                .monospace()
                                .size(10.5)
                                .color(Color32::from_rgb(255, 215, 95)),
                        );
                    }

                    // Bottom micro-controls: opacity slider + shader toggle + loopback badge
                    ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                        ui.horizontal(|ui| {
                            let mut op = snap.opacity;
                            ui.label(
                                RichText::new("α")
                                    .monospace()
                                    .size(10.5)
                                    .color(Color32::from_rgb(140, 175, 200)),
                            );
                            if ui
                                .add(
                                    egui::Slider::new(&mut op, 0.35..=1.0)
                                        .show_value(false)
                                        .max_decimals(2),
                                )
                                .changed()
                            {
                                self.snapshot.lock().unwrap().opacity = op;
                            }
                            let mut sh = snap.shader_enabled;
                            if ui
                                .checkbox(&mut sh, RichText::new("GPU").monospace().size(10.5))
                                .changed()
                            {
                                self.snapshot.lock().unwrap().shader_enabled = sh;
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!(":{}", self.bridge_port))
                                        .monospace()
                                        .size(10.0)
                                        .color(Color32::from_rgb(95, 165, 130)),
                                );
                            });
                        });
                    });
                },
            );
        });
    }

    /// Full 5-tab spacecraft-telemetry Mission Control Console (`1180 × 740 px`).
    fn render_mission_console(
        &mut self,
        ctx: &egui::Context,
        snap: &HudSnapshot,
        time_secs: f32,
        pulse: f32,
        panel_alpha: u8,
    ) {
        let bg = Color32::from_rgba_unmultiplied(10, 15, 26, panel_alpha);
        let frame = Frame::NONE
            .fill(bg)
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(38, 76, 108)));

        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            // Top WGSL Heliosphere Telemetry Banner (draggable!)
            let header_rect =
                Rect::from_min_size(ui.max_rect().min, Vec2::new(ui.max_rect().width(), 64.0));
            paint_heliosphere(
                ui,
                header_rect,
                snap,
                time_secs,
                pulse,
                0.0,
                self.has_wgpu_pipeline,
            );
            let drag_zone = Rect::from_min_size(
                header_rect.min,
                Vec2::new(header_rect.width() - 340.0, 32.0),
            );
            if ui
                .interact(drag_zone, ui.id().with("console_drag"), Sense::drag())
                .drag_started()
            {
                ctx.send_viewport_cmd(ViewportCommand::StartDrag);
            }

            ui.scope_builder(
                egui::UiBuilder::new().max_rect(header_rect.shrink2(Vec2::new(12.0, 6.0))),
                |ui| {
                    ui.horizontal(|ui| {
                        let lvl = snap
                            .space_weather
                            .as_ref()
                            .map(|s| s.alert_level)
                            .unwrap_or(SpaceWeatherAlertLevel::Quiet);
                        ui.label(RichText::new("●").color(alert_color(Some(lvl))).size(15.0));
                        ui.label(
                            RichText::new("APEXASTRO-RS // MISSION CONTROL HUD")
                                .monospace()
                                .strong()
                                .size(15.0)
                                .color(Color32::from_rgb(220, 245, 255)),
                        );
                        ui.label(
                            RichText::new(format!(
                                "[{} | 127.0.0.1:{}]",
                                lvl.as_str().to_uppercase(),
                                self.bridge_port
                            ))
                            .monospace()
                            .size(11.0)
                            .color(alert_color(Some(lvl))),
                        );

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.button("✕").on_hover_text("Quit HUD").clicked() {
                                self.quit_sent = true;
                                self.send_action(HudAction::Quit);
                                ctx.send_viewport_cmd(ViewportCommand::Close);
                            }
                            if ui
                                .button("⤡ Widget")
                                .on_hover_text("Switch to Compact Always-On-Top SolarHam Widget")
                                .clicked()
                            {
                                self.snapshot.lock().unwrap().compact_mode = true;
                            }
                            if ui
                                .button(if snap.always_on_top {
                                    "📌 Top"
                                } else {
                                    "○ Top"
                                })
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.always_on_top = !g.always_on_top;
                            }
                            let mut sh = snap.shader_enabled;
                            if ui
                                .checkbox(&mut sh, RichText::new("WGSL").monospace().size(11.0))
                                .changed()
                            {
                                self.snapshot.lock().unwrap().shader_enabled = sh;
                            }
                            let mut op = snap.opacity;
                            if ui
                                .add(
                                    egui::Slider::new(&mut op, 0.40..=1.0)
                                        .show_value(false)
                                        .max_decimals(2),
                                )
                                .on_hover_text("Window Opacity")
                                .changed()
                            {
                                self.snapshot.lock().unwrap().opacity = op;
                            }
                            if ui.button("↻ Sync").clicked() {
                                self.send_action(HudAction::RefreshAll);
                            }
                        });
                    });

                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        for tab in [
                            HudTab::Helio,
                            HudTab::Dsn,
                            HudTab::SkyPlate,
                            HudTab::Tess,
                            HudTab::Watch,
                        ] {
                            let active = snap.active_tab == tab;
                            let btn = egui::Button::new(
                                RichText::new(tab.label()).monospace().size(11.5).color(
                                    if active {
                                        Color32::from_rgb(10, 18, 28)
                                    } else {
                                        Color32::from_rgb(185, 220, 240)
                                    },
                                ),
                            )
                            .fill(if active {
                                Color32::from_rgb(65, 220, 185)
                            } else {
                                Color32::from_rgba_unmultiplied(16, 28, 46, 190)
                            });
                            if ui.add(btn).clicked() {
                                self.snapshot.lock().unwrap().active_tab = tab;
                            }
                        }
                        if let Some(busy) = &snap.busy_status {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("⏳ {busy}"))
                                        .monospace()
                                        .size(11.0)
                                        .color(Color32::from_rgb(255, 200, 90)),
                                );
                            });
                        }
                    });
                },
            );

            ui.allocate_space(Vec2::new(ui.available_width(), 68.0));

            // Optional Agent / Alert Banner strip
            if let Some(banner) = &snap.banner {
                let b_col = match banner.level.as_str() {
                    "alert" => Color32::from_rgb(255, 85, 105),
                    "watch" => Color32::from_rgb(255, 195, 70),
                    _ => Color32::from_rgb(75, 220, 245),
                };
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(24, 34, 52, 220))
                    .stroke(Stroke::new(1.0_f32, b_col))
                    .inner_margin(Margin::symmetric(10, 5))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "[{} · {}] {}",
                                    banner.level.to_uppercase(),
                                    banner.posted_at_utc,
                                    banner.message
                                ))
                                .monospace()
                                .size(11.5)
                                .color(b_col),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("clear").clicked() {
                                    self.snapshot.lock().unwrap().banner = None;
                                }
                            });
                        });
                    });
                ui.add_space(4.0);
            }

            // Main tab viewport
            Frame::NONE
                .inner_margin(Margin::symmetric(12, 6))
                .show(ui, |ui| match snap.active_tab {
                    HudTab::Helio => self.render_tab_helio(ui, snap),
                    HudTab::Dsn => self.render_tab_dsn(ui, snap),
                    HudTab::SkyPlate => self.render_tab_sky_plate(ui, snap),
                    HudTab::Tess => self.render_tab_tess(ui, snap),
                    HudTab::Watch => self.render_tab_watch(ui, snap),
                });
        });
    }

    fn render_tab_helio(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            // Left: SolarHam L1 Solar Wind & Nordic Magnetometer
            card_frame().show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, "SOLAR WIND L1 & FENNOSCANDIA MAGNETOMETER");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        for st in ["ABK", "SOD", "NUR", "LER"] {
                            let selected = snap.nordic_station == st;
                            if ui
                                .selectable_label(selected, RichText::new(st).monospace().size(11.0))
                                .clicked()
                                && !selected
                            {
                                self.send_action(HudAction::SetStation(st.to_string()));
                            }
                        }
                    });
                });
                ui.separator();

                if let Some(sw) = &snap.space_weather {
                    ui.horizontal_wrapped(|ui| {
                        let bz = sw.latest_mag.as_ref().map(|m| m.bz_gsm_nt).unwrap_or(0.0);
                        let bz_col = if bz <= -10.0 {
                            Color32::from_rgb(255, 85, 110)
                        } else if bz <= -5.0 {
                            Color32::from_rgb(255, 195, 70)
                        } else {
                            Color32::from_rgb(75, 235, 175)
                        };
                        kpi_box(ui, "IMF Bz (GSM)", &format!("{bz:+.2} nT"), bz_col);
                        kpi_box(
                            ui,
                            "60m Min Bz",
                            &sw.min_bz_60m_nt
                                .map(|v| format!("{v:+.2} nT"))
                                .unwrap_or_else(|| "--".into()),
                            Color32::from_rgb(130, 210, 255),
                        );
                        kpi_box(
                            ui,
                            "Solar Wind V",
                            &sw.latest_plasma
                                .as_ref()
                                .map(|p| format!("{:.0} km/s", p.speed_kms))
                                .unwrap_or_else(|| "--".into()),
                            Color32::from_rgb(255, 200, 90),
                        );
                        kpi_box(
                            ui,
                            "Planetary Kp",
                            &sw.latest_kp
                                .as_ref()
                                .map(|k| format!("{:.2}", k.kp))
                                .unwrap_or_else(|| "--".into()),
                            Color32::from_rgb(190, 160, 255),
                        );
                    });

                    ui.add_space(8.0);
                    if let Some(g) = &sw.magnetometer {
                        ui.label(
                            RichText::new(format!(
                                "Station {} — {} ({:.2}°N)",
                                g.station, g.station_name, g.latitude_deg
                            ))
                            .monospace()
                            .strong()
                            .color(Color32::from_rgb(165, 225, 255)),
                        );
                        ui.label(
                            RichText::new(format!(
                                "  H = {:.1} nT (baseline {:.1} nT, ΔH = {:+.1} nT)\n  latest dB/dt = {:+.2} nT/min | 60m max |dB/dt| = {:.2} nT/min\n  samples = {} | latest = {}",
                                g.latest_h_nt,
                                g.baseline_h_nt,
                                g.delta_h_nt,
                                g.latest_db_dt_nt_min,
                                g.max_abs_db_dt_60m_nt_min,
                                g.n_samples,
                                g.latest_time_utc
                            ))
                            .monospace()
                            .size(11.5),
                        );
                    }
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new(format!(
                            "Alert Tier: {} | Kiosk Aurora Trigger: {} | Surprise: {:.3}",
                            sw.alert_level.as_str().to_uppercase(),
                            sw.kiosk_alert_recommended,
                            sw.surprise
                        ))
                        .monospace()
                        .size(11.5)
                        .color(alert_color(Some(sw.alert_level))),
                    );
                    if !sw.flags.is_empty() {
                        ui.label(
                            RichText::new(format!("Flags: {:?}", sw.flags))
                                .monospace()
                                .size(11.0)
                                .color(Color32::from_rgb(255, 200, 90)),
                        );
                    }
                } else {
                    ui.label(RichText::new("Polling NOAA SWPC & BGS INTERMAGNET...").monospace());
                }
            });

            // Right: Live Kongsberg Norway Seismograph + Recent Nordic Quakes
            card_frame().show(&mut cols[1], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, "KONGSBERG NORWAY (IU.KONO.00.BHZ) & FDSN SEISMO");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("↻ Poll").clicked() {
                            self.send_action(HudAction::RefreshSeismo);
                        }
                    });
                });
                ui.separator();

                // Real-time vector seismograph trace
                draw_signal_plot(
                    ui,
                    &snap.seismo_trace,
                    155.0,
                    "IU.KONO.00.BHZ (60s STEIM-2 z-sigma)",
                    Color32::from_rgb(175, 145, 255),
                    Some((-6.0, 6.0)),
                );

                ui.add_space(6.0);
                if let Some(seismo) = &snap.seismo {
                    if let Some(w) = &seismo.waveform {
                        ui.label(
                            RichText::new(format!(
                                "Samples: {} @ {:.0}Hz (enc={}) | Peak: {:.2}σ @ +{:.1}s | STA/LTA: {:.2} | Shockwave: {}",
                                w.n_samples,
                                w.sample_rate_hz,
                                w.encoding,
                                w.peak_sigma,
                                w.peak_offset_secs,
                                w.max_sta_lta_ratio,
                                w.shockwave_detected
                            ))
                            .monospace()
                            .size(11.0)
                            .color(if w.shockwave_detected {
                                Color32::from_rgb(255, 95, 110)
                            } else {
                                Color32::from_rgb(145, 225, 195)
                            }),
                        );
                    }
                    ui.add_space(6.0);
                    ui.label(
                        RichText::new("Recent Nordic/Fennoscandia FDSN Events:")
                            .monospace()
                            .strong()
                            .size(11.5),
                    );
                    ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                        for e in &seismo.events {
                            ui.label(
                                RichText::new(format!(
                                    "[{}] {} | M={} ({}) | {}",
                                    e.catalog,
                                    &e.time_utc[..e.time_utc.len().min(19)],
                                    e.magnitude
                                        .map(|m| format!("{m:.2}"))
                                        .unwrap_or_else(|| "?".into()),
                                    e.event_type,
                                    e.location_name
                                ))
                                .monospace()
                                .size(11.0),
                            );
                        }
                    });
                } else {
                    ui.label(RichText::new("Decoding live Kongsberg miniSEED...").monospace());
                }
            });
        });
    }

    fn render_tab_dsn(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, "NASA DEEP SPACE NETWORK — LIVE DISH LOCKS");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("↻ Poll").clicked() {
                            self.send_action(HudAction::RefreshDsn);
                        }
                    });
                });
                ui.separator();

                if let Some(dsn) = snap.telemetry.as_ref().and_then(|t| t.dsn.as_ref()) {
                    ui.label(
                        RichText::new(format!(
                            "Stations: {:?} | Dishes: {} | Active Locks: {}",
                            dsn.stations_seen,
                            dsn.total_dishes,
                            dsn.active_links.len()
                        ))
                        .monospace()
                        .size(11.5)
                        .color(Color32::from_rgb(130, 215, 255)),
                    );
                    ui.add_space(6.0);
                    ScrollArea::vertical().max_height(460.0).show(ui, |ui| {
                        for l in &dsn.active_links {
                            let rate = l
                                .data_rate_bps
                                .map(|r| {
                                    if r < 1000.0 {
                                        format!("{r:.0} bps")
                                    } else {
                                        format!("{:.1} kbps", r / 1000.0)
                                    }
                                })
                                .unwrap_or_else(|| "n/a".into());
                            let pwr = l
                                .power_dbm
                                .map(|p| format!("{p:.0} dBm"))
                                .unwrap_or_else(|| "n/a".into());
                            let craft_col = if l.spacecraft == "VGR1" || l.spacecraft == "VGR2" {
                                Color32::from_rgb(255, 200, 75)
                            } else if !l.flags.is_empty() {
                                Color32::from_rgb(255, 140, 110)
                            } else {
                                Color32::from_rgb(80, 235, 185)
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{:9} {:5}", l.station, l.dish))
                                        .monospace()
                                        .size(11.0)
                                        .color(Color32::from_rgb(140, 175, 200)),
                                );
                                ui.label(
                                    RichText::new(format!("{:6}", l.spacecraft))
                                        .monospace()
                                        .strong()
                                        .size(11.5)
                                        .color(craft_col),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{:8} {}-band | {:>10} | {:>8}",
                                        l.direction, l.band, rate, pwr
                                    ))
                                    .monospace()
                                    .size(11.0),
                                );
                            });
                            // Visual carrier strength meter (-170 dBm .. -80 dBm)
                            if let Some(p) = l.power_dbm {
                                if l.direction == "downlink" {
                                    let norm = ((p + 175.0) / 95.0).clamp(0.05, 1.0) as f32;
                                    let (bar_rect, _) = ui.allocate_exact_size(
                                        Vec2::new(ui.available_width().min(420.0), 4.0),
                                        Sense::hover(),
                                    );
                                    ui.painter().rect_filled(
                                        bar_rect,
                                        2.0,
                                        Color32::from_rgb(22, 34, 52),
                                    );
                                    let fill = Rect::from_min_size(
                                        bar_rect.min,
                                        Vec2::new(bar_rect.width() * norm, bar_rect.height()),
                                    );
                                    ui.painter().rect_filled(fill, 2.0, craft_col);
                                }
                            }
                            ui.add_space(3.0);
                        }
                        if !dsn.standby_targets.is_empty() {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!(
                                    "Standby / Pre-lock: {:?}",
                                    dsn.standby_targets
                                ))
                                .monospace()
                                .size(10.5)
                                .color(Color32::from_rgb(130, 155, 175)),
                            );
                        }
                    });
                } else {
                    ui.label(
                        RichText::new("Polling eyes.nasa.gov/dsn/data/dsn.xml...").monospace(),
                    );
                }
            });

            card_frame().show(&mut cols[1], |ui| {
                section_title(ui, "SATNOGS OPEN GROUND-STATION PASSES");
                ui.separator();
                if let Some(tel) = &snap.telemetry {
                    ScrollArea::vertical().max_height(490.0).show(ui, |ui| {
                        for o in &tel.satnogs {
                            ui.label(
                                RichText::new(format!(
                                    "OBS #{} | NORAD {:?} | {}",
                                    o.id, o.norad_cat_id, o.station_name
                                ))
                                .monospace()
                                .strong()
                                .size(11.5)
                                .color(Color32::from_rgb(145, 220, 255)),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "  status={} | max_el={:?}° | tx={:?} {:?}",
                                    o.status, o.max_altitude_deg, o.transmitter, o.flags
                                ))
                                .monospace()
                                .size(10.5),
                            );
                            ui.add_space(4.0);
                        }
                    });
                }
            });
        });
    }

    fn render_tab_sky_plate(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            // Left: GPU-Textured Sky Plate Viewer + Live Fink Inspect Bar
            card_frame().show(&mut cols[0], |ui| {
                section_title(ui, "GPU SKY PLATE INSPECTOR (ZTF TRIPLETS & CUTOUTS)");
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Fink ZTF ID:").monospace().size(11.0));
                    ui.add(egui::TextEdit::singleline(&mut self.fink_input).desired_width(150.0));
                    if ui.button("🔭 Inspect Live").clicked() && !self.fink_input.trim().is_empty() {
                        self.send_action(HudAction::InspectFink(self.fink_input.trim().to_string()));
                    }
                });
                ui.separator();

                if let Some(plate) = &snap.pinned_plate {
                    ui.label(
                        RichText::new(format!("{}  [{}]", plate.title, plate.pinned_at_utc))
                            .monospace()
                            .strong()
                            .size(13.0)
                            .color(Color32::from_rgb(75, 235, 190)),
                    );
                    ui.label(
                        RichText::new(&plate.subtitle)
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(185, 210, 230)),
                    );
                    ui.add_space(6.0);

                    if let Some(tex) = &self.loaded_plate_tex {
                        let avail = ui.available_width().max(120.0);
                        let sz = tex.size_vec2();
                        let scale = (avail / sz.x.max(1.0)).min(340.0 / sz.y.max(1.0));
                        ui.image((tex.id(), sz * scale));
                    } else if let Some(err) = &self.loaded_plate_err {
                        ui.label(
                            RichText::new(err)
                                .monospace()
                                .color(Color32::from_rgb(255, 110, 120)),
                        );
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&plate.path)
                            .monospace()
                            .size(9.5)
                            .color(Color32::from_rgb(115, 145, 165)),
                    );
                } else {
                    ui.label(
                        RichText::new("No sky plate pinned yet. Click any candidate on the right or inspect a live ZTF ID above!")
                            .monospace()
                            .size(11.5),
                    );
                }

                if let Some(xm) = &snap.last_crossmatch {
                    ui.add_space(8.0);
                    ui.separator();
                    ui.label(
                        RichText::new(format!(
                            "Crossmatch {} -> {:?} ({}/{} catalogs)",
                            xm.query_coord.to_sexagesimal(),
                            xm.verdict,
                            xm.catalogs_succeeded.len(),
                            xm.catalogs_queried.len()
                        ))
                        .monospace()
                        .strong()
                        .size(11.0)
                        .color(Color32::from_rgb(255, 205, 85)),
                    );
                    for m in xm.matches.iter().take(5) {
                        let z_s = m.redshift.map(|z| format!(" z={z:.5}")).unwrap_or_default();
                        ui.label(
                            RichText::new(format!(
                                "  [{}] {} ({}) sep={:.2}\"{}",
                                m.catalog, m.identifier, m.object_type, m.separation_arcsec, z_s
                            ))
                            .monospace()
                            .size(10.5),
                        );
                    }
                }
            });

            // Right: Live SQLite Triage Queue Browser
            card_frame().show(&mut cols[1], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, &format!("LOCAL TRIAGE QUEUE ({} CANDIDATES)", snap.candidates.len()));
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("↻ DB").clicked() {
                            self.send_action(HudAction::RefreshQueue);
                        }
                    });
                });
                ui.separator();

                ScrollArea::vertical().max_height(500.0).show(ui, |ui| {
                    for c in snap.candidates.iter().take(40) {
                        let selected = snap.selected_candidate_id.as_deref() == Some(&c.source_id);
                        let has_art = !c.artifact_paths.is_empty();
                        ui.horizontal(|ui| {
                            let badge = if has_art { "🖼" } else { "•" };
                            let label = format!(
                                "{badge} [{:.3}] {} ({})",
                                c.score.surprise,
                                c.source_id,
                                c.domain.as_str()
                            );
                            if ui
                                .selectable_label(selected, RichText::new(label).monospace().size(11.0))
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.selected_candidate_id = Some(c.source_id.clone());
                                if let Some(art) = c.artifact_paths.first() {
                                    g.pinned_plate = Some(PinnedPlate {
                                        path: art.clone(),
                                        title: c.source_id.clone(),
                                        subtitle: c.summary.clone(),
                                        pinned_at_utc: chrono::Utc::now()
                                            .format("%H:%M:%S UTC")
                                            .to_string(),
                                    });
                                }
                            }
                            if let Some(coord) = c.coord {
                                if ui.small_button("XM").on_hover_text("Crossmatch SIMBAD+Gaia+NED").clicked() {
                                    self.send_action(HudAction::Crossmatch {
                                        ra_deg: coord.ra_deg,
                                        dec_deg: coord.dec_deg,
                                        radius_arcsec: 15.0,
                                    });
                                }
                            }
                        });
                        ui.label(
                            RichText::new(format!("   {}", c.summary))
                                .monospace()
                                .size(9.5)
                                .color(Color32::from_rgb(135, 160, 180)),
                        );
                    }
                });
            });
        });
    }

    fn render_tab_tess(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        card_frame().show(ui, |ui| {
            section_title(ui, "PURE-RUST NASA MAST TESS PDCSAP_FLUX LIGHT-CURVE HUNTER");
            ui.horizontal(|ui| {
                ui.label(RichText::new("TIC ID:").monospace().size(11.5));
                ui.add(egui::TextEdit::singleline(&mut self.tess_tic_input).desired_width(130.0));
                ui.label(RichText::new("Sector (opt):").monospace().size(11.5));
                ui.add(egui::TextEdit::singleline(&mut self.tess_sector_input).desired_width(60.0));
                if ui.button("🪐 Hunt MAST FITS (Rust)").clicked()
                    && !self.tess_tic_input.trim().is_empty()
                {
                    let sec = self.tess_sector_input.trim().parse::<u32>().ok();
                    self.send_action(HudAction::HuntTess {
                        tic_id: self.tess_tic_input.trim().to_string(),
                        sector: sec,
                        bin_minutes: 15.0,
                    });
                }
                if ui.small_button("Preset: WASP-126 b").clicked() {
                    self.tess_tic_input = "25155310".into();
                    self.tess_sector_input = "27".into();
                    self.send_action(HudAction::HuntTess {
                        tic_id: "25155310".into(),
                        sector: Some(27),
                        bin_minutes: 15.0,
                    });
                }
            });
            ui.separator();

            if let Some(hunt) = &snap.tess_hunt {
                ui.label(
                    RichText::new(format!(
                        "{} | Sector {:?} | {} raw -> {} binned ({:.0}m) | σ = {:.1} ppm | {} dip(s) | Peak SNR = {:.2} | Surprise = {:.3}",
                        hunt.product.tic_id,
                        hunt.product.sector,
                        hunt.n_raw_cadences,
                        hunt.triage.n_points,
                        hunt.bin_minutes,
                        hunt.triage.robust_sigma * 1e6,
                        hunt.triage.single_transit_dips.len(),
                        hunt.triage.score.snr,
                        hunt.triage.score.surprise
                    ))
                    .monospace()
                    .strong()
                    .size(11.5)
                    .color(Color32::from_rgb(75, 235, 190)),
                );
                ui.add_space(6.0);
                draw_signal_plot(
                    ui,
                    &hunt.plot_points,
                    220.0,
                    "Normalized PDCSAP_FLUX vs BTJD (minimum-preserving bucket plot)",
                    Color32::from_rgb(75, 225, 255),
                    None,
                );
                ui.add_space(8.0);
                ScrollArea::vertical().max_height(180.0).show(ui, |ui| {
                    for d in &hunt.triage.single_transit_dips {
                        ui.label(
                            RichText::new(format!(
                                "  DIP BTJD [{:.4} .. {:.4}] | dur={:.4}d | depth={:.0} ppm | peak={:.2}σ ({} pts)",
                                d.start_time,
                                d.end_time,
                                d.duration_days,
                                d.depth_fraction * 1e6,
                                d.peak_sigma,
                                d.num_points
                            ))
                            .monospace()
                            .size(11.0)
                            .color(Color32::from_rgb(255, 205, 85)),
                        );
                    }
                });
            } else {
                ui.label(
                    RichText::new("Click 'Preset: WASP-126 b' or enter any TESS Input Catalog ID to fetch & triage raw NASA MAST FITS in ~2s of pure Rust.")
                        .monospace()
                        .size(11.5),
                );
            }
        });
    }

    fn render_tab_watch(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                section_title(ui, "AUTO-WATCH SCHEDULER & HUMAN CO-OP NOTES");
                ui.separator();
                let mut w = snap.watch.clone();
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Space Weather (s):").monospace().size(11.0));
                    changed |= ui
                        .add(egui::DragValue::new(&mut w.space_weather_secs).range(0..=3600))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("NASA DSN (s):     ").monospace().size(11.0));
                    changed |= ui
                        .add(egui::DragValue::new(&mut w.dsn_secs).range(0..=3600))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Seismo KONO (s):  ").monospace().size(11.0));
                    changed |= ui
                        .add(egui::DragValue::new(&mut w.seismo_secs).range(0..=3600))
                        .changed();
                });
                if changed {
                    self.snapshot.lock().unwrap().watch = w;
                }

                ui.add_space(10.0);
                ui.label(
                    RichText::new("Shared Co-Op Notes (readable by CASTOR via astro_hud_control):")
                        .monospace()
                        .strong()
                        .size(11.0)
                        .color(Color32::from_rgb(130, 215, 255)),
                );
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.note_draft).desired_width(340.0));
                    if ui.button("+ Pin Note").clicked() && !self.note_draft.trim().is_empty() {
                        let note = self.note_draft.trim().to_string();
                        self.note_draft.clear();
                        let mut g = self.snapshot.lock().unwrap();
                        g.human_notes.insert(0, note.clone());
                        g.human_notes.truncate(20);
                        g.push_log(format!("Human pinned note: {note}"));
                    }
                });
                for n in &snap.human_notes {
                    ui.label(RichText::new(format!("  • {n}")).monospace().size(11.0));
                }
            });

            card_frame().show(&mut cols[1], |ui| {
                section_title(
                    ui,
                    &format!(
                        "LIVE TELEMETRY & AGENT BRIDGE LOG (127.0.0.1:{})",
                        self.bridge_port
                    ),
                );
                ui.separator();
                ScrollArea::vertical().max_height(480.0).show(ui, |ui| {
                    for line in &snap.event_log {
                        ui.label(RichText::new(line).monospace().size(10.5));
                    }
                });
            });
        });
    }
}

fn compact_metric_row(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.label(
            RichText::new(label)
                .monospace()
                .size(10.5)
                .color(Color32::from_rgb(140, 175, 200)),
        );
        ui.label(
            RichText::new(value)
                .monospace()
                .strong()
                .size(11.0)
                .color(color),
        );
    });
}

fn section_title(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .monospace()
            .strong()
            .size(12.0)
            .color(Color32::from_rgb(115, 225, 245)),
    );
}

fn kpi_box(ui: &mut egui::Ui, title: &str, value: &str, color: Color32) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 26, 44, 210))
        .corner_radius(CornerRadius::same(6))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(35, 62, 92)))
        .inner_margin(Margin::symmetric(10, 6))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(title)
                        .monospace()
                        .size(9.5)
                        .color(Color32::from_rgb(140, 170, 195)),
                );
                ui.label(
                    RichText::new(value)
                        .monospace()
                        .strong()
                        .size(14.0)
                        .color(color),
                );
            });
        });
}

fn card_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(12, 20, 34, 215))
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(32, 60, 88)))
        .inner_margin(Margin::same(10))
}

fn alert_color(level: Option<SpaceWeatherAlertLevel>) -> Color32 {
    match level.unwrap_or(SpaceWeatherAlertLevel::Quiet) {
        SpaceWeatherAlertLevel::Quiet => Color32::from_rgb(65, 225, 165),
        SpaceWeatherAlertLevel::Unsettled => Color32::from_rgb(95, 200, 255),
        SpaceWeatherAlertLevel::AuroraWatch => Color32::from_rgb(255, 200, 70),
        SpaceWeatherAlertLevel::SubstormAlert => Color32::from_rgb(255, 115, 65),
        SpaceWeatherAlertLevel::SevereGeomagneticStorm => Color32::from_rgb(255, 65, 95),
    }
}

fn draw_signal_plot(
    ui: &mut egui::Ui,
    points: &[(f64, f64)],
    height: f32,
    caption: &str,
    line_color: Color32,
    fixed_y: Option<(f64, f64)>,
) {
    let (rect, _) = ui.allocate_exact_size(Vec2::new(ui.available_width(), height), Sense::hover());
    let painter = ui.painter_at(rect);
    painter.rect_filled(rect, 6.0, Color32::from_rgb(8, 13, 24));
    painter.rect_stroke(
        rect,
        6.0,
        Stroke::new(1.0_f32, Color32::from_rgb(30, 56, 82)),
        egui::StrokeKind::Inside,
    );

    painter.text(
        rect.left_top() + Vec2::new(8.0, 5.0),
        egui::Align2::LEFT_TOP,
        caption,
        egui::FontId::monospace(10.0),
        Color32::from_rgb(135, 170, 195),
    );

    if points.len() < 2 {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "awaiting signal...",
            egui::FontId::monospace(11.0),
            Color32::from_rgb(100, 130, 155),
        );
        return;
    }

    let inner = rect.shrink2(Vec2::new(10.0, 22.0));
    let x_min = points.first().unwrap().0;
    let x_max = points.last().unwrap().0.max(x_min + 1e-6);
    let (y_min, y_max) = match fixed_y {
        Some(b) => b,
        None => {
            let lo = points.iter().map(|p| p.1).fold(f64::INFINITY, f64::min);
            let hi = points.iter().map(|p| p.1).fold(f64::NEG_INFINITY, f64::max);
            let pad = ((hi - lo) * 0.12).max(1e-4);
            (lo - pad, hi + pad)
        }
    };
    let y_span = (y_max - y_min).max(1e-6);

    // Midline guide
    let mid_y = inner.center().y;
    painter.line_segment(
        [
            Pos2::new(inner.left(), mid_y),
            Pos2::new(inner.right(), mid_y),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(60, 100, 135, 65)),
    );

    let mapped: Vec<Pos2> = points
        .iter()
        .map(|&(x, y)| {
            let fx = ((x - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
            let fy = ((y - y_min) / y_span).clamp(0.0, 1.0) as f32;
            Pos2::new(
                inner.left() + fx * inner.width(),
                inner.bottom() - fy * inner.height(),
            )
        })
        .collect();
    painter.add(egui::Shape::line(mapped, Stroke::new(1.4_f32, line_color)));
}

fn load_png_as_color_image(path: &Path) -> Result<ColorImage> {
    let img = image::open(path)?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    Ok(ColorImage::from_rgba_unmultiplied(size, img.as_raw()))
}

fn configure_telemetry_theme(ctx: &egui::Context) {
    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(10, 15, 26, 235);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.override_text_color = Some(Color32::from_rgb(208, 228, 242));
    ctx.set_visuals(visuals);
}

/// Launch the native GPU `astro-hud` window on the OS main thread.
pub fn run_hud_native(
    snapshot: Arc<Mutex<HudSnapshot>>,
    action_tx: mpsc::Sender<HudAction>,
    config: HudLaunchConfig,
) -> Result<()> {
    let initial_size = if config.compact_mode {
        COMPACT_SIZE
    } else {
        CONSOLE_SIZE
    };
    let mut viewport = ViewportBuilder::default()
        .with_title(config.title.clone())
        .with_inner_size(initial_size)
        .with_decorations(false)
        .with_transparent(true)
        .with_resizable(true);
    if config.always_on_top {
        viewport = viewport.with_window_level(WindowLevel::AlwaysOnTop);
    }

    let options = eframe::NativeOptions {
        viewport,
        renderer: eframe::Renderer::Wgpu,
        ..Default::default()
    };

    eframe::run_native(
        &config.title.clone(),
        options,
        Box::new(move |cc| Ok(Box::new(AstroHudApp::new(cc, snapshot, action_tx, config)))),
    )
    .map_err(|e| anyhow::anyhow!("eframe native launch failed: {e}"))
}
