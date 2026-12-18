//! Frameless transparent SolarHam floating HUD, 5-tab Mission Control Console,
//! and onboard CASTOR Astronomer Chat drawer (`eframe::App`).

use std::path::Path;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use astro_ingest::SpaceWeatherAlertLevel;
use eframe::egui::{
    self, Align, Color32, ColorImage, CornerRadius, FontData, FontDefinitions, FontFamily, FontId,
    Frame, Layout, Margin, Pos2, Rect, RichText, ScrollArea, Sense, Stroke, TextStyle,
    TextureHandle, TextureOptions, Vec2, ViewportBuilder, ViewportCommand, WindowLevel,
};
use tokio::sync::mpsc;

use crate::chat::{ChatBackend, ChatCommand};
use crate::markdown::{render_markdown, BOLD_FONT_FAMILY};
use crate::shader_widget::{paint_heliosphere, HelioWgpuPipeline};
use crate::state::{HudAction, HudSnapshot, HudTab, PinnedPlate};

const COMPACT_SIZE: Vec2 = Vec2::new(476.0, 296.0);
const CONSOLE_SIZE_NO_CHAT: Vec2 = Vec2::new(1120.0, 820.0);
const CONSOLE_SIZE_WITH_CHAT: Vec2 = Vec2::new(1420.0, 840.0);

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
            opacity: 0.92,
            bridge_port: 7420,
            title: "ApexAstro-RS Mission HUD".into(),
        }
    }
}

/// Interactive native GPU HUD application implementing `eframe::App`.
pub struct AstroHudApp {
    snapshot: Arc<Mutex<HudSnapshot>>,
    action_tx: mpsc::Sender<HudAction>,
    chat_tx: mpsc::Sender<ChatCommand>,
    has_wgpu_pipeline: bool,
    bridge_port: u16,
    start_time: Instant,
    last_compact_mode: bool,
    last_chat_open: bool,
    last_always_on_top: bool,
    last_ui_scale: f32,
    last_pulse_rev: u64,
    pulse_until: Option<Instant>,
    loaded_plate_path: Option<String>,
    loaded_plate_tex: Option<TextureHandle>,
    loaded_plate_err: Option<String>,
    fink_input: String,
    tess_tic_input: String,
    tess_sector_input: String,
    note_draft: String,
    chat_draft: String,
    chat_wide: bool,
    chat_history_open: bool,
    chat_composer_focused: bool,
    last_composer_h: f32,
    quit_sent: bool,
}

impl AstroHudApp {
    pub fn new(
        cc: &eframe::CreationContext<'_>,
        snapshot: Arc<Mutex<HudSnapshot>>,
        action_tx: mpsc::Sender<HudAction>,
        chat_tx: mpsc::Sender<ChatCommand>,
        config: HudLaunchConfig,
    ) -> Self {
        let has_wgpu_pipeline = if let Some(render_state) = cc.wgpu_render_state.as_ref() {
            HelioWgpuPipeline::register(render_state);
            true
        } else {
            false
        };

        configure_readable_telemetry_theme(&cc.egui_ctx);

        let (initial_scale, initial_chat_open) = {
            let g = snapshot.lock().unwrap();
            (g.ui_scale, g.chat_open)
        };
        cc.egui_ctx.set_zoom_factor(initial_scale);

        Self {
            snapshot,
            action_tx,
            chat_tx,
            has_wgpu_pipeline,
            bridge_port: config.bridge_port,
            start_time: Instant::now(),
            last_compact_mode: config.compact_mode,
            last_chat_open: initial_chat_open,
            last_always_on_top: config.always_on_top,
            last_ui_scale: initial_scale,
            last_pulse_rev: 0,
            pulse_until: None,
            loaded_plate_path: None,
            loaded_plate_tex: None,
            loaded_plate_err: None,
            fink_input: "ZTF26aclervq".into(),
            tess_tic_input: "25155310".into(),
            tess_sector_input: "27".into(),
            note_draft: String::new(),
            chat_draft: String::new(),
            chat_wide: false,
            chat_history_open: false,
            chat_composer_focused: false,
            last_composer_h: 56.0,
            quit_sent: false,
        }
    }

    fn send_action(&self, action: HudAction) {
        let _ = self.action_tx.try_send(action);
    }

    fn send_chat(&self, cmd: ChatCommand) {
        let _ = self.chat_tx.try_send(cmd);
    }

    fn submit_chat_prompt(&mut self, text: String, backend: ChatBackend) {
        let trimmed = text.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        self.send_chat(ChatCommand::SendPrompt {
            text: trimmed,
            backend,
        });
    }

    fn trigger_quit(&mut self, ctx: &egui::Context) {
        if !self.quit_sent {
            self.quit_sent = true;
            self.send_action(HudAction::Quit);
            self.send_chat(ChatCommand::Shutdown);
        }
        ctx.send_viewport_cmd(ViewportCommand::Close);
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

        // Live UI zoom factor (readable 40+ friendly scaling)
        if (snap.ui_scale - self.last_ui_scale).abs() > 0.005 {
            self.last_ui_scale = snap.ui_scale;
            ctx.set_zoom_factor(snap.ui_scale.clamp(0.85, 1.50));
        }

        // Resize cleanly when toggling Compact Widget <-> Mission Console or Chat Drawer
        if snap.compact_mode != self.last_compact_mode
            || (!snap.compact_mode && snap.chat_open != self.last_chat_open)
        {
            self.last_compact_mode = snap.compact_mode;
            self.last_chat_open = snap.chat_open;
            let target_size = if snap.compact_mode {
                COMPACT_SIZE
            } else if snap.chat_open {
                CONSOLE_SIZE_WITH_CHAT
            } else {
                CONSOLE_SIZE_NO_CHAT
            };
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

        let delay = if snap.shader_enabled && self.has_wgpu_pipeline {
            Duration::from_millis(33)
        } else if snap.chat_busy {
            Duration::from_millis(80)
        } else {
            Duration::from_millis(250)
        };
        ctx.request_repaint_after(delay);
    }

    fn on_exit(&mut self) {
        if !self.quit_sent {
            self.quit_sent = true;
            self.send_action(HudAction::Quit);
            self.send_chat(ChatCommand::Shutdown);
        }
    }
}

impl AstroHudApp {
    /// Compact frameless always-on-top SolarHam floating HUD widget (`476 x 296 px`).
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
                1.4_f32,
                alert_color(snap.space_weather.as_ref().map(|s| s.alert_level))
                    .linear_multiply(0.80),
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

            // Drag handle across top bar (excluding right-hand buttons)
            let drag_rect =
                Rect::from_min_size(full_rect.min, Vec2::new(full_rect.width() - 220.0, 34.0));
            let drag_resp = ui.interact(drag_rect, ui.id().with("compact_drag"), Sense::drag());
            if drag_resp.drag_started() {
                ctx.send_viewport_cmd(ViewportCommand::StartDrag);
            }

            ui.scope_builder(
                egui::UiBuilder::new().max_rect(full_rect.shrink(12.0)),
                |ui| {
                    ui.horizontal(|ui| {
                        let lvl = snap
                            .space_weather
                            .as_ref()
                            .map(|s| s.alert_level)
                            .unwrap_or(SpaceWeatherAlertLevel::Quiet);
                        draw_status_led(ui, alert_color(Some(lvl)), 5.5);
                        ui.label(
                            RichText::new("APEX-ASTRO")
                                .strong()
                                .color(Color32::from_rgb(228, 246, 255))
                                .size(15.5),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if close_x_button(ui, true).clicked() {
                                self.trigger_quit(ctx);
                            }
                            if ui
                                .add(pill_button(
                                    "Console",
                                    false,
                                    Color32::from_rgb(65, 210, 185),
                                ))
                                .on_hover_text("Expand Mission Control Console")
                                .clicked()
                            {
                                self.snapshot.lock().unwrap().compact_mode = false;
                            }
                            if ui
                                .add(pill_button(
                                    "PIN",
                                    snap.always_on_top,
                                    Color32::from_rgb(90, 195, 255),
                                ))
                                .on_hover_text("Toggle Always-On-Top")
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.always_on_top = !g.always_on_top;
                            }
                            if ui
                                .add(pill_button("SYNC", false, Color32::from_rgb(160, 210, 240)))
                                .on_hover_text("Refresh All Live Feeds")
                                .clicked()
                            {
                                self.send_action(HudAction::RefreshAll);
                            }
                        });
                    });

                    ui.add_space(6.0);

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
                                "{}  dH {:+.0} nT  |  dB/dt {:.1}",
                                g.station, g.delta_h_nt, g.max_abs_db_dt_60m_nt_min
                            )
                        })
                        .unwrap_or_else(|| format!("{} --", snap.nordic_station));

                    compact_metric_row(
                        ui,
                        "SOLAR",
                        &format!("Bz {bz_s}   V {v_s}   Kp {kp_s}"),
                        Color32::from_rgb(80, 240, 180),
                    );
                    compact_metric_row(ui, "NORDIC", &mag_s, Color32::from_rgb(105, 212, 255));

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
                    compact_metric_row(ui, "DSN", &dsn_s, Color32::from_rgb(255, 204, 92));

                    // Row 3: Kongsberg Seismo + Queue count
                    let seis_s = snap
                        .seismo
                        .as_ref()
                        .and_then(|s| s.waveform.as_ref())
                        .map(|w| {
                            format!(
                                "{} {:.1}s  STA/LTA {:.2}  |  Queue: {}",
                                w.station,
                                w.peak_sigma,
                                w.max_sta_lta_ratio,
                                snap.candidates.len()
                            )
                        })
                        .unwrap_or_else(|| format!("KONO --  |  Queue: {}", snap.candidates.len()));
                    compact_metric_row(ui, "SEISMO", &seis_s, Color32::from_rgb(198, 165, 255));

                    if let Some(banner) = &snap.banner {
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!("> {}", banner.message))
                                .size(13.0)
                                .color(Color32::from_rgb(255, 220, 105)),
                        );
                    }

                    // Bottom bar: opacity + shader + Ask CASTOR quick-expand
                    ui.with_layout(Layout::bottom_up(Align::LEFT), |ui| {
                        ui.horizontal(|ui| {
                            let mut op = snap.opacity;
                            ui.label(
                                RichText::new("Op")
                                    .size(12.5)
                                    .color(Color32::from_rgb(155, 190, 215)),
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
                                .checkbox(&mut sh, RichText::new("GPU").size(12.5))
                                .changed()
                            {
                                self.snapshot.lock().unwrap().shader_enabled = sh;
                            }
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui
                                    .add(pill_button(
                                        "Ask CASTOR",
                                        true,
                                        Color32::from_rgb(65, 220, 185),
                                    ))
                                    .on_hover_text("Expand Console & open CASTOR Astronomer Chat")
                                    .clicked()
                                {
                                    let mut g = self.snapshot.lock().unwrap();
                                    g.compact_mode = false;
                                    g.chat_open = true;
                                }
                                ui.label(
                                    RichText::new(format!(":{}", self.bridge_port))
                                        .monospace()
                                        .size(12.0)
                                        .color(Color32::from_rgb(110, 185, 145)),
                                );
                            });
                        });
                    });
                },
            );
        });
    }

    /// Full 5-tab Mission Control Console + Collapsible Right-Hand CASTOR Comms Drawer.
    fn render_mission_console(
        &mut self,
        ctx: &egui::Context,
        snap: &HudSnapshot,
        time_secs: f32,
        pulse: f32,
        panel_alpha: u8,
    ) {
        let bg = Color32::from_rgba_unmultiplied(10, 15, 26, panel_alpha);

        // Collapsible right-hand CASTOR Astronomer Chat Drawer (Slim 400px | Wide 640px)
        if snap.chat_open {
            let chat_frame = Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(12, 19, 33, panel_alpha))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(38, 76, 108)))
                .inner_margin(Margin::same(12));
            let panel_id = if self.chat_wide {
                "castor_comms_panel_wide"
            } else {
                "castor_comms_panel_slim"
            };
            let default_w = if self.chat_wide { 640.0 } else { 400.0 };
            egui::SidePanel::right(panel_id)
                .resizable(true)
                .default_width(default_w)
                .width_range(320.0..=820.0)
                .frame(chat_frame)
                .show(ctx, |ui| {
                    self.render_castor_chat_drawer(ui, snap);
                });
        }

        let frame = Frame::NONE
            .fill(bg)
            .corner_radius(CornerRadius::same(10))
            .stroke(Stroke::new(1.0_f32, Color32::from_rgb(38, 76, 108)));

        egui::CentralPanel::default().frame(frame).show(ctx, |ui| {
            // Top WGSL Heliosphere Telemetry Banner (draggable!)
            let header_height = 84.0;
            let header_rect = Rect::from_min_size(
                ui.max_rect().min,
                Vec2::new(ui.max_rect().width(), header_height),
            );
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
                Vec2::new((header_rect.width() - 560.0).max(160.0), 38.0),
            );
            if ui
                .interact(drag_zone, ui.id().with("console_drag"), Sense::drag())
                .drag_started()
            {
                ctx.send_viewport_cmd(ViewportCommand::StartDrag);
            }

            ui.scope_builder(
                egui::UiBuilder::new().max_rect(header_rect.shrink2(Vec2::new(14.0, 8.0))),
                |ui| {
                    // Top Row: Title + Status Badge + Controls (with unmistakable red [X])
                    ui.horizontal(|ui| {
                        let lvl = snap
                            .space_weather
                            .as_ref()
                            .map(|s| s.alert_level)
                            .unwrap_or(SpaceWeatherAlertLevel::Quiet);
                        draw_status_led(ui, alert_color(Some(lvl)), 6.0);
                        ui.label(
                            RichText::new("APEXASTRO-RS")
                                .strong()
                                .size(17.5)
                                .color(Color32::from_rgb(235, 248, 255)),
                        );
                        ui.label(
                            RichText::new(format!(
                                "{}  |  127.0.0.1:{}",
                                lvl.as_str().to_uppercase(),
                                self.bridge_port
                            ))
                            .monospace()
                            .size(12.5)
                            .color(alert_color(Some(lvl))),
                        );

                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if close_x_button(ui, false).clicked() {
                                self.trigger_quit(ctx);
                            }
                            if ui
                                .add(pill_button(
                                    "Widget",
                                    false,
                                    Color32::from_rgb(130, 200, 240),
                                ))
                                .on_hover_text("Shrink to Compact Always-On-Top SolarHam Widget")
                                .clicked()
                            {
                                self.snapshot.lock().unwrap().compact_mode = true;
                            }
                            if ui
                                .add(pill_button(
                                    "CHAT",
                                    snap.chat_open,
                                    Color32::from_rgb(65, 220, 185),
                                ))
                                .on_hover_text("Toggle Onboard CASTOR Astronomer Chat Drawer")
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.chat_open = !g.chat_open;
                            }
                            if ui
                                .add(pill_button(
                                    "PIN",
                                    snap.always_on_top,
                                    Color32::from_rgb(95, 195, 255),
                                ))
                                .on_hover_text("Toggle Always-On-Top Window")
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.always_on_top = !g.always_on_top;
                            }
                            // Live Font / UI Zoom controls (A- / A+)
                            if ui
                                .add(pill_button("A+", false, Color32::from_rgb(175, 215, 245)))
                                .on_hover_text("Increase Text & UI Size")
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.ui_scale = (g.ui_scale + 0.08).clamp(0.85, 1.50);
                            }
                            ui.label(
                                RichText::new(format!("{:.0}%", snap.ui_scale * 100.0))
                                    .monospace()
                                    .size(12.0)
                                    .color(Color32::from_rgb(175, 205, 225)),
                            );
                            if ui
                                .add(pill_button("A-", false, Color32::from_rgb(175, 215, 245)))
                                .on_hover_text("Decrease Text & UI Size")
                                .clicked()
                            {
                                let mut g = self.snapshot.lock().unwrap();
                                g.ui_scale = (g.ui_scale - 0.08).clamp(0.85, 1.50);
                            }
                            let mut sh = snap.shader_enabled;
                            if ui
                                .checkbox(&mut sh, RichText::new("GPU").size(13.0))
                                .on_hover_text("Toggle 60fps WGSL Heliosphere Shader")
                                .changed()
                            {
                                self.snapshot.lock().unwrap().shader_enabled = sh;
                            }
                            if ui
                                .add(pill_button("SYNC", false, Color32::from_rgb(160, 210, 240)))
                                .on_hover_text("Refresh Space Weather, DSN, Seismo & Queue")
                                .clicked()
                            {
                                self.send_action(HudAction::RefreshAll);
                            }
                        });
                    });

                    ui.add_space(6.0);

                    // Bottom Header Row: Navigation Tabs + Live Busy Indicator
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
                                RichText::new(tab.label())
                                    .strong()
                                    .size(13.5)
                                    .color(if active {
                                        Color32::from_rgb(10, 18, 28)
                                    } else {
                                        Color32::from_rgb(205, 232, 248)
                                    }),
                            )
                            .fill(if active {
                                Color32::from_rgb(65, 225, 188)
                            } else {
                                Color32::from_rgba_unmultiplied(16, 28, 46, 205)
                            })
                            .corner_radius(CornerRadius::same(6));
                            if ui.add(btn).clicked() {
                                self.snapshot.lock().unwrap().active_tab = tab;
                            }
                        }
                        if let Some(busy) = &snap.busy_status {
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                ui.label(
                                    RichText::new(format!("[BUSY] {busy}"))
                                        .size(13.0)
                                        .color(Color32::from_rgb(255, 210, 100)),
                                );
                            });
                        }
                    });
                },
            );

            ui.allocate_space(Vec2::new(ui.available_width(), header_height + 4.0));

            // Optional Agent / Alert Banner strip
            if let Some(banner) = &snap.banner {
                let b_col = match banner.level.as_str() {
                    "alert" => Color32::from_rgb(255, 95, 115),
                    "watch" => Color32::from_rgb(255, 205, 80),
                    _ => Color32::from_rgb(85, 228, 250),
                };
                Frame::NONE
                    .fill(Color32::from_rgba_unmultiplied(22, 34, 54, 230))
                    .stroke(Stroke::new(1.2_f32, b_col))
                    .inner_margin(Margin::symmetric(12, 7))
                    .show(ui, |ui| {
                        ui.horizontal(|ui| {
                            ui.label(
                                RichText::new(format!(
                                    "[{} - {}]  {}",
                                    banner.level.to_uppercase(),
                                    banner.posted_at_utc,
                                    banner.message
                                ))
                                .size(14.0)
                                .color(b_col),
                            );
                            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                if ui.small_button("Dismiss").clicked() {
                                    self.snapshot.lock().unwrap().banner = None;
                                }
                            });
                        });
                    });
                ui.add_space(6.0);
            }

            // Main tab viewport
            Frame::NONE
                .inner_margin(Margin::symmetric(14, 8))
                .show(ui, |ui| match snap.active_tab {
                    HudTab::Helio => self.render_tab_helio(ui, snap),
                    HudTab::Dsn => self.render_tab_dsn(ui, snap),
                    HudTab::SkyPlate => self.render_tab_sky_plate(ui, snap),
                    HudTab::Tess => self.render_tab_tess(ui, snap),
                    HudTab::Watch => self.render_tab_watch(ui, snap),
                });
        });
    }

    /// Onboard CASTOR Astronomer Chat Drawer (`AGY ACP` native piggyback + `Gemini API` fallback).
    fn render_castor_chat_drawer(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.horizontal(|ui| {
            let status_col = if snap.chat_busy {
                Color32::from_rgb(255, 205, 85)
            } else if snap.agy_available || snap.gemini_key_available {
                Color32::from_rgb(70, 235, 180)
            } else {
                Color32::from_rgb(255, 105, 115)
            };
            draw_status_led(ui, status_col, 5.5);
            ui.label(
                RichText::new("CASTOR ASTRONOMER")
                    .strong()
                    .size(16.0)
                    .color(Color32::from_rgb(228, 246, 255)),
            );
            ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                if ui
                    .small_button("New")
                    .on_hover_text("Start a fresh CASTOR conversation")
                    .clicked()
                {
                    self.chat_history_open = false;
                    self.send_chat(ChatCommand::ResetSession);
                }
                let hist_label = format!("Hist ({})", snap.chat_sessions.len());
                if ui
                    .add(pill_button(
                        &hist_label,
                        self.chat_history_open,
                        Color32::from_rgb(185, 160, 255),
                    ))
                    .on_hover_text(
                        "Browse & resume past Astro-CASTOR sessions only (no coding logs)",
                    )
                    .clicked()
                {
                    self.chat_history_open = !self.chat_history_open;
                }
                if ui
                    .add(pill_button(
                        if self.chat_wide { "Slim" } else { "Wide" },
                        self.chat_wide,
                        Color32::from_rgb(110, 200, 255),
                    ))
                    .on_hover_text("Toggle Wide (640px) vs Slim (400px) chat drawer")
                    .clicked()
                {
                    self.chat_wide = !self.chat_wide;
                }
                if snap.chat_busy
                    && ui
                        .small_button("Stop")
                        .on_hover_text("Cancel active ACP turn")
                        .clicked()
                {
                    self.send_chat(ChatCommand::CancelTurn);
                }
            });
        });

        ui.add_space(4.0);

        // Backend switcher (AGY ACP subscription piggyback | Gemini REST API fallback)
        ui.horizontal(|ui| {
            let acp_active = snap.chat_backend == ChatBackend::AgyAcp;
            let acp_label = if snap.agy_available {
                "AGY ACP (Ready)"
            } else {
                "AGY ACP (No CLI)"
            };
            if ui
                .add(pill_button(
                    acp_label,
                    acp_active,
                    Color32::from_rgb(65, 225, 188),
                ))
                .on_hover_text(
                    "Piggyback on your Antigravity (`agy acp`) subscription + all 16 apex-astro MCP tools",
                )
                .clicked()
            {
                self.snapshot.lock().unwrap().chat_backend = ChatBackend::AgyAcp;
            }

            let api_active = snap.chat_backend == ChatBackend::GeminiApi;
            let api_label = if snap.gemini_key_available {
                "Gemini API (Ready)"
            } else {
                "Gemini API"
            };
            if ui
                .add(pill_button(
                    api_label,
                    api_active,
                    Color32::from_rgb(125, 195, 255),
                ))
                .on_hover_text("Direct Gemini REST API fallback using GEMINI_API_KEY / GOOGLE_API_KEY")
                .clicked()
            {
                self.snapshot.lock().unwrap().chat_backend = ChatBackend::GeminiApi;
            }
        });

        ui.add_space(6.0);

        // Quick-ask space-nerd presets
        ui.horizontal_wrapped(|ui| {
            let quick_prompts = [
                (
                    "Aurora?",
                    "Check live space weather and Nordic magnetometers right now. Any aurora chance near Oslo/Abisko tonight?",
                ),
                (
                    "DSN Now",
                    "What spacecraft are currently locked on NASA Deep Space Network dishes? Any Voyager or JWST passes?",
                ),
                (
                    "Top Alerts",
                    "Check our local ApexAstro candidate queue and summarize the top anomalies.",
                ),
                (
                    "Seismo",
                    "Check Kongsberg Norway seismic trace and recent Nordic FDSN events.",
                ),
            ];
            for (label, prompt) in quick_prompts {
                if ui
                    .add_enabled(
                        !snap.chat_busy,
                        egui::Button::new(RichText::new(label).size(12.5))
                            .fill(Color32::from_rgb(24, 38, 60))
                            .corner_radius(CornerRadius::same(5)),
                    )
                    .clicked()
                {
                    self.submit_chat_prompt(prompt.to_string(), snap.chat_backend);
                }
            }
        });

        ui.separator();

        // Optional Astro-Only Session History Picker (replays & resumes via ACP `session/load`)
        if self.chat_history_open {
            Frame::NONE
                .fill(Color32::from_rgb(11, 18, 32))
                .corner_radius(CornerRadius::same(7))
                .stroke(Stroke::new(1.0_f32, Color32::from_rgb(85, 76, 138)))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.horizontal(|ui| {
                        ui.label(
                            RichText::new("ASTRO-CASTOR SESSION HISTORY")
                                .strong()
                                .size(12.5)
                                .color(Color32::from_rgb(198, 175, 255)),
                        );
                        ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                            if ui.small_button("Close").clicked() {
                                self.chat_history_open = false;
                            }
                        });
                    });
                    ui.add_space(4.0);
                    if snap.chat_sessions.is_empty() {
                        ui.label(
                            RichText::new(
                                "No saved Astro sessions yet — start a chat and it will appear here automatically.",
                            )
                            .size(13.0)
                            .color(Color32::from_rgb(155, 182, 204)),
                        );
                    } else {
                        ScrollArea::vertical()
                            .id_salt("castor_history_scroll")
                            .max_height(190.0)
                            .show(ui, |ui| {
                                ui.set_width(ui.available_width());
                                for sess in &snap.chat_sessions {
                                    let is_active = snap.active_session_id.as_deref()
                                        == Some(sess.session_id.as_str());
                                    let row_bg = if is_active {
                                        Color32::from_rgba_unmultiplied(24, 58, 66, 225)
                                    } else {
                                        Color32::from_rgba_unmultiplied(18, 28, 46, 210)
                                    };
                                    let row_border = if is_active {
                                        Color32::from_rgb(65, 225, 188)
                                    } else {
                                        Color32::from_rgb(42, 68, 98)
                                    };
                                    Frame::NONE
                                        .fill(row_bg)
                                        .corner_radius(CornerRadius::same(6))
                                        .stroke(Stroke::new(1.0_f32, row_border))
                                        .inner_margin(Margin::symmetric(8, 6))
                                        .show(ui, |ui| {
                                            ui.set_width(ui.available_width());
                                            ui.horizontal(|ui| {
                                                let title_col = if is_active {
                                                    Color32::from_rgb(95, 242, 200)
                                                } else {
                                                    Color32::from_rgb(225, 240, 252)
                                                };
                                                if ui
                                                    .add_enabled(
                                                        !snap.chat_busy,
                                                        egui::Button::new(
                                                            RichText::new(&sess.title)
                                                                .strong()
                                                                .size(13.5)
                                                                .color(title_col),
                                                        )
                                                        .frame(false),
                                                    )
                                                    .on_hover_text(
                                                        "Resume this Astro session via AGY ACP",
                                                    )
                                                    .clicked()
                                                {
                                                    self.chat_history_open = false;
                                                    self.send_chat(ChatCommand::LoadSession {
                                                        session_id: sess.session_id.clone(),
                                                    });
                                                }
                                                ui.with_layout(
                                                    Layout::right_to_left(Align::Center),
                                                    |ui| {
                                                        if ui
                                                            .small_button("x")
                                                            .on_hover_text(
                                                                "Remove from HUD history list",
                                                            )
                                                            .clicked()
                                                        {
                                                            self.send_chat(
                                                                ChatCommand::DeleteSessionEntry {
                                                                    session_id: sess
                                                                        .session_id
                                                                        .clone(),
                                                                },
                                                            );
                                                        }
                                                    },
                                                );
                                            });
                                            ui.label(
                                                RichText::new(format!(
                                                    "{}  |  {}",
                                                    sess.updated_at_utc, sess.preview
                                                ))
                                                .size(11.5)
                                                .color(Color32::from_rgb(148, 178, 202)),
                                            );
                                        });
                                    ui.add_space(4.0);
                                }
                            });
                    }
                });
            ui.add_space(6.0);
        }

        // Reserve space at bottom for optional permission card + status + auto-expanding composer
        let perm_h = if snap.pending_permission.is_some() {
            102.0
        } else {
            0.0
        };
        let status_h = if snap.chat_status.is_some() {
            26.0
        } else {
            0.0
        };
        let composer_h = self.last_composer_h.clamp(48.0, 276.0);
        let scroll_h = (ui.available_height() - perm_h - status_h - composer_h - 18.0).max(120.0);

        ScrollArea::vertical()
            .id_salt("castor_chat_scroll")
            .max_height(scroll_h)
            .stick_to_bottom(true)
            .show(ui, |ui| {
                ui.set_width(ui.available_width());
                for msg in &snap.chat_messages {
                    let (bg, border, role_label, role_col) = match msg.role.as_str() {
                        "user" => (
                            Color32::from_rgba_unmultiplied(24, 52, 76, 220),
                            Color32::from_rgb(75, 165, 225),
                            "YOU".to_string(),
                            Color32::from_rgb(130, 215, 255),
                        ),
                        "assistant" => (
                            Color32::from_rgba_unmultiplied(18, 30, 48, 230),
                            Color32::from_rgb(55, 180, 150),
                            match &msg.backend {
                                Some(b) => format!("CASTOR  [{b}]"),
                                None => "CASTOR".to_string(),
                            },
                            Color32::from_rgb(80, 238, 190),
                        ),
                        _ => (
                            Color32::from_rgba_unmultiplied(20, 27, 40, 195),
                            Color32::from_rgb(65, 90, 120),
                            "SYSTEM".to_string(),
                            Color32::from_rgb(200, 185, 130),
                        ),
                    };

                    Frame::NONE
                        .fill(bg)
                        .corner_radius(CornerRadius::same(8))
                        .stroke(Stroke::new(1.0_f32, border))
                        .inner_margin(Margin::symmetric(10, 8))
                        .show(ui, |ui| {
                            ui.set_width(ui.available_width());
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(role_label)
                                        .strong()
                                        .size(12.0)
                                        .color(role_col),
                                );
                                ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                                    ui.label(
                                        RichText::new(&msg.timestamp_utc)
                                            .monospace()
                                            .size(11.0)
                                            .color(Color32::from_rgb(135, 160, 182)),
                                    );
                                });
                            });
                            ui.add_space(3.0);
                            let body = if msg.text.is_empty() && msg.role == "assistant" {
                                "..."
                            } else {
                                msg.text.as_str()
                            };
                            if msg.role == "assistant" {
                                render_markdown(ui, body, 14.5);
                            } else {
                                ui.add(
                                    egui::Label::new(
                                        RichText::new(body)
                                            .size(14.5)
                                            .color(Color32::from_rgb(225, 238, 248)),
                                    )
                                    .wrap(),
                                );
                            }
                        });
                    ui.add_space(8.0);
                }
            });

        ui.separator();

        // Interactive inline ACP tool-permission card (e.g. when CASTOR asks to run a shell command)
        if let Some(perm) = &snap.pending_permission {
            Frame::NONE
                .fill(Color32::from_rgba_unmultiplied(46, 36, 16, 235))
                .corner_radius(CornerRadius::same(7))
                .stroke(Stroke::new(1.2_f32, Color32::from_rgb(255, 200, 75)))
                .inner_margin(Margin::symmetric(10, 8))
                .show(ui, |ui| {
                    ui.set_width(ui.available_width());
                    ui.label(
                        RichText::new(format!("Permission requested: {}", perm.tool_name))
                            .strong()
                            .size(13.5)
                            .color(Color32::from_rgb(255, 215, 100)),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(&perm.detail)
                                .monospace()
                                .size(12.5)
                                .color(Color32::from_rgb(235, 240, 248)),
                        )
                        .wrap(),
                    );
                    ui.add_space(4.0);
                    ui.horizontal(|ui| {
                        if ui
                            .add(pill_button("Allow", true, Color32::from_rgb(65, 225, 185)))
                            .clicked()
                        {
                            self.send_chat(ChatCommand::ResolvePermission { allow: true });
                        }
                        if ui
                            .add(pill_button("Deny", true, Color32::from_rgb(215, 72, 86)))
                            .clicked()
                        {
                            self.send_chat(ChatCommand::ResolvePermission { allow: false });
                        }
                    });
                });
            ui.add_space(6.0);
        }

        if let Some(status) = &snap.chat_status {
            ui.label(
                RichText::new(status)
                    .size(12.5)
                    .color(Color32::from_rgb(255, 210, 95)),
            );
            ui.add_space(3.0);
        }

        // Intercept plain Enter while composer is focused so it sends without inserting `\n`;
        // Shift+Enter passes straight through to `TextEdit::multiline` to insert a real newline.
        let send_via_enter = if self.chat_composer_focused && !snap.chat_busy {
            ui.input_mut(|i| {
                if !i.modifiers.shift && !i.modifiers.ctrl && !i.modifiers.alt {
                    i.consume_key(egui::Modifiers::NONE, egui::Key::Enter)
                } else {
                    false
                }
            })
        } else {
            false
        };

        let composer_resp = ui.with_layout(Layout::left_to_right(Align::BOTTOM), |ui| {
            let input_w = (ui.available_width() - 78.0).max(120.0);
            let mut focused = false;
            ScrollArea::vertical()
                .id_salt("castor_composer_scroll")
                .max_height(260.0)
                .show(ui, |ui| {
                    let resp = ui.add_enabled(
                        !snap.chat_busy,
                        egui::TextEdit::multiline(&mut self.chat_draft)
                            .desired_width(input_w)
                            .desired_rows(2)
                            .font(FontId::proportional(14.5))
                            .hint_text("Ask CASTOR... (Enter to send, Shift+Enter for newline)"),
                    );
                    focused = resp.has_focus();
                });
            self.chat_composer_focused = focused;

            let send_clicked = ui
                .add_enabled(
                    !snap.chat_busy && !self.chat_draft.trim().is_empty(),
                    egui::Button::new(
                        RichText::new("Send")
                            .strong()
                            .size(14.0)
                            .color(Color32::from_rgb(10, 18, 28)),
                    )
                    .fill(Color32::from_rgb(65, 225, 188))
                    .corner_radius(CornerRadius::same(6)),
                )
                .clicked();
            if (send_via_enter || send_clicked) && !self.chat_draft.trim().is_empty() {
                let prompt = std::mem::take(&mut self.chat_draft);
                self.last_composer_h = 56.0;
                self.submit_chat_prompt(prompt, snap.chat_backend);
            }
        });
        if !self.chat_draft.is_empty() {
            self.last_composer_h = composer_resp.response.rect.height().clamp(52.0, 272.0);
        } else {
            self.last_composer_h = 56.0;
        }
    }

    fn render_tab_helio(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            // Left: SolarHam L1 Solar Wind & Nordic Magnetometer
            card_frame().show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, "SOLAR WIND L1 & NORDIC MAGNETOMETER");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        for st in ["ABK", "SOD", "NUR", "LER"] {
                            let selected = snap.nordic_station == st;
                            if ui
                                .selectable_label(selected, RichText::new(st).strong().size(13.5))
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
                            Color32::from_rgb(255, 95, 118)
                        } else if bz <= -5.0 {
                            Color32::from_rgb(255, 205, 80)
                        } else {
                            Color32::from_rgb(80, 240, 182)
                        };
                        kpi_box(ui, "IMF Bz (GSM)", &format!("{bz:+.2} nT"), bz_col);
                        kpi_box(
                            ui,
                            "60m Min Bz",
                            &sw.min_bz_60m_nt
                                .map(|v| format!("{v:+.2} nT"))
                                .unwrap_or_else(|| "--".into()),
                            Color32::from_rgb(135, 215, 255),
                        );
                        kpi_box(
                            ui,
                            "Solar Wind V",
                            &sw.latest_plasma
                                .as_ref()
                                .map(|p| format!("{:.0} km/s", p.speed_kms))
                                .unwrap_or_else(|| "--".into()),
                            Color32::from_rgb(255, 208, 98),
                        );
                        kpi_box(
                            ui,
                            "Planetary Kp",
                            &sw.latest_kp
                                .as_ref()
                                .map(|k| format!("{:.2}", k.kp))
                                .unwrap_or_else(|| "--".into()),
                            Color32::from_rgb(198, 168, 255),
                        );
                    });

                    ui.add_space(10.0);
                    if let Some(g) = &sw.magnetometer {
                        ui.label(
                            RichText::new(format!(
                                "Station {} - {} ({:.2} deg N)",
                                g.station, g.station_name, g.latitude_deg
                            ))
                            .strong()
                            .size(15.0)
                            .color(Color32::from_rgb(175, 232, 255)),
                        );
                        ui.add_space(4.0);
                        ui.label(
                            RichText::new(format!(
                                "H = {:.1} nT  (baseline {:.1} nT, dH = {:+.1} nT)\nlatest dB/dt = {:+.2} nT/min  |  60m max |dB/dt| = {:.2} nT/min\nsamples = {}  |  latest = {}",
                                g.latest_h_nt,
                                g.baseline_h_nt,
                                g.delta_h_nt,
                                g.latest_db_dt_nt_min,
                                g.max_abs_db_dt_60m_nt_min,
                                g.n_samples,
                                g.latest_time_utc
                            ))
                            .monospace()
                            .size(13.5),
                        );
                    }
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new(format!(
                            "Alert Tier: {}  |  Aurora Trigger: {}  |  Surprise: {:.3}",
                            sw.alert_level.as_str().to_uppercase(),
                            sw.kiosk_alert_recommended,
                            sw.surprise
                        ))
                        .strong()
                        .size(14.5)
                        .color(alert_color(Some(sw.alert_level))),
                    );
                    if !sw.flags.is_empty() {
                        ui.label(
                            RichText::new(format!("Flags: {:?}", sw.flags))
                                .size(13.5)
                                .color(Color32::from_rgb(255, 208, 95)),
                        );
                    }
                } else {
                    ui.label(RichText::new("Polling NOAA SWPC & BGS INTERMAGNET...").size(14.5));
                }
            });

            // Right: Live Kongsberg Norway Seismograph + Recent Nordic Quakes
            card_frame().show(&mut cols[1], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, "KONGSBERG NORWAY (IU.KONO.00.BHZ)");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Poll").clicked() {
                            self.send_action(HudAction::RefreshSeismo);
                        }
                    });
                });
                ui.separator();

                draw_signal_plot(
                    ui,
                    &snap.seismo_trace,
                    170.0,
                    "IU.KONO.00.BHZ (60s STEIM-2 z-sigma)",
                    Color32::from_rgb(182, 154, 255),
                    Some((-6.0, 6.0)),
                );

                ui.add_space(8.0);
                if let Some(seismo) = &snap.seismo {
                    if let Some(w) = &seismo.waveform {
                        ui.label(
                            RichText::new(format!(
                                "Samples: {} @ {:.0}Hz (enc={}) | Peak: {:.2} sigma @ +{:.1}s | STA/LTA: {:.2} | Shock: {}",
                                w.n_samples,
                                w.sample_rate_hz,
                                w.encoding,
                                w.peak_sigma,
                                w.peak_offset_secs,
                                w.max_sta_lta_ratio,
                                w.shockwave_detected
                            ))
                            .monospace()
                            .size(13.0)
                            .color(if w.shockwave_detected {
                                Color32::from_rgb(255, 100, 118)
                            } else {
                                Color32::from_rgb(155, 232, 202)
                            }),
                        );
                    }
                    ui.add_space(8.0);
                    ui.label(
                        RichText::new("Recent Nordic / Fennoscandia FDSN Events")
                            .strong()
                            .size(14.5),
                    );
                    ScrollArea::vertical().max_height(210.0).show(ui, |ui| {
                        for e in &seismo.events {
                            ui.label(
                                RichText::new(format!(
                                    "[{}] {}  |  M={} ({})  |  {}",
                                    e.catalog,
                                    &e.time_utc[..e.time_utc.len().min(19)],
                                    e.magnitude
                                        .map(|m| format!("{m:.2}"))
                                        .unwrap_or_else(|| "?".into()),
                                    e.event_type,
                                    e.location_name
                                ))
                                .size(13.5),
                            );
                            ui.add_space(2.0);
                        }
                    });
                } else {
                    ui.label(RichText::new("Decoding live Kongsberg miniSEED...").size(14.5));
                }
            });
        });
    }

    fn render_tab_dsn(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                ui.horizontal(|ui| {
                    section_title(ui, "NASA DEEP SPACE NETWORK - LIVE LOCKS");
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Poll").clicked() {
                            self.send_action(HudAction::RefreshDsn);
                        }
                    });
                });
                ui.separator();

                if let Some(dsn) = snap.telemetry.as_ref().and_then(|t| t.dsn.as_ref()) {
                    ui.label(
                        RichText::new(format!(
                            "Stations: {:?}  |  Dishes: {}  |  Active Locks: {}",
                            dsn.stations_seen,
                            dsn.total_dishes,
                            dsn.active_links.len()
                        ))
                        .size(14.0)
                        .color(Color32::from_rgb(140, 220, 255)),
                    );
                    ui.add_space(8.0);
                    ScrollArea::vertical().max_height(500.0).show(ui, |ui| {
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
                                Color32::from_rgb(255, 206, 82)
                            } else if !l.flags.is_empty() {
                                Color32::from_rgb(255, 145, 115)
                            } else {
                                Color32::from_rgb(85, 238, 190)
                            };
                            ui.horizontal(|ui| {
                                ui.label(
                                    RichText::new(format!("{:9} {:5}", l.station, l.dish))
                                        .monospace()
                                        .size(13.0)
                                        .color(Color32::from_rgb(155, 190, 215)),
                                );
                                ui.label(
                                    RichText::new(format!("{:6}", l.spacecraft))
                                        .monospace()
                                        .strong()
                                        .size(14.0)
                                        .color(craft_col),
                                );
                                ui.label(
                                    RichText::new(format!(
                                        "{:8} {}-band | {:>9} | {:>8}",
                                        l.direction, l.band, rate, pwr
                                    ))
                                    .monospace()
                                    .size(13.0),
                                );
                            });
                            if let Some(p) = l.power_dbm {
                                if l.direction == "downlink" {
                                    let norm = ((p + 175.0) / 95.0).clamp(0.05, 1.0) as f32;
                                    let (bar_rect, _) = ui.allocate_exact_size(
                                        Vec2::new(ui.available_width().min(440.0), 5.0),
                                        Sense::hover(),
                                    );
                                    ui.painter().rect_filled(
                                        bar_rect,
                                        2.5,
                                        Color32::from_rgb(22, 34, 52),
                                    );
                                    let fill = Rect::from_min_size(
                                        bar_rect.min,
                                        Vec2::new(bar_rect.width() * norm, bar_rect.height()),
                                    );
                                    ui.painter().rect_filled(fill, 2.5, craft_col);
                                }
                            }
                            ui.add_space(5.0);
                        }
                        if !dsn.standby_targets.is_empty() {
                            ui.add_space(6.0);
                            ui.label(
                                RichText::new(format!(
                                    "Standby / Pre-lock: {:?}",
                                    dsn.standby_targets
                                ))
                                .size(13.0)
                                .color(Color32::from_rgb(145, 175, 198)),
                            );
                        }
                    });
                } else {
                    ui.label(RichText::new("Polling eyes.nasa.gov/dsn/data/dsn.xml...").size(14.5));
                }
            });

            card_frame().show(&mut cols[1], |ui| {
                section_title(ui, "SATNOGS OPEN GROUND-STATION PASSES");
                ui.separator();
                if let Some(tel) = &snap.telemetry {
                    ScrollArea::vertical().max_height(520.0).show(ui, |ui| {
                        for o in &tel.satnogs {
                            ui.label(
                                RichText::new(format!(
                                    "OBS #{}  |  NORAD {:?}  |  {}",
                                    o.id, o.norad_cat_id, o.station_name
                                ))
                                .strong()
                                .size(14.0)
                                .color(Color32::from_rgb(155, 225, 255)),
                            );
                            ui.label(
                                RichText::new(format!(
                                    "status={}  |  max_el={:?} deg  |  tx={:?} {:?}",
                                    o.status, o.max_altitude_deg, o.transmitter, o.flags
                                ))
                                .monospace()
                                .size(12.5),
                            );
                            ui.add_space(6.0);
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
                section_title(ui, "GPU SKY PLATE INSPECTOR (ZTF TRIPLETS)");
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Fink ZTF ID:").size(14.0));
                    ui.add(egui::TextEdit::singleline(&mut self.fink_input).desired_width(155.0));
                    if ui.button("Inspect Live").clicked() && !self.fink_input.trim().is_empty() {
                        self.send_action(HudAction::InspectFink(
                            self.fink_input.trim().to_string(),
                        ));
                    }
                });
                ui.separator();

                if let Some(plate) = &snap.pinned_plate {
                    ui.label(
                        RichText::new(format!("{}   [{}]", plate.title, plate.pinned_at_utc))
                            .strong()
                            .size(16.0)
                            .color(Color32::from_rgb(80, 240, 195)),
                    );
                    ui.add(
                        egui::Label::new(
                            RichText::new(&plate.subtitle)
                                .size(13.5)
                                .color(Color32::from_rgb(198, 222, 240)),
                        )
                        .wrap(),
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
                                .size(13.5)
                                .color(Color32::from_rgb(255, 115, 125)),
                        );
                    }
                    ui.add_space(4.0);
                    ui.label(
                        RichText::new(&plate.path)
                            .monospace()
                            .size(11.5)
                            .color(Color32::from_rgb(130, 160, 182)),
                    );
                } else {
                    ui.label(
                        RichText::new(
                            "No sky plate pinned yet. Click a candidate on the right or inspect a live ZTF ID above.",
                        )
                        .size(14.0),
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
                        .strong()
                        .size(14.0)
                        .color(Color32::from_rgb(255, 210, 92)),
                    );
                    for m in xm.matches.iter().take(5) {
                        let z_s = m.redshift.map(|z| format!(" z={z:.5}")).unwrap_or_default();
                        ui.label(
                            RichText::new(format!(
                                "[{}] {} ({}) sep={:.2}\"{}",
                                m.catalog, m.identifier, m.object_type, m.separation_arcsec, z_s
                            ))
                            .monospace()
                            .size(12.5),
                        );
                    }
                }
            });

            // Right: Live SQLite Triage Queue Browser
            card_frame().show(&mut cols[1], |ui| {
                ui.horizontal(|ui| {
                    section_title(
                        ui,
                        &format!("LOCAL TRIAGE QUEUE ({})", snap.candidates.len()),
                    );
                    ui.with_layout(Layout::right_to_left(Align::Center), |ui| {
                        if ui.small_button("Reload DB").clicked() {
                            self.send_action(HudAction::RefreshQueue);
                        }
                    });
                });
                ui.separator();

                ScrollArea::vertical().max_height(520.0).show(ui, |ui| {
                    for c in snap.candidates.iter().take(40) {
                        let selected = snap.selected_candidate_id.as_deref() == Some(&c.source_id);
                        let has_art = !c.artifact_paths.is_empty();
                        ui.horizontal(|ui| {
                            let badge = if has_art { "[IMG]" } else { " * " };
                            let label = format!(
                                "{badge} [{:.3}] {} ({})",
                                c.score.surprise,
                                c.source_id,
                                c.domain.as_str()
                            );
                            if ui
                                .selectable_label(selected, RichText::new(label).strong().size(13.5))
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
                                if ui
                                    .small_button("XM")
                                    .on_hover_text("Crossmatch SIMBAD + Gaia + NED")
                                    .clicked()
                                {
                                    self.send_action(HudAction::Crossmatch {
                                        ra_deg: coord.ra_deg,
                                        dec_deg: coord.dec_deg,
                                        radius_arcsec: 15.0,
                                    });
                                }
                            }
                        });
                        ui.add(
                            egui::Label::new(
                                RichText::new(format!("   {}", c.summary))
                                    .size(12.5)
                                    .color(Color32::from_rgb(155, 182, 204)),
                            )
                            .wrap(),
                        );
                        ui.add_space(3.0);
                    }
                });
            });
        });
    }

    fn render_tab_tess(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        card_frame().show(ui, |ui| {
            section_title(ui, "PURE-RUST NASA MAST TESS LIGHT-CURVE HUNTER");
            ui.horizontal_wrapped(|ui| {
                ui.label(RichText::new("TIC ID:").size(14.0));
                ui.add(egui::TextEdit::singleline(&mut self.tess_tic_input).desired_width(135.0));
                ui.label(RichText::new("Sector (opt):").size(14.0));
                ui.add(egui::TextEdit::singleline(&mut self.tess_sector_input).desired_width(68.0));
                if ui.button("Hunt MAST FITS").clicked() && !self.tess_tic_input.trim().is_empty() {
                    let sec = self.tess_sector_input.trim().parse::<u32>().ok();
                    self.send_action(HudAction::HuntTess {
                        tic_id: self.tess_tic_input.trim().to_string(),
                        sector: sec,
                        bin_minutes: 15.0,
                    });
                }
                if ui.button("Preset: WASP-126 b").clicked() {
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
                        "{}  |  Sector {:?}  |  {} raw -> {} binned ({:.0}m)  |  sigma = {:.1} ppm  |  {} dip(s)  |  Peak SNR = {:.2}",
                        hunt.product.tic_id,
                        hunt.product.sector,
                        hunt.n_raw_cadences,
                        hunt.triage.n_points,
                        hunt.bin_minutes,
                        hunt.triage.robust_sigma * 1e6,
                        hunt.triage.single_transit_dips.len(),
                        hunt.triage.score.snr
                    ))
                    .strong()
                    .size(14.5)
                    .color(Color32::from_rgb(80, 240, 195)),
                );
                ui.add_space(8.0);
                draw_signal_plot(
                    ui,
                    &hunt.plot_points,
                    240.0,
                    "Normalized PDCSAP_FLUX vs BTJD (minimum-preserving bucket plot)",
                    Color32::from_rgb(80, 228, 255),
                    None,
                );
                ui.add_space(8.0);
                ScrollArea::vertical().max_height(200.0).show(ui, |ui| {
                    for d in &hunt.triage.single_transit_dips {
                        ui.label(
                            RichText::new(format!(
                                "DIP BTJD [{:.4} .. {:.4}]  |  dur={:.4}d  |  depth={:.0} ppm  |  peak={:.2} sigma ({} pts)",
                                d.start_time,
                                d.end_time,
                                d.duration_days,
                                d.depth_fraction * 1e6,
                                d.peak_sigma,
                                d.num_points
                            ))
                            .monospace()
                            .size(13.0)
                            .color(Color32::from_rgb(255, 212, 95)),
                        );
                    }
                });
            } else {
                ui.label(
                    RichText::new(
                        "Click 'Preset: WASP-126 b' or enter any TESS Input Catalog ID to fetch & triage raw NASA MAST FITS in ~2s of pure Rust.",
                    )
                    .size(14.5),
                );
            }
        });
    }

    fn render_tab_watch(&mut self, ui: &mut egui::Ui, snap: &HudSnapshot) {
        ui.columns(2, |cols| {
            card_frame().show(&mut cols[0], |ui| {
                section_title(ui, "AUTO-WATCH & DISPLAY SETTINGS");
                ui.separator();
                let mut w = snap.watch.clone();
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Space Weather interval (s):").size(14.0));
                    changed |= ui
                        .add(egui::DragValue::new(&mut w.space_weather_secs).range(0..=3600))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("NASA DSN interval (s):").size(14.0));
                    changed |= ui
                        .add(egui::DragValue::new(&mut w.dsn_secs).range(0..=3600))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Seismo KONO interval (s):").size(14.0));
                    changed |= ui
                        .add(egui::DragValue::new(&mut w.seismo_secs).range(0..=3600))
                        .changed();
                });
                if changed {
                    self.snapshot.lock().unwrap().watch = w;
                }

                ui.add_space(8.0);
                ui.horizontal(|ui| {
                    ui.label(RichText::new("Window Opacity:").size(14.0));
                    let mut op = snap.opacity;
                    if ui
                        .add(egui::Slider::new(&mut op, 0.40..=1.0).max_decimals(2))
                        .changed()
                    {
                        self.snapshot.lock().unwrap().opacity = op;
                    }
                });

                ui.add_space(12.0);
                ui.label(
                    RichText::new("Shared Co-Op Notes (readable by CASTOR via astro_hud_control)")
                        .strong()
                        .size(14.5)
                        .color(Color32::from_rgb(140, 220, 255)),
                );
                ui.horizontal(|ui| {
                    ui.add(egui::TextEdit::singleline(&mut self.note_draft).desired_width(280.0));
                    if ui.button("+ Pin Note").clicked() && !self.note_draft.trim().is_empty() {
                        let note = self.note_draft.trim().to_string();
                        self.note_draft.clear();
                        let mut g = self.snapshot.lock().unwrap();
                        g.human_notes.insert(0, note.clone());
                        g.human_notes.truncate(20);
                        g.push_log(format!("Human pinned note: {note}"));
                    }
                });
                ui.add_space(4.0);
                for n in &snap.human_notes {
                    ui.label(RichText::new(format!("  * {n}")).size(14.0));
                }
            });

            card_frame().show(&mut cols[1], |ui| {
                section_title(
                    ui,
                    &format!("LIVE TELEMETRY LOG (127.0.0.1:{})", self.bridge_port),
                );
                ui.separator();
                ScrollArea::vertical().max_height(500.0).show(ui, |ui| {
                    for line in &snap.event_log {
                        ui.label(RichText::new(line).monospace().size(12.5));
                    }
                });
            });
        });
    }
}

/// Painted glowing circular status LED (zero-tofu replacement for Unicode dots).
fn draw_status_led(ui: &mut egui::Ui, color: Color32, radius: f32) {
    let (rect, _) = ui.allocate_exact_size(Vec2::splat(radius * 2.4), Sense::hover());
    let c = rect.center();
    ui.painter()
        .circle_filled(c, radius * 1.4, color.linear_multiply(0.30));
    ui.painter().circle_filled(c, radius, color);
}

/// Unmistakable coral-red `[X]` close button (never confused with Maximize!).
fn close_x_button(ui: &mut egui::Ui, compact: bool) -> egui::Response {
    let label = if compact { "X" } else { " X " };
    let btn = egui::Button::new(
        RichText::new(label)
            .strong()
            .size(if compact { 13.0 } else { 14.0 })
            .color(Color32::WHITE),
    )
    .fill(Color32::from_rgb(188, 46, 62))
    .stroke(Stroke::new(1.0_f32, Color32::from_rgb(255, 115, 128)))
    .corner_radius(CornerRadius::same(5));
    ui.add(btn).on_hover_text("Close / Quit HUD")
}

/// Crisp pill toggle button with zero Unicode tofu.
fn pill_button(label: &str, active: bool, accent: Color32) -> egui::Button<'static> {
    egui::Button::new(
        RichText::new(label.to_string())
            .strong()
            .size(13.0)
            .color(if active {
                Color32::from_rgb(10, 18, 28)
            } else {
                Color32::from_rgb(212, 236, 250)
            }),
    )
    .fill(if active {
        accent
    } else {
        Color32::from_rgba_unmultiplied(20, 34, 54, 215)
    })
    .stroke(Stroke::new(
        1.0_f32,
        if active {
            accent
        } else {
            Color32::from_rgb(52, 86, 118)
        },
    ))
    .corner_radius(CornerRadius::same(5))
}

fn compact_metric_row(ui: &mut egui::Ui, label: &str, value: &str, color: Color32) {
    ui.horizontal(|ui| {
        ui.add_sized(
            Vec2::new(66.0, 22.0),
            egui::Label::new(
                RichText::new(label)
                    .strong()
                    .size(13.0)
                    .color(Color32::from_rgb(162, 198, 222)),
            ),
        );
        ui.label(
            RichText::new(value)
                .monospace()
                .strong()
                .size(13.5)
                .color(color),
        );
    });
}

fn section_title(ui: &mut egui::Ui, title: &str) {
    ui.label(
        RichText::new(title)
            .strong()
            .size(15.5)
            .color(Color32::from_rgb(122, 230, 250)),
    );
}

fn kpi_box(ui: &mut egui::Ui, title: &str, value: &str, color: Color32) {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(16, 26, 44, 220))
        .corner_radius(CornerRadius::same(7))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(42, 74, 108)))
        .inner_margin(Margin::symmetric(12, 8))
        .show(ui, |ui| {
            ui.vertical(|ui| {
                ui.label(
                    RichText::new(title)
                        .size(12.5)
                        .color(Color32::from_rgb(162, 192, 216)),
                );
                ui.label(
                    RichText::new(value)
                        .monospace()
                        .strong()
                        .size(18.5)
                        .color(color),
                );
            });
        });
}

fn card_frame() -> Frame {
    Frame::NONE
        .fill(Color32::from_rgba_unmultiplied(12, 20, 34, 222))
        .corner_radius(CornerRadius::same(8))
        .stroke(Stroke::new(1.0_f32, Color32::from_rgb(36, 68, 98)))
        .inner_margin(Margin::same(12))
}

fn alert_color(level: Option<SpaceWeatherAlertLevel>) -> Color32 {
    match level.unwrap_or(SpaceWeatherAlertLevel::Quiet) {
        SpaceWeatherAlertLevel::Quiet => Color32::from_rgb(72, 232, 174),
        SpaceWeatherAlertLevel::Unsettled => Color32::from_rgb(105, 208, 255),
        SpaceWeatherAlertLevel::AuroraWatch => Color32::from_rgb(255, 205, 78),
        SpaceWeatherAlertLevel::SubstormAlert => Color32::from_rgb(255, 122, 72),
        SpaceWeatherAlertLevel::SevereGeomagneticStorm => Color32::from_rgb(255, 72, 102),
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
        Stroke::new(1.0_f32, Color32::from_rgb(36, 66, 96)),
        egui::StrokeKind::Inside,
    );

    painter.text(
        rect.left_top() + Vec2::new(10.0, 6.0),
        egui::Align2::LEFT_TOP,
        caption,
        FontId::proportional(12.5),
        Color32::from_rgb(155, 190, 215),
    );

    if points.len() < 2 {
        painter.text(
            rect.center(),
            egui::Align2::CENTER_CENTER,
            "awaiting signal...",
            FontId::proportional(14.0),
            Color32::from_rgb(120, 152, 178),
        );
        return;
    }

    let inner = rect.shrink2(Vec2::new(12.0, 26.0));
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

    let mid_y = inner.center().y;
    painter.line_segment(
        [
            Pos2::new(inner.left(), mid_y),
            Pos2::new(inner.right(), mid_y),
        ],
        Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(68, 112, 148, 80)),
    );

    let (segments, gaps) = split_signal_segments(points);
    let map_pt = |(x, y): (f64, f64)| -> Pos2 {
        let fx = ((x - x_min) / (x_max - x_min)).clamp(0.0, 1.0) as f32;
        let fy = ((y - y_min) / y_span).clamp(0.0, 1.0) as f32;
        Pos2::new(
            inner.left() + fx * inner.width(),
            inner.bottom() - fy * inner.height(),
        )
    };

    // Paint subtle shaded vertical bands across genuine time gaps (e.g. TESS perigee downlinks)
    for (gx0, gx1) in gaps {
        let x0 = map_pt((gx0, y_min)).x;
        let x1 = map_pt((gx1, y_min)).x;
        if x1 > x0 + 1.5 {
            let band =
                Rect::from_min_max(Pos2::new(x0, inner.top()), Pos2::new(x1, inner.bottom()));
            painter.rect_filled(
                band,
                2.0,
                Color32::from_rgba_unmultiplied(115, 145, 180, 26),
            );
            let edge_stroke =
                Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(125, 165, 205, 70));
            painter.line_segment([band.left_top(), band.left_bottom()], edge_stroke);
            painter.line_segment([band.right_top(), band.right_bottom()], edge_stroke);
            if band.width() >= 26.0 {
                painter.text(
                    Pos2::new(band.center().x, band.top() + 8.0),
                    egui::Align2::CENTER_TOP,
                    "GAP",
                    FontId::monospace(10.5),
                    Color32::from_rgba_unmultiplied(165, 200, 230, 180),
                );
            }
        }
    }

    // Draw each continuous segment separately (pen lifted cleanly across gaps)
    for seg in segments {
        if seg.len() >= 2 {
            let mapped: Vec<Pos2> = seg.into_iter().map(map_pt).collect();
            painter.add(egui::Shape::line(mapped, Stroke::new(1.6_f32, line_color)));
        } else if let Some(&pt) = seg.first() {
            painter.circle_filled(map_pt(pt), 2.0, line_color);
        }
    }
}

type SignalSplit = (Vec<Vec<(f64, f64)>>, Vec<(f64, f64)>);

/// Split a sorted `(x, y)` signal into continuous segments and `(x_start, x_end)` gap spans
/// whenever consecutive timestamps jump by more than `5 * median_dt`.
fn split_signal_segments(points: &[(f64, f64)]) -> SignalSplit {
    if points.len() < 2 {
        return (
            if points.is_empty() {
                Vec::new()
            } else {
                vec![points.to_vec()]
            },
            Vec::new(),
        );
    }

    let mut dts: Vec<f64> = points
        .windows(2)
        .map(|w| w[1].0 - w[0].0)
        .filter(|&dt| dt.is_finite() && dt > 0.0)
        .collect();
    if dts.is_empty() {
        return (vec![points.to_vec()], Vec::new());
    }
    dts.sort_by(|a, b| a.total_cmp(b));
    let median_dt = dts[dts.len() / 2];
    let gap_threshold = (median_dt * 5.0).max(1e-9);

    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut gaps: Vec<(f64, f64)> = Vec::new();
    let mut cur = vec![points[0]];

    for &pt in &points[1..] {
        let prev = *cur.last().unwrap();
        let dt = pt.0 - prev.0;
        if dt.is_finite() && dt > gap_threshold {
            segments.push(std::mem::take(&mut cur));
            gaps.push((prev.0, pt.0));
        }
        cur.push(pt);
    }
    if !cur.is_empty() {
        segments.push(cur);
    }
    (segments, gaps)
}

fn load_png_as_color_image(path: &Path) -> Result<ColorImage> {
    let img = image::open(path)?.to_rgba8();
    let size = [img.width() as usize, img.height() as usize];
    Ok(ColorImage::from_rgba_unmultiplied(size, img.as_raw()))
}

/// Configure crisp, effortlessly readable fonts (loading system Regular/Medium sans & mono when
/// available, with graceful fallback to `egui`'s built-in fonts) and dark telemetry styling.
fn configure_readable_telemetry_theme(ctx: &egui::Context) {
    let mut fonts = FontDefinitions::default();

    let proportional_candidates = [
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/lato/Lato-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "C:\\Windows\\Fonts\\segoeui.ttf",
    ];
    for path in proportional_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("hud_sans".to_owned(), FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(FontFamily::Proportional)
                .or_default()
                .insert(0, "hud_sans".to_owned());
            break;
        }
    }

    let bold_candidates = [
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-B.ttf",
        "/usr/share/fonts/truetype/lato/Lato-Bold.ttf",
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-M.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        "/System/Library/Fonts/SFNS.ttf",
        "C:\\Windows\\Fonts\\segoeuib.ttf",
    ];
    let prop_fallback = fonts
        .families
        .get(&FontFamily::Proportional)
        .cloned()
        .unwrap_or_default();
    let mut bold_family_list = Vec::new();
    for path in bold_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts.font_data.insert(
                "hud_bold_ttf".to_owned(),
                FontData::from_owned(bytes).into(),
            );
            bold_family_list.push("hud_bold_ttf".to_owned());
            break;
        }
    }
    bold_family_list.extend(prop_fallback);
    fonts
        .families
        .insert(FontFamily::Name(BOLD_FONT_FAMILY.into()), bold_family_list);

    let mono_candidates = [
        "/usr/share/fonts/truetype/ubuntu/UbuntuMono-R.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
        "/System/Library/Fonts/Menlo.ttc",
        "C:\\Windows\\Fonts\\consola.ttf",
    ];
    for path in mono_candidates {
        if let Ok(bytes) = std::fs::read(path) {
            fonts
                .font_data
                .insert("hud_mono".to_owned(), FontData::from_owned(bytes).into());
            fonts
                .families
                .entry(FontFamily::Monospace)
                .or_default()
                .insert(0, "hud_mono".to_owned());
            break;
        }
    }
    ctx.set_fonts(fonts);

    let mut style = (*ctx.style()).clone();
    style.text_styles = [
        (
            TextStyle::Heading,
            FontId::new(18.0, FontFamily::Proportional),
        ),
        (TextStyle::Body, FontId::new(14.5, FontFamily::Proportional)),
        (
            TextStyle::Button,
            FontId::new(14.0, FontFamily::Proportional),
        ),
        (
            TextStyle::Small,
            FontId::new(12.5, FontFamily::Proportional),
        ),
        (
            TextStyle::Monospace,
            FontId::new(13.5, FontFamily::Monospace),
        ),
    ]
    .into();
    style.spacing.button_padding = Vec2::new(9.0, 5.0);
    style.spacing.item_spacing = Vec2::new(8.0, 6.0);
    ctx.set_style(style);

    let mut visuals = egui::Visuals::dark();
    visuals.window_fill = Color32::from_rgba_unmultiplied(10, 15, 26, 240);
    visuals.panel_fill = Color32::TRANSPARENT;
    visuals.override_text_color = Some(Color32::from_rgb(222, 236, 248));
    ctx.set_visuals(visuals);
}

/// Launch the native GPU `astro-hud` window on the OS main thread.
pub fn run_hud_native(
    snapshot: Arc<Mutex<HudSnapshot>>,
    action_tx: mpsc::Sender<HudAction>,
    chat_tx: mpsc::Sender<ChatCommand>,
    config: HudLaunchConfig,
) -> Result<()> {
    let chat_open = snapshot.lock().unwrap().chat_open;
    let initial_size = if config.compact_mode {
        COMPACT_SIZE
    } else if chat_open {
        CONSOLE_SIZE_WITH_CHAT
    } else {
        CONSOLE_SIZE_NO_CHAT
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
        Box::new(move |cc| {
            Ok(Box::new(AstroHudApp::new(
                cc, snapshot, action_tx, chat_tx, config,
            )))
        }),
    )
    .map_err(|e| anyhow::anyhow!("eframe native launch failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_signal_segments_lifts_pen_across_data_gaps() {
        // Regular 0.05d cadence with a 1.5d TESS mid-sector perigee downlink gap
        let pts = vec![
            (1500.00, 1.0),
            (1500.05, 1.0),
            (1500.10, 0.99),
            (1500.15, 1.0),
            (1501.65, 1.0),
            (1501.70, 0.985),
            (1501.75, 1.0),
        ];
        let (segs, gaps) = split_signal_segments(&pts);
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].len(), 4);
        assert_eq!(segs[1].len(), 3);
        assert_eq!(gaps, vec![(1500.15, 1501.65)]);
    }
}
