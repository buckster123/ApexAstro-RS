//! GPU WGSL Heliosphere & Aurora Magnetosphere renderer (`egui_wgpu::Callback`) +
//! zero-GPU pure-`egui` vector fallback.

use std::borrow::Cow;

use eframe::egui::{self, Color32, Pos2, Rect, Stroke, Vec2};
use eframe::egui_wgpu::{self, CallbackResources, CallbackTrait, RenderState, ScreenDescriptor};

use crate::state::{HelioUniforms, HudSnapshot};

/// Embedded WGSL source for the 60fps Heliosphere & Aurora GPU shader.
pub const HELIO_WGSL_SOURCE: &str = include_str!("shaders/heliosphere.wgsl");

/// Persistent GPU pipeline stored once in `egui_wgpu`'s `CallbackResources`.
pub struct HelioWgpuPipeline {
    pipeline: wgpu::RenderPipeline,
    bind_group: wgpu::BindGroup,
    uniform_buffer: wgpu::Buffer,
}

impl HelioWgpuPipeline {
    /// Compiles `heliosphere.wgsl` and registers the pipeline in `render_state`.
    pub fn register(render_state: &RenderState) {
        let device = &render_state.device;
        let target_format = render_state.target_format;

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("astro_hud_heliosphere_wgsl"),
            source: wgpu::ShaderSource::Wgsl(Cow::Borrowed(HELIO_WGSL_SOURCE)),
        });

        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("astro_hud_helio_uniforms"),
            size: std::mem::size_of::<HelioUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("astro_hud_helio_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: wgpu::BufferSize::new(
                        std::mem::size_of::<HelioUniforms>() as u64
                    ),
                },
                count: None,
            }],
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("astro_hud_helio_bg"),
            layout: &bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("astro_hud_helio_pipeline_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("astro_hud_helio_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        tracing::debug!(format = ?target_format, "compiled ApexAstro-RS WGSL heliosphere pipeline");
        render_state
            .renderer
            .write()
            .callback_resources
            .insert(Self {
                pipeline,
                bind_group,
                uniform_buffer,
            });
    }
}

/// Per-frame `egui_wgpu` paint callback uploading `HelioUniforms` and drawing the fullscreen triangle.
pub struct HelioPaintCallback {
    pub uniforms: HelioUniforms,
}

impl CallbackTrait for HelioPaintCallback {
    fn prepare(
        &self,
        _device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(res) = callback_resources.get::<HelioWgpuPipeline>() {
            queue.write_buffer(&res.uniform_buffer, 0, bytemuck::bytes_of(&self.uniforms));
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &CallbackResources,
    ) {
        if let Some(res) = callback_resources.get::<HelioWgpuPipeline>() {
            render_pass.set_pipeline(&res.pipeline);
            render_pass.set_bind_group(0, &res.bind_group, &[]);
            render_pass.draw(0..3, 0..1);
        }
    }
}

/// Paint the Heliosphere & Aurora backdrop either on GPU (WGSL) or via lightweight vector fallback.
#[allow(clippy::too_many_arguments)]
pub fn paint_heliosphere(
    ui: &mut egui::Ui,
    rect: Rect,
    snap: &HudSnapshot,
    time_secs: f32,
    pulse: f32,
    hover: f32,
    has_wgpu_pipeline: bool,
) {
    if snap.shader_enabled && has_wgpu_pipeline {
        let uniforms = HelioUniforms::from_snapshot(
            snap,
            time_secs,
            rect.width(),
            rect.height(),
            pulse,
            hover,
        );
        let cb = egui_wgpu::Callback::new_paint_callback(rect, HelioPaintCallback { uniforms });
        ui.painter().add(cb);
    } else {
        let painter = ui.painter_at(rect);
        let alpha = (snap.opacity.clamp(0.35, 0.98) * 255.0) as u8;
        painter.rect_filled(
            rect,
            8.0,
            Color32::from_rgba_unmultiplied(10, 15, 28, alpha),
        );
        let grid_col = Color32::from_rgba_unmultiplied(35, 90, 125, 38);
        for i in 1..8 {
            let x = rect.left() + rect.width() * (i as f32 / 8.0);
            painter.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                Stroke::new(1.0_f32, grid_col),
            );
        }
        let wave_pts: Vec<Pos2> = (0..=40)
            .map(|i| {
                let f = i as f32 / 40.0;
                let x = rect.left() + rect.width() * f;
                let y =
                    rect.top() + rect.height() * (0.36 + 0.08 * (f * 7.0 + time_secs * 0.9).sin());
                Pos2::new(x, y)
            })
            .collect();
        painter.add(egui::Shape::line(
            wave_pts,
            Stroke::new(2.0_f32, Color32::from_rgba_unmultiplied(30, 225, 160, 140)),
        ));
        let center = rect.right_bottom() - Vec2::new(rect.width() * 0.16, rect.height() * 0.30);
        painter.circle_stroke(
            center,
            rect.height() * 0.32,
            Stroke::new(1.0_f32, Color32::from_rgba_unmultiplied(50, 185, 235, 80)),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wgsl_shader_contains_required_entry_points_and_uniform_struct() {
        assert!(HELIO_WGSL_SOURCE.contains("fn vs_main"));
        assert!(HELIO_WGSL_SOURCE.contains("fn fs_main"));
        assert!(HELIO_WGSL_SOURCE.contains("struct HelioUniforms"));
    }
}
