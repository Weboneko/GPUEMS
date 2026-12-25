use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, Pos2, Rect, Stroke, Vec2};
use eframe::egui_wgpu::{self, wgpu};
use gpuems_core::{FieldQuantity, Grid3D, PrimitiveKind, PrimitiveSpec, SlicePlane};
use gpuems_gpu::FieldSlice2D;

use crate::theme::{ACCENT, BG, BG_DARK, BORDER, OK, TEXT_MUTED, accent_button};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Colormap {
    Amber = 0,
    Diverging = 1,
    Viridis = 2,
}

impl Colormap {
    pub const ALL: [Self; 3] = [Self::Amber, Self::Diverging, Self::Viridis];

    pub fn label(self) -> &'static str {
        match self {
            Self::Amber => "AMBER",
            Self::Diverging => "DIVERGING",
            Self::Viridis => "VIRIDIS",
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct SliceUniforms {
    width: u32,
    height: u32,
    colormap: u32,
    log_scale: u32,
    max_abs: f32,
    db_floor: f32,
    uv_min_x: f32,
    uv_min_y: f32,
    uv_max_x: f32,
    uv_max_y: f32,
    has_axis_coords: u32,
    _pad: u32,
}

/// Persistent wgpu pipeline & dynamic storage buffers stored in `egui_wgpu::CallbackResources`.
pub struct FieldSliceGpuState {
    pipeline: wgpu::RenderPipeline,
    bind_group_layout: wgpu::BindGroupLayout,
    uniform_buf: wgpu::Buffer,
    data_buf: wgpu::Buffer,
    data_cap: usize,
    axis_buf: wgpu::Buffer,
    axis_cap: usize,
    bind_group: wgpu::BindGroup,
    uploaded_data_gen: u64,
    uploaded_axis_gen: u64,
}

impl FieldSliceGpuState {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpuems_field_slice_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("field_slice.wgsl").into()),
        });

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpuems_field_slice_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpuems_field_slice_pl"),
            bind_group_layouts: &[Some(&bind_group_layout)],
            immediate_size: 0,
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpuems_field_slice_pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpuems_slice_uniforms"),
            size: std::mem::size_of::<SliceUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let initial_cap = 1024usize;
        let initial_axis_cap = 256usize;
        let data_buf = create_storage_buf(device, "gpuems_slice_data", initial_cap);
        let axis_buf = create_storage_buf(device, "gpuems_slice_axis", initial_axis_cap);
        let bind_group = create_bind_group(
            device,
            &bind_group_layout,
            &uniform_buf,
            &data_buf,
            &axis_buf,
        );

        Self {
            pipeline,
            bind_group_layout,
            uniform_buf,
            data_buf,
            data_cap: initial_cap,
            axis_buf,
            axis_cap: initial_axis_cap,
            bind_group,
            uploaded_data_gen: 0,
            uploaded_axis_gen: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn upload(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        uniforms: SliceUniforms,
        data: &[f32],
        data_gen: u64,
        axis_coords: &[f32],
        axis_gen: u64,
    ) {
        let mut rebuild_bg = false;
        let needed_data = data.len().max(4);
        if needed_data > self.data_cap {
            self.data_cap = needed_data.next_power_of_two();
            self.data_buf = create_storage_buf(device, "gpuems_slice_data", self.data_cap);
            self.uploaded_data_gen = 0;
            rebuild_bg = true;
        }
        let needed_axis = axis_coords.len().max(4);
        if needed_axis > self.axis_cap {
            self.axis_cap = needed_axis.next_power_of_two();
            self.axis_buf = create_storage_buf(device, "gpuems_slice_axis", self.axis_cap);
            self.uploaded_axis_gen = 0;
            rebuild_bg = true;
        }
        if rebuild_bg {
            self.bind_group = create_bind_group(
                device,
                &self.bind_group_layout,
                &self.uniform_buf,
                &self.data_buf,
                &self.axis_buf,
            );
        }
        queue.write_buffer(&self.uniform_buf, 0, bytemuck::bytes_of(&uniforms));
        if !data.is_empty() && data_gen != self.uploaded_data_gen {
            queue.write_buffer(&self.data_buf, 0, bytemuck::cast_slice(data));
            self.uploaded_data_gen = data_gen;
        }
        if !axis_coords.is_empty() && axis_gen != self.uploaded_axis_gen {
            queue.write_buffer(&self.axis_buf, 0, bytemuck::cast_slice(axis_coords));
            self.uploaded_axis_gen = axis_gen;
        }
    }
}

fn create_storage_buf(device: &wgpu::Device, label: &str, cap_floats: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (cap_floats * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn create_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    uniform_buf: &wgpu::Buffer,
    data_buf: &wgpu::Buffer,
    axis_buf: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpuems_slice_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: data_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: axis_buf.as_entire_binding(),
            },
        ],
    })
}

struct FieldSliceCallback {
    uniforms: SliceUniforms,
    data: Arc<Vec<f32>>,
    data_gen: u64,
    axis_coords: Arc<Vec<f32>>,
    axis_gen: u64,
}

impl egui_wgpu::CallbackTrait for FieldSliceCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        _egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        if let Some(state) = resources.get_mut::<FieldSliceGpuState>() {
            state.upload(
                device,
                queue,
                self.uniforms,
                &self.data,
                self.data_gen,
                &self.axis_coords,
                self.axis_gen,
            );
        }
        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(state) = resources.get::<FieldSliceGpuState>() {
            render_pass.set_pipeline(&state.pipeline);
            render_pass.set_bind_group(0, &state.bind_group, &[]);
            render_pass.draw(0..6, 0..1);
        }
    }
}

pub struct SliceFrame {
    pub width: usize,
    pub height: usize,
    pub data: Arc<Vec<f32>>,
    pub generation: u64,
    pub min_val: f32,
    pub max_val: f32,
}

/// Interactive hardware-accelerated wgpu 2D field preview with physical graded-mesh lookup.
pub struct FieldViewport {
    pub plane: SlicePlane,
    pub slice_index: usize,
    pub quantity: FieldQuantity,
    pub colormap: Colormap,
    pub log_scale: bool,
    pub db_floor: f32,
    pub show_geometry: bool,
    pub show_grid: bool,
    pub zoom: f32,
    pub pan: Vec2,
    pub slice_data: Option<SliceFrame>,
    pub grid: Option<Grid3D>,
    pub primitives: Vec<(PrimitiveSpec, bool)>,
    pub peak_display_scale: f32,
    axis_coords_cache: Arc<Vec<f32>>,
    axis_gen: u64,
    slice_gen: u64,
}

impl Default for FieldViewport {
    fn default() -> Self {
        Self {
            plane: SlicePlane::Xz,
            slice_index: 0,
            quantity: FieldQuantity::Ez,
            colormap: Colormap::Diverging,
            log_scale: false,
            db_floor: -45.0,
            show_geometry: true,
            show_grid: false,
            zoom: 1.0,
            pan: Vec2::ZERO,
            slice_data: None,
            grid: None,
            primitives: Vec::new(),
            peak_display_scale: 1e-6,
            axis_coords_cache: Arc::new(Vec::new()),
            axis_gen: 1,
            slice_gen: 0,
        }
    }
}

impl FieldViewport {
    pub fn set_scene_metadata(&mut self, grid: Grid3D, primitives: Vec<(PrimitiveSpec, bool)>) {
        let mid = match self.plane {
            SlicePlane::Xy => grid.nz() / 2,
            SlicePlane::Xz => grid.ny() / 2,
            SlicePlane::Yz => grid.nx() / 2,
        };
        self.slice_index = mid;
        self.grid = Some(grid);
        self.primitives = primitives;
        self.peak_display_scale = 1e-6;
        self.slice_data = None;
        self.zoom = 1.0;
        self.pan = Vec2::ZERO;
        self.rebuild_axis_coords();
    }

    /// Update 2D geometry overlay and grid during live edits while keeping zoom, pan, and slice index intact.
    pub fn update_scene_metadata_preserve_view(
        &mut self,
        grid: Grid3D,
        primitives: Vec<(PrimitiveSpec, bool)>,
    ) {
        let max_idx = match self.plane {
            SlicePlane::Xy => grid.nz().saturating_sub(1),
            SlicePlane::Xz => grid.ny().saturating_sub(1),
            SlicePlane::Yz => grid.nx().saturating_sub(1),
        };
        self.slice_index = self.slice_index.min(max_idx);
        self.grid = Some(grid);
        self.primitives = primitives;
        self.rebuild_axis_coords();
    }

    fn rebuild_axis_coords(&mut self) {
        let Some(g) = &self.grid else {
            self.axis_coords_cache = Arc::new(Vec::new());
            return;
        };
        let (u_lines, v_lines) = match self.plane {
            SlicePlane::Xy => (&g.x, &g.y),
            SlicePlane::Xz => (&g.x, &g.z),
            SlicePlane::Yz => (&g.y, &g.z),
        };
        let mut buf = Vec::with_capacity(u_lines.len() + v_lines.len());
        push_normalized(&mut buf, u_lines);
        push_normalized(&mut buf, v_lines);
        self.axis_coords_cache = Arc::new(buf);
        self.axis_gen = self.axis_gen.wrapping_add(1).max(1);
    }

    pub fn update_slice(&mut self, slice: FieldSlice2D) {
        let cur_max = slice.min_val.abs().max(slice.max_val.abs());
        self.peak_display_scale = (self.peak_display_scale * 0.96).max(cur_max).max(1e-9);
        self.slice_gen = self.slice_gen.wrapping_add(1).max(1);
        self.slice_data = Some(SliceFrame {
            width: slice.width,
            height: slice.height,
            data: Arc::new(slice.values),
            generation: self.slice_gen,
            min_val: slice.min_val,
            max_val: slice.max_val,
        });
    }

    pub fn max_index_for_plane(&self, plane: SlicePlane) -> usize {
        let Some(g) = &self.grid else { return 0 };
        match plane {
            SlicePlane::Xy => g.nz().saturating_sub(1),
            SlicePlane::Xz => g.ny().saturating_sub(1),
            SlicePlane::Yz => g.nx().saturating_sub(1),
        }
    }

    /// Render the 2D preview controls + viewport. Returns `true` if slice plane/index/quantity changed.
    pub fn ui(&mut self, ui: &mut egui::Ui) -> bool {
        let mut slice_changed = false;

        Frame::new()
            .fill(BG)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::symmetric(8, 4))
            .show(ui, |ui| {
                ui.horizontal_wrapped(|ui| {
                    for p in SlicePlane::ALL {
                        let short = match p {
                            SlicePlane::Xy => "XY",
                            SlicePlane::Xz => "XZ",
                            SlicePlane::Yz => "YZ",
                        };
                        if accent_button(ui, short, self.plane == p).clicked() && self.plane != p {
                            self.plane = p;
                            self.slice_index = self.max_index_for_plane(p) / 2;
                            self.peak_display_scale = 1e-6;
                            self.zoom = 1.0;
                            self.pan = Vec2::ZERO;
                            self.rebuild_axis_coords();
                            slice_changed = true;
                        }
                    }

                    let max_idx = self.max_index_for_plane(self.plane);
                    if max_idx > 0 {
                        let mut idx = self.slice_index.min(max_idx);
                        let resp = ui.add(
                            egui::Slider::new(&mut idx, 0..=max_idx)
                                .prefix("CUT:")
                                .show_value(true),
                        );
                        if resp.changed() {
                            self.slice_index = idx;
                            slice_changed = true;
                        }
                    }

                    ui.separator();

                    egui::ComboBox::from_id_salt("field_qty_combo")
                        .selected_text(self.quantity.label())
                        .width(64.0)
                        .show_ui(ui, |ui| {
                            for q in FieldQuantity::ALL {
                                if ui
                                    .selectable_value(&mut self.quantity, q, q.label())
                                    .changed()
                                {
                                    self.colormap = match q {
                                        FieldQuantity::EMag | FieldQuantity::HMag => {
                                            Colormap::Amber
                                        }
                                        _ => Colormap::Diverging,
                                    };
                                    self.peak_display_scale = 1e-6;
                                    slice_changed = true;
                                }
                            }
                        });

                    egui::ComboBox::from_id_salt("colormap_combo")
                        .selected_text(self.colormap.label())
                        .width(92.0)
                        .show_ui(ui, |ui| {
                            for cm in Colormap::ALL {
                                ui.selectable_value(&mut self.colormap, cm, cm.label());
                            }
                        });

                    if accent_button(
                        ui,
                        if self.log_scale { "dB" } else { "LIN" },
                        self.log_scale,
                    )
                    .clicked()
                    {
                        self.log_scale = !self.log_scale;
                    }
                    if accent_button(ui, "GEOM", self.show_geometry).clicked() {
                        self.show_geometry = !self.show_geometry;
                    }
                    if accent_button(ui, "GRID", self.show_grid).clicked() {
                        self.show_grid = !self.show_grid;
                    }
                    if accent_button(ui, "FIT", false).clicked() {
                        self.zoom = 1.0;
                        self.pan = Vec2::ZERO;
                    }
                });
            });

        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                let avail = ui.available_size();
                let (outer_rect, response) =
                    ui.allocate_exact_size(avail.max(Vec2::splat(64.0)), egui::Sense::drag());

                // Cursor-centered smooth zoom without stretching or explosion
                if response.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.01 {
                        let old_zoom = self.zoom;
                        let factor = (1.0 + scroll * 0.0025).clamp(0.7, 1.45);
                        let new_zoom = (old_zoom * factor).clamp(0.2, 40.0);
                        let actual_factor = new_zoom / old_zoom;
                        if let Some(cursor) = response.hover_pos() {
                            let quad_center = outer_rect.center() + self.pan;
                            let offset = cursor - quad_center;
                            self.pan -= offset * (actual_factor - 1.0);
                        }
                        self.zoom = new_zoom;
                    }
                }
                if response.dragged() {
                    self.pan += response.drag_delta();
                }

                let quad_rect = self.compute_quad_rect(outer_rect);
                let clipped_rect = quad_rect.intersect(outer_rect);

                if let Some(frame) = &self.slice_data {
                    let w = frame.width;
                    let h = frame.height;
                    let min_v = frame.min_val;
                    let max_v = frame.max_val;

                    if clipped_rect.is_positive()
                        && quad_rect.width() > 1e-3
                        && quad_rect.height() > 1e-3
                    {
                        let uv_min_x = (clipped_rect.left() - quad_rect.left()) / quad_rect.width();
                        let uv_max_x =
                            (clipped_rect.right() - quad_rect.left()) / quad_rect.width();
                        // Screen Y grows downward; physical V grows upward (bottom = 0, top = 1).
                        let uv_min_y =
                            (quad_rect.bottom() - clipped_rect.bottom()) / quad_rect.height();
                        let uv_max_y =
                            (quad_rect.bottom() - clipped_rect.top()) / quad_rect.height();

                        let has_axis_coords =
                            u32::from(self.axis_coords_cache.len() == w + h);

                        let uniforms = SliceUniforms {
                            width: w as u32,
                            height: h as u32,
                            colormap: self.colormap as u32,
                            log_scale: u32::from(self.log_scale),
                            max_abs: self.peak_display_scale,
                            db_floor: self.db_floor,
                            uv_min_x,
                            uv_min_y,
                            uv_max_x,
                            uv_max_y,
                            has_axis_coords,
                            _pad: 0,
                        };
                        let cb = egui_wgpu::Callback::new_paint_callback(
                            clipped_rect,
                            FieldSliceCallback {
                                uniforms,
                                data: Arc::clone(&frame.data),
                                data_gen: frame.generation,
                                axis_coords: Arc::clone(&self.axis_coords_cache),
                                axis_gen: self.axis_gen,
                            },
                        );
                        ui.painter().with_clip_rect(outer_rect).add(cb);
                    }

                    let painter = ui.painter().with_clip_rect(outer_rect);
                    painter.rect_stroke(
                        quad_rect,
                        CornerRadius::ZERO,
                        Stroke::new(1.0, BORDER),
                        egui::StrokeKind::Outside,
                    );

                    if self.show_grid {
                        self.paint_grid_overlay(&painter, quad_rect);
                    }
                    if self.show_geometry {
                        self.paint_geometry_overlay(&painter, quad_rect);
                    }

                    let hud = format!(
                        "{} [{w}x{h}]  zoom:{:.2}x  min:{min_v:+.2e}  max:{max_v:+.2e}  scale:{:.2e}",
                        self.quantity.label(),
                        self.zoom,
                        self.peak_display_scale
                    );
                    painter.text(
                        outer_rect.left_bottom() + Vec2::new(8.0, -8.0),
                        egui::Align2::LEFT_BOTTOM,
                        hud,
                        egui::FontId::monospace(11.0),
                        TEXT_MUTED,
                    );
                } else {
                    ui.painter().text(
                        outer_rect.center(),
                        egui::Align2::CENTER_CENTER,
                        "NO FIELD DATA — PRESS RUN OR CTRL+ENTER",
                        egui::FontId::monospace(13.0),
                        TEXT_MUTED,
                    );
                }
            });

        slice_changed
    }

    fn compute_quad_rect(&self, outer: Rect) -> Rect {
        let aspect = if let Some(g) = &self.grid {
            let (bmin, bmax) = g.bounds();
            let (du, dv) = match self.plane {
                SlicePlane::Xy => (bmax[0] - bmin[0], bmax[1] - bmin[1]),
                SlicePlane::Xz => (bmax[0] - bmin[0], bmax[2] - bmin[2]),
                SlicePlane::Yz => (bmax[1] - bmin[1], bmax[2] - bmin[2]),
            };
            (du / dv.max(1e-12)) as f32
        } else {
            1.0
        };

        let pad = 16.0;
        let max_w = (outer.width() - pad * 2.0).max(32.0);
        let max_h = (outer.height() - pad * 2.0).max(32.0);

        let (base_w, base_h) = if max_w / max_h > aspect {
            (max_h * aspect, max_h)
        } else {
            (max_w, max_w / aspect)
        };

        let size = Vec2::new(base_w, base_h) * self.zoom;
        Rect::from_center_size(outer.center() + self.pan, size)
    }

    fn paint_grid_overlay(&self, painter: &egui::Painter, rect: Rect) {
        let Some(g) = &self.grid else { return };
        let (u_lines, v_lines) = match self.plane {
            SlicePlane::Xy => (&g.x, &g.y),
            SlicePlane::Xz => (&g.x, &g.z),
            SlicePlane::Yz => (&g.y, &g.z),
        };
        let u0 = u_lines[0];
        let u1 = *u_lines.last().unwrap();
        let v0 = v_lines[0];
        let v1 = *v_lines.last().unwrap();
        let stroke = Stroke::new(1.0, Color32::from_rgba_unmultiplied(0xff, 0xff, 0xff, 22));

        let u_step = (u_lines.len() / 64).max(1);
        for &u in u_lines.iter().step_by(u_step) {
            let t = ((u - u0) / (u1 - u0).max(1e-12)) as f32;
            let x = rect.left() + t * rect.width();
            painter.line_segment(
                [Pos2::new(x, rect.top()), Pos2::new(x, rect.bottom())],
                stroke,
            );
        }
        let v_step = (v_lines.len() / 64).max(1);
        for &v in v_lines.iter().step_by(v_step) {
            let t = ((v - v0) / (v1 - v0).max(1e-12)) as f32;
            let y = rect.bottom() - t * rect.height();
            painter.line_segment(
                [Pos2::new(rect.left(), y), Pos2::new(rect.right(), y)],
                stroke,
            );
        }
    }

    fn paint_geometry_overlay(&self, painter: &egui::Painter, rect: Rect) {
        let Some(g) = &self.grid else { return };
        let (bmin, bmax) = g.bounds();
        let slice_coord = match self.plane {
            SlicePlane::Xy => g.z[self.slice_index.min(g.nz() - 1)],
            SlicePlane::Xz => g.y[self.slice_index.min(g.ny() - 1)],
            SlicePlane::Yz => g.x[self.slice_index.min(g.nx() - 1)],
        };

        let map_pt = |u: f64, v: f64| -> Pos2 {
            let (u0, u1, v0, v1) = match self.plane {
                SlicePlane::Xy => (bmin[0], bmax[0], bmin[1], bmax[1]),
                SlicePlane::Xz => (bmin[0], bmax[0], bmin[2], bmax[2]),
                SlicePlane::Yz => (bmin[1], bmax[1], bmin[2], bmax[2]),
            };
            let nu = ((u - u0) / (u1 - u0).max(1e-12)) as f32;
            let nv = ((v - v0) / (v1 - v0).max(1e-12)) as f32;
            Pos2::new(
                rect.left() + nu * rect.width(),
                rect.bottom() - nv * rect.height(),
            )
        };

        // Allow small tolerance so zero-thickness metal planes show when near cut
        let tol = match self.plane {
            SlicePlane::Xy => g.dz_primal()[self.slice_index.min(g.nz() - 1)] as f64 * 0.6,
            SlicePlane::Xz => g.dy_primal()[self.slice_index.min(g.ny() - 1)] as f64 * 0.6,
            SlicePlane::Yz => g.dx_primal()[self.slice_index.min(g.nx() - 1)] as f64 * 0.6,
        };

        for (prim, is_pec) in &self.primitives {
            let (pmin, pmax) = prim.kind.aabb();
            let intersects = match self.plane {
                SlicePlane::Xy => slice_coord >= pmin[2] - tol && slice_coord <= pmax[2] + tol,
                SlicePlane::Xz => slice_coord >= pmin[1] - tol && slice_coord <= pmax[1] + tol,
                SlicePlane::Yz => slice_coord >= pmin[0] - tol && slice_coord <= pmax[0] + tol,
            };
            if !intersects {
                continue;
            }

            let color = if *is_pec { ACCENT } else { OK };
            let stroke = Stroke::new(1.5, color);

            match prim.kind {
                PrimitiveKind::Box3D { .. } | PrimitiveKind::Cylinder { .. } => {
                    let (u0, u1, v0, v1) = match self.plane {
                        SlicePlane::Xy => (pmin[0], pmax[0], pmin[1], pmax[1]),
                        SlicePlane::Xz => (pmin[0], pmax[0], pmin[2], pmax[2]),
                        SlicePlane::Yz => (pmin[1], pmax[1], pmin[2], pmax[2]),
                    };
                    let p_a = map_pt(u0, v1);
                    let p_b = map_pt(u1, v0);
                    let r = Rect::from_two_pos(p_a, p_b);
                    painter.rect_stroke(r, CornerRadius::ZERO, stroke, egui::StrokeKind::Inside);
                }
                PrimitiveKind::Sphere { center, radius } => {
                    let d = match self.plane {
                        SlicePlane::Xy => (slice_coord - center[2]).abs(),
                        SlicePlane::Xz => (slice_coord - center[1]).abs(),
                        SlicePlane::Yz => (slice_coord - center[0]).abs(),
                    };
                    if d <= radius {
                        let r_cut = (radius * radius - d * d).sqrt();
                        let (cu, cv) = match self.plane {
                            SlicePlane::Xy => (center[0], center[1]),
                            SlicePlane::Xz => (center[0], center[2]),
                            SlicePlane::Yz => (center[1], center[2]),
                        };
                        let c_pos = map_pt(cu, cv);
                        let edge_pos = map_pt(cu + r_cut, cv);
                        painter.circle_stroke(c_pos, (edge_pos.x - c_pos.x).abs(), stroke);
                    }
                }
            }
        }
    }
}

fn push_normalized(out: &mut Vec<f32>, lines: &[f64]) {
    let lo = lines.first().copied().unwrap_or(0.0);
    let hi = lines.last().copied().unwrap_or(1.0);
    let span = (hi - lo).max(1e-12);
    for &v in lines {
        out.push(((v - lo) / span) as f32);
    }
}
