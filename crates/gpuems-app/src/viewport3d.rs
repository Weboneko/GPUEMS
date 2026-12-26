use std::sync::Arc;

use bytemuck::{Pod, Zeroable};
use eframe::egui::{self, Color32, CornerRadius, Frame, Margin, Pos2, RichText, Stroke, Vec2};
use eframe::egui_wgpu::{self, wgpu};
use gpuems_core::{FieldQuantity, Grid3D, PrimitiveKind, SceneSpec, SlicePlane};

use crate::theme::{
    BG, BG_DARK, BORDER, ERR, OK, TEXT_MUTED, full_width_bar, subtle_button, toggle_button,
};
use crate::viewport::Colormap;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct MeshVertex {
    pub pos: [f32; 3],
    pub normal: [f32; 3],
    pub color: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    light_dir: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CutPlaneUniform {
    view_proj: [[f32; 4]; 4],
    origin: [f32; 4],
    axis_u: [f32; 4],
    axis_v: [f32; 4],
    width: u32,
    height: u32,
    colormap: u32,
    log_scale: u32,
    max_abs: f32,
    db_floor: f32,
    has_axis_coords: u32,
    opacity: f32,
}

const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8UnormSrgb;

/// Persistent depth-buffered offscreen 3D wgpu state stored in `egui_wgpu::CallbackResources`.
pub struct Scene3DGpuState {
    mesh_pipeline: wgpu::RenderPipeline,
    line_pipeline: wgpu::RenderPipeline,
    cut_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,

    cam_buf: wgpu::Buffer,
    cam_bg: wgpu::BindGroup,

    cut_bgl: wgpu::BindGroupLayout,
    cut_uniform_buf: wgpu::Buffer,
    cut_data_buf: wgpu::Buffer,
    cut_data_cap: usize,
    cut_axis_buf: wgpu::Buffer,
    cut_axis_cap: usize,
    cut_bg: wgpu::BindGroup,

    mesh_vbuf: wgpu::Buffer,
    mesh_vcap: usize,
    line_vbuf: wgpu::Buffer,
    line_vcap: usize,

    blit_bgl: wgpu::BindGroupLayout,
    blit_sampler: wgpu::Sampler,
    offscreen_size: [u32; 2],
    color_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    blit_bg: wgpu::BindGroup,

    // Dirty-tracking generation counters to eliminate per-frame GPU buffer re-uploads on Linux Vulkan
    uploaded_mesh_gen: u64,
    uploaded_line_gen: u64,
    uploaded_cut_data_gen: u64,
    uploaded_cut_axis_gen: u64,
}

impl Scene3DGpuState {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gpuems_scene3d_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("scene3d.wgsl").into()),
        });

        let cam_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpuems_3d_cam_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let cam_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpuems_3d_cam_buf"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cam_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gpuems_3d_cam_bg"),
            layout: &cam_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: cam_buf.as_entire_binding(),
            }],
        });

        let vbuf_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<MeshVertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x4,
                },
            ],
        };

        let mesh_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpuems_3d_mesh_pl"),
            bind_group_layouts: &[Some(&cam_bgl)],
            immediate_size: 0,
        });

        let depth_state = Some(wgpu::DepthStencilState {
            format: wgpu::TextureFormat::Depth32Float,
            depth_write_enabled: Some(true),
            depth_compare: Some(wgpu::CompareFunction::LessEqual),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        });

        let mesh_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpuems_3d_mesh_pipeline"),
            layout: Some(&mesh_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(vbuf_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_mesh"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OFFSCREEN_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: depth_state.clone(),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let line_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpuems_3d_line_pipeline"),
            layout: Some(&mesh_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_mesh"),
                buffers: &[Some(vbuf_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_line"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OFFSCREEN_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::LineList,
                ..Default::default()
            },
            depth_stencil: depth_state,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        // 3D Cut-plane pipeline
        let cut_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpuems_3d_cut_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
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
        let cut_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpuems_3d_cut_pl"),
            bind_group_layouts: &[Some(&cut_bgl)],
            immediate_size: 0,
        });
        let cut_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpuems_3d_cut_pipeline"),
            layout: Some(&cut_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_cut"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_cut"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: OFFSCREEN_FORMAT,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let cut_uniform_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gpuems_3d_cut_u"),
            size: std::mem::size_of::<CutPlaneUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let cut_data_cap = 1024;
        let cut_axis_cap = 256;
        let cut_data_buf = make_storage(device, "gpuems_3d_cut_data", cut_data_cap);
        let cut_axis_buf = make_storage(device, "gpuems_3d_cut_axis", cut_axis_cap);
        let cut_bg = make_cut_bg(
            device,
            &cut_bgl,
            &cut_uniform_buf,
            &cut_data_buf,
            &cut_axis_buf,
        );

        let mesh_vcap = 1024;
        let line_vcap = 1024;
        let mesh_vbuf = make_vbuf(device, "gpuems_3d_mesh_vbuf", mesh_vcap);
        let line_vbuf = make_vbuf(device, "gpuems_3d_line_vbuf", line_vcap);

        // Blit pipeline to copy offscreen texture into egui's render pass
        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("gpuems_3d_blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gpuems_3d_blit_pl"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gpuems_3d_blit_pipeline"),
            layout: Some(&blit_pl),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_blit"),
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

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("gpuems_3d_blit_samp"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let offscreen_size = [256, 256];
        let (color_view, depth_view, blit_bg) =
            make_offscreen(device, &blit_bgl, &blit_sampler, offscreen_size);

        Self {
            mesh_pipeline,
            line_pipeline,
            cut_pipeline,
            blit_pipeline,
            cam_buf,
            cam_bg,
            cut_bgl,
            cut_uniform_buf,
            cut_data_buf,
            cut_data_cap,
            cut_axis_buf,
            cut_axis_cap,
            cut_bg,
            mesh_vbuf,
            mesh_vcap,
            line_vbuf,
            line_vcap,
            blit_bgl,
            blit_sampler,
            offscreen_size,
            color_view,
            depth_view,
            blit_bg,
            uploaded_mesh_gen: 0,
            uploaded_line_gen: 0,
            uploaded_cut_data_gen: 0,
            uploaded_cut_axis_gen: 0,
        }
    }

    fn ensure_size(&mut self, device: &wgpu::Device, w: u32, h: u32) {
        let sz = [w.max(16), h.max(16)];
        if sz != self.offscreen_size {
            self.offscreen_size = sz;
            let (cv, dv, bg) = make_offscreen(device, &self.blit_bgl, &self.blit_sampler, sz);
            self.color_view = cv;
            self.depth_view = dv;
            self.blit_bg = bg;
        }
    }
}

fn make_storage(device: &wgpu::Device, label: &str, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (cap * std::mem::size_of::<f32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn make_vbuf(device: &wgpu::Device, label: &str, cap: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (cap * std::mem::size_of::<MeshVertex>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

fn make_cut_bg(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    u: &wgpu::Buffer,
    d: &wgpu::Buffer,
    a: &wgpu::Buffer,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpuems_3d_cut_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: u.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: d.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: a.as_entire_binding(),
            },
        ],
    })
}

fn make_offscreen(
    device: &wgpu::Device,
    blit_bgl: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    size: [u32; 2],
) -> (wgpu::TextureView, wgpu::TextureView, wgpu::BindGroup) {
    let ext = wgpu::Extent3d {
        width: size[0],
        height: size[1],
        depth_or_array_layers: 1,
    };
    let color_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gpuems_3d_color"),
        size: ext,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: OFFSCREEN_FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("gpuems_3d_depth"),
        size: ext,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Depth32Float,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let color_view = color_tex.create_view(&Default::default());
    let depth_view = depth_tex.create_view(&Default::default());
    let blit_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gpuems_3d_blit_bg"),
        layout: blit_bgl,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&color_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    });
    (color_view, depth_view, blit_bg)
}

struct CutRenderPayload {
    uniforms: CutPlaneUniform,
    data: Arc<Vec<f32>>,
    data_gen: u64,
    axis_coords: Arc<Vec<f32>>,
    axis_gen: u64,
}

struct Scene3DCallback {
    pixel_size: [u32; 2],
    cam: CameraUniform,
    mesh_verts: Arc<Vec<MeshVertex>>,
    mesh_gen: u64,
    line_verts: Arc<Vec<MeshVertex>>,
    line_gen: u64,
    cut_payload: Option<CutRenderPayload>,
}

impl egui_wgpu::CallbackTrait for Scene3DCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(st) = resources.get_mut::<Scene3DGpuState>() else {
            return Vec::new();
        };

        st.ensure_size(device, self.pixel_size[0], self.pixel_size[1]);
        queue.write_buffer(&st.cam_buf, 0, bytemuck::bytes_of(&self.cam));

        if self.mesh_verts.len() > st.mesh_vcap {
            st.mesh_vcap = self.mesh_verts.len().next_power_of_two();
            st.mesh_vbuf = make_vbuf(device, "gpuems_3d_mesh_vbuf", st.mesh_vcap);
            st.uploaded_mesh_gen = 0;
        }
        if !self.mesh_verts.is_empty() && self.mesh_gen != st.uploaded_mesh_gen {
            queue.write_buffer(&st.mesh_vbuf, 0, bytemuck::cast_slice(&self.mesh_verts));
            st.uploaded_mesh_gen = self.mesh_gen;
        }

        if self.line_verts.len() > st.line_vcap {
            st.line_vcap = self.line_verts.len().next_power_of_two();
            st.line_vbuf = make_vbuf(device, "gpuems_3d_line_vbuf", st.line_vcap);
            st.uploaded_line_gen = 0;
        }
        if !self.line_verts.is_empty() && self.line_gen != st.uploaded_line_gen {
            queue.write_buffer(&st.line_vbuf, 0, bytemuck::cast_slice(&self.line_verts));
            st.uploaded_line_gen = self.line_gen;
        }

        if let Some(cut) = &self.cut_payload {
            let mut rebuild = false;
            if cut.data.len().max(4) > st.cut_data_cap {
                st.cut_data_cap = cut.data.len().max(4).next_power_of_two();
                st.cut_data_buf = make_storage(device, "gpuems_3d_cut_data", st.cut_data_cap);
                st.uploaded_cut_data_gen = 0;
                rebuild = true;
            }
            if cut.axis_coords.len().max(4) > st.cut_axis_cap {
                st.cut_axis_cap = cut.axis_coords.len().max(4).next_power_of_two();
                st.cut_axis_buf = make_storage(device, "gpuems_3d_cut_axis", st.cut_axis_cap);
                st.uploaded_cut_axis_gen = 0;
                rebuild = true;
            }
            if rebuild {
                st.cut_bg = make_cut_bg(
                    device,
                    &st.cut_bgl,
                    &st.cut_uniform_buf,
                    &st.cut_data_buf,
                    &st.cut_axis_buf,
                );
            }
            queue.write_buffer(&st.cut_uniform_buf, 0, bytemuck::bytes_of(&cut.uniforms));
            if !cut.data.is_empty() && cut.data_gen != st.uploaded_cut_data_gen {
                queue.write_buffer(&st.cut_data_buf, 0, bytemuck::cast_slice(&cut.data));
                st.uploaded_cut_data_gen = cut.data_gen;
            }
            if !cut.axis_coords.is_empty() && cut.axis_gen != st.uploaded_cut_axis_gen {
                queue.write_buffer(&st.cut_axis_buf, 0, bytemuck::cast_slice(&cut.axis_coords));
                st.uploaded_cut_axis_gen = cut.axis_gen;
            }
        }

        // Render depth-buffered 3D scene into offscreen texture!
        {
            let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("gpuems_3d_offscreen_pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &st.color_view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color {
                            r: 0.014,
                            g: 0.014,
                            b: 0.014,
                            a: 1.0,
                        }),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &st.depth_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });

            if !self.mesh_verts.is_empty() {
                rpass.set_pipeline(&st.mesh_pipeline);
                rpass.set_bind_group(0, &st.cam_bg, &[]);
                rpass.set_vertex_buffer(0, st.mesh_vbuf.slice(..));
                rpass.draw(0..self.mesh_verts.len() as u32, 0..1);
            }
            if !self.line_verts.is_empty() {
                rpass.set_pipeline(&st.line_pipeline);
                rpass.set_bind_group(0, &st.cam_bg, &[]);
                rpass.set_vertex_buffer(0, st.line_vbuf.slice(..));
                rpass.draw(0..self.line_verts.len() as u32, 0..1);
            }
            if self.cut_payload.is_some() {
                rpass.set_pipeline(&st.cut_pipeline);
                rpass.set_bind_group(0, &st.cut_bg, &[]);
                rpass.draw(0..6, 0..1);
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        resources: &egui_wgpu::CallbackResources,
    ) {
        if let Some(st) = resources.get::<Scene3DGpuState>() {
            render_pass.set_pipeline(&st.blit_pipeline);
            render_pass.set_bind_group(0, &st.blit_bg, &[]);
            render_pass.draw(0..6, 0..1);
        }
    }
}

/// Interactive 3D orbit viewport with geometry meshes, live movable field cut plane, and far-field lobe overlay.
pub struct Viewport3D {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: [f32; 3],
    pub show_solid: bool,
    pub show_wireframe: bool,
    pub show_cut_plane: bool,
    pub show_farfield: bool,
    pub cut_opacity: f32,

    // Normalized scene bounding box transform: world_norm = (p - center) * inv_extent
    scene_center: [f64; 3],
    scene_inv_extent: f64,
    grid: Option<Grid3D>,

    geom_mesh: Arc<Vec<MeshVertex>>,
    geom_lines: Arc<Vec<MeshVertex>>,
    farfield_mesh: Arc<Vec<MeshVertex>>,
    combined_mesh: Arc<Vec<MeshVertex>>,
    mesh_gen: u64,
    line_gen: u64,
    cut_axis_cache: Arc<Vec<f32>>,
    cut_axis_plane: Option<SlicePlane>,
    cut_axis_gen: u64,
    last_mesh_flags: (bool, bool),
}

impl Default for Viewport3D {
    fn default() -> Self {
        Self {
            yaw: 0.72,
            pitch: 0.58,
            distance: 2.35,
            target: [0.0, 0.0, 0.0],
            show_solid: true,
            show_wireframe: true,
            show_cut_plane: true,
            show_farfield: true,
            cut_opacity: 0.82,
            scene_center: [0.0; 3],
            scene_inv_extent: 1.0,
            grid: None,
            geom_mesh: Arc::new(Vec::new()),
            geom_lines: Arc::new(Vec::new()),
            farfield_mesh: Arc::new(Vec::new()),
            combined_mesh: Arc::new(Vec::new()),
            mesh_gen: 0,
            line_gen: 0,
            cut_axis_cache: Arc::new(Vec::new()),
            cut_axis_plane: None,
            cut_axis_gen: 0,
            last_mesh_flags: (true, true),
        }
    }
}

impl Viewport3D {
    pub fn set_scene(&mut self, scene: &SceneSpec) {
        self.rebuild_geometry(scene, true);
    }

    /// Smoothly update 3D geometry meshes during live Luau edits while preserving
    /// camera orbit (`yaw`, `pitch`, `distance`, `target`) and far-field overlay.
    pub fn update_scene_preserve_camera(&mut self, scene: &SceneSpec) {
        self.rebuild_geometry(scene, false);
    }

    fn rebuild_geometry(&mut self, scene: &SceneSpec, clear_farfield: bool) {
        let (bmin, bmax) = scene.grid.bounds();
        let center = [
            0.5 * (bmin[0] + bmax[0]),
            0.5 * (bmin[1] + bmax[1]),
            0.5 * (bmin[2] + bmax[2]),
        ];
        let ext = (bmax[0] - bmin[0])
            .max(bmax[1] - bmin[1])
            .max(bmax[2] - bmin[2])
            .max(1e-9);
        self.scene_center = center;
        self.scene_inv_extent = 1.6 / ext;
        self.grid = Some(scene.grid.clone());

        let mut tris = Vec::new();
        let mut lines = Vec::new();

        // Domain bounding wireframe box (subtle charcoal-gray)
        let nb0 = self.norm_pt(bmin);
        let nb1 = self.norm_pt(bmax);
        push_box_wireframe(&mut lines, nb0, nb1, [0.32, 0.32, 0.32, 1.0]);

        // Coordinate axes triad at domain min corner
        let ax_len = 0.22;
        push_line(
            &mut lines,
            nb0,
            [nb0[0] + ax_len, nb0[1], nb0[2]],
            [0.95, 0.30, 0.30, 1.0],
        );
        push_line(
            &mut lines,
            nb0,
            [nb0[0], nb0[1] + ax_len, nb0[2]],
            [0.35, 0.90, 0.45, 1.0],
        );
        push_line(
            &mut lines,
            nb0,
            [nb0[0], nb0[1], nb0[2] + ax_len],
            [0.35, 0.65, 1.00, 1.0],
        );

        // Tessellate scene primitives
        for prim in &scene.primitives {
            let mat = scene.materials.iter().find(|m| m.name == prim.material);
            let is_pec = mat.is_some_and(|m| m.pec);
            let color = mat.and_then(|m| m.color).unwrap_or(if is_pec {
                [1.0, 0.67, 0.25, 0.92]
            } else {
                [0.28, 0.68, 0.42, 0.45]
            });
            let wire_c = if is_pec {
                [1.0, 0.72, 0.32, 0.85]
            } else {
                [0.35, 0.85, 0.50, 0.55]
            };

            match prim.kind {
                PrimitiveKind::Box3D { start, stop } => {
                    let mut p0 = self.norm_pt([
                        start[0].min(stop[0]),
                        start[1].min(stop[1]),
                        start[2].min(stop[2]),
                    ]);
                    let mut p1 = self.norm_pt([
                        start[0].max(stop[0]),
                        start[1].max(stop[1]),
                        start[2].max(stop[2]),
                    ]);
                    // Give zero-thickness sheets tiny visual thickness so they render cleanly in 3D.
                    for a in 0..3 {
                        if (p1[a] - p0[a]).abs() < 0.0025 {
                            p0[a] -= 0.0012;
                            p1[a] += 0.0012;
                        }
                    }
                    push_box_solid(&mut tris, p0, p1, color);
                    push_box_wireframe(&mut lines, p0, p1, wire_c);
                }
                PrimitiveKind::Cylinder {
                    start,
                    stop,
                    radius,
                } => {
                    let p0 = self.norm_pt(start);
                    let p1 = self.norm_pt(stop);
                    let r = (radius * self.scene_inv_extent) as f32;
                    push_cylinder_solid(&mut tris, p0, p1, r.max(0.004), 16, color);
                }
                PrimitiveKind::Sphere { center, radius } => {
                    let c = self.norm_pt(center);
                    let r = (radius * self.scene_inv_extent) as f32;
                    push_sphere_solid(&mut tris, c, r.max(0.006), 14, 10, color);
                }
            }
        }

        // Render lumped ports as bright crimson/amber vertical markers
        for port in &scene.ports {
            let p0 = self.norm_pt(port.start);
            let p1 = self.norm_pt(port.stop);
            let c = if port.excite {
                [1.0, 0.25, 0.25, 1.0]
            } else {
                [0.25, 0.78, 1.0, 1.0]
            };
            push_line(&mut lines, p0, p1, c);
            let mid = [
                0.5 * (p0[0] + p1[0]),
                0.5 * (p0[1] + p1[1]),
                0.5 * (p0[2] + p1[2]),
            ];
            let s = 0.012;
            push_box_solid(
                &mut tris,
                [mid[0] - s, mid[1] - s, mid[2] - s],
                [mid[0] + s, mid[1] + s, mid[2] + s],
                c,
            );
        }

        self.geom_mesh = Arc::new(tris);
        self.geom_lines = Arc::new(lines);
        self.line_gen = self.line_gen.wrapping_add(1).max(1);
        self.cut_axis_plane = None;
        if clear_farfield {
            self.farfield_mesh = Arc::new(Vec::new());
        }
        self.rebuild_combined_mesh();
    }

    pub fn set_farfield_mesh(&mut self, verts: Vec<MeshVertex>) {
        self.farfield_mesh = Arc::new(verts);
        self.rebuild_combined_mesh();
    }

    /// Build a colored 3D spherical far-field directivity lobe mesh centered on the antenna.
    pub fn set_farfield_pattern(&mut self, pat: &gpuems_gpu::FarFieldPattern) {
        let nt = pat.thetas.len();
        let np = pat.phis.len();
        if nt < 2 || np < 3 {
            self.set_farfield_mesh(Vec::new());
            return;
        }
        let db_top = pat.peak_dbi;
        let db_span = 25.0;
        let db_floor = db_top - db_span;
        let max_r = 0.72f32;

        let sample = |ti: usize, pi: usize| -> ([f32; 3], [f32; 4]) {
            let th = pat.thetas[ti] as f32;
            let ph = pat.phis[pi % np] as f32;
            let dbi = pat.directivity_dbi[pat.idx(ti, pi % np)];
            let t = ((dbi - db_floor) / db_span).clamp(0.0, 1.0) as f32;
            let r = 0.08 + t * max_r;
            let pos = [
                r * th.sin() * ph.cos(),
                r * th.sin() * ph.sin(),
                r * th.cos(),
            ];
            // Blue -> #ffab40 -> hot white gain colormap
            let color = if t < 0.5 {
                let u = t * 2.0;
                [0.18 + u * 0.82, 0.35 + u * 0.32, 0.90 - u * 0.65, 0.78]
            } else {
                let u = (t - 0.5) * 2.0;
                [1.0, 0.67 + u * 0.30, 0.25 + u * 0.65, 0.85]
            };
            (pos, color)
        };

        let mut verts = Vec::with_capacity((nt - 1) * np * 6);
        for ti in 0..nt - 1 {
            for pi in 0..np {
                let (p00, c00) = sample(ti, pi);
                let (p10, c10) = sample(ti + 1, pi);
                let (p11, c11) = sample(ti + 1, pi + 1);
                let (p01, c01) = sample(ti, pi + 1);
                let n = normalize3(cross3(sub3(p10, p00), sub3(p01, p00)));
                verts.push(MeshVertex {
                    pos: p00,
                    normal: n,
                    color: c00,
                });
                verts.push(MeshVertex {
                    pos: p10,
                    normal: n,
                    color: c10,
                });
                verts.push(MeshVertex {
                    pos: p11,
                    normal: n,
                    color: c11,
                });
                verts.push(MeshVertex {
                    pos: p00,
                    normal: n,
                    color: c00,
                });
                verts.push(MeshVertex {
                    pos: p11,
                    normal: n,
                    color: c11,
                });
                verts.push(MeshVertex {
                    pos: p01,
                    normal: n,
                    color: c01,
                });
            }
        }
        self.set_farfield_mesh(verts);
    }

    fn rebuild_combined_mesh(&mut self) {
        let mut out = Vec::new();
        if self.show_solid {
            out.extend_from_slice(&self.geom_mesh);
        }
        if self.show_farfield && !self.farfield_mesh.is_empty() {
            out.extend_from_slice(&self.farfield_mesh);
        }
        self.combined_mesh = Arc::new(out);
        self.mesh_gen = self.mesh_gen.wrapping_add(1).max(1);
    }

    fn norm_pt(&self, p: [f64; 3]) -> [f32; 3] {
        [
            ((p[0] - self.scene_center[0]) * self.scene_inv_extent) as f32,
            ((p[1] - self.scene_center[1]) * self.scene_inv_extent) as f32,
            ((p[2] - self.scene_center[2]) * self.scene_inv_extent) as f32,
        ]
    }

    /// Render 3D viewport controls and interactive orbit canvas.
    /// Returns `true` if the user changed the live 3D cut plane/index/quantity.
    #[allow(clippy::too_many_arguments)]
    pub fn ui(
        &mut self,
        ui: &mut egui::Ui,
        plane: &mut SlicePlane,
        slice_index: &mut usize,
        quantity: &mut FieldQuantity,
        colormap: &mut Colormap,
        log_scale: &mut bool,
        db_floor: &mut f32,
        peak_scale: f32,
        slice_frame: Option<&crate::viewport::SliceFrame>,
    ) -> bool {
        let mut slice_changed = false;

        // Single slim full-width strip: live slice controls (left) + FIT & compact DISPLAY menu (right).
        full_width_bar(ui, BG, Margin::symmetric(8, 3), |ui| {
            ui.horizontal(|ui| {
                if self.show_cut_plane {
                    for p in SlicePlane::ALL {
                        let lbl = match p {
                            SlicePlane::Xy => "XY",
                            SlicePlane::Xz => "XZ",
                            SlicePlane::Yz => "YZ",
                        };
                        if toggle_button(ui, lbl, *plane == p).clicked() && *plane != p {
                            *plane = p;
                            if let Some(g) = &self.grid {
                                *slice_index = match p {
                                    SlicePlane::Xy => g.nz() / 2,
                                    SlicePlane::Xz => g.ny() / 2,
                                    SlicePlane::Yz => g.nx() / 2,
                                };
                            }
                            slice_changed = true;
                        }
                    }
                    if let Some(g) = &self.grid {
                        let max_i = match *plane {
                            SlicePlane::Xy => g.nz().saturating_sub(1),
                            SlicePlane::Xz => g.ny().saturating_sub(1),
                            SlicePlane::Yz => g.nx().saturating_sub(1),
                        };
                        let mut idx = (*slice_index).min(max_i);
                        if ui
                            .add(egui::Slider::new(&mut idx, 0..=max_i).prefix("CUT:"))
                            .changed()
                        {
                            *slice_index = idx;
                            slice_changed = true;
                        }
                    }
                    egui::ComboBox::from_id_salt("qty_3d_combo")
                        .selected_text(quantity.label())
                        .width(56.0)
                        .show_ui(ui, |ui| {
                            for q in FieldQuantity::ALL {
                                if ui.selectable_value(quantity, q, q.label()).changed() {
                                    slice_changed = true;
                                }
                            }
                        });
                } else if let Some(g) = &self.grid {
                    let (bmin, bmax) = g.bounds();
                    ui.label(
                        RichText::new(format!(
                            "DOMAIN {:.1} x {:.1} x {:.1} mm",
                            (bmax[0] - bmin[0]) * 1e3,
                            (bmax[1] - bmin[1]) * 1e3,
                            (bmax[2] - bmin[2]) * 1e3,
                        ))
                        .color(TEXT_MUTED)
                        .small(),
                    );
                }

                ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                    ui.menu_button("DISPLAY", |ui| {
                        ui.label(RichText::new("CAMERA").color(TEXT_MUTED).small());
                        ui.horizontal(|ui| {
                            if subtle_button(ui, "ISO").on_hover_text("Key 0").clicked() {
                                self.yaw = 0.72;
                                self.pitch = 0.58;
                                self.target = [0.0; 3];
                                ui.close();
                            }
                            if subtle_button(ui, "TOP").on_hover_text("Key 7").clicked() {
                                self.yaw = 0.0;
                                self.pitch = 1.54;
                                self.target = [0.0; 3];
                                ui.close();
                            }
                            if subtle_button(ui, "FRONT").on_hover_text("Key 1").clicked() {
                                self.yaw = 0.0;
                                self.pitch = 0.05;
                                self.target = [0.0; 3];
                                ui.close();
                            }
                        });
                        ui.separator();
                        ui.label(RichText::new("LAYERS").color(TEXT_MUTED).small());
                        ui.checkbox(&mut self.show_solid, "Solid Geometry");
                        ui.checkbox(&mut self.show_wireframe, "Wireframe Grid Box");
                        ui.checkbox(&mut self.show_cut_plane, "Live Field Cut Plane");
                        if !self.farfield_mesh.is_empty() {
                            ui.checkbox(&mut self.show_farfield, "3D Radiation Lobe");
                        }
                        if self.show_cut_plane {
                            ui.separator();
                            ui.label(RichText::new("CUT PLANE").color(TEXT_MUTED).small());
                            ui.checkbox(log_scale, "Logarithmic (dB) Scale");
                            ui.horizontal(|ui| {
                                for cm in Colormap::ALL {
                                    if toggle_button(ui, cm.label(), *colormap == cm).clicked() {
                                        *colormap = cm;
                                    }
                                }
                            });
                            ui.add(
                                egui::Slider::new(&mut self.cut_opacity, 0.15..=1.0)
                                    .prefix("Opacity: "),
                            );
                            if *log_scale {
                                ui.add(
                                    egui::Slider::new(db_floor, -80.0..=-10.0)
                                        .prefix("Floor: ")
                                        .suffix(" dB"),
                                );
                            }
                        }
                    });
                    if subtle_button(ui, "FIT")
                        .on_hover_text("Reset camera zoom & target (F)")
                        .clicked()
                    {
                        self.distance = 2.35;
                        self.target = [0.0; 3];
                    }
                });
            });
        });

        let cur_flags = (self.show_solid, self.show_farfield);
        if cur_flags != self.last_mesh_flags {
            self.last_mesh_flags = cur_flags;
            self.rebuild_combined_mesh();
        }

        Frame::new()
            .fill(BG_DARK)
            .stroke(Stroke::new(1.0, BORDER))
            .corner_radius(CornerRadius::ZERO)
            .inner_margin(Margin::ZERO)
            .show(ui, |ui| {
                let avail = ui.available_size().max(Vec2::splat(64.0));
                let (rect, resp) = ui.allocate_exact_size(avail, egui::Sense::drag());

                // Single-key CAD camera shortcuts when hovered and editor doesn't hold focus
                if resp.hovered() && !ui.ctx().egui_wants_keyboard_input() {
                    ui.input(|i| {
                        if i.key_pressed(egui::Key::F) {
                            self.distance = 2.35;
                            self.target = [0.0; 3];
                        } else if i.key_pressed(egui::Key::Num0) {
                            self.yaw = 0.72;
                            self.pitch = 0.58;
                            self.target = [0.0; 3];
                        } else if i.key_pressed(egui::Key::Num7) {
                            self.yaw = 0.0;
                            self.pitch = 1.54;
                            self.target = [0.0; 3];
                        } else if i.key_pressed(egui::Key::Num1) {
                            self.yaw = 0.0;
                            self.pitch = 0.05;
                            self.target = [0.0; 3];
                        }
                    });
                }

                // Orbit with left drag, pan with right/middle drag, zoom with scroll
                if resp.dragged_by(egui::PointerButton::Primary) {
                    let d = resp.drag_delta();
                    self.yaw -= d.x * 0.008;
                    self.pitch = (self.pitch + d.y * 0.008).clamp(-1.55, 1.55);
                }
                if resp.dragged_by(egui::PointerButton::Secondary)
                    || resp.dragged_by(egui::PointerButton::Middle)
                {
                    let d = resp.drag_delta();
                    let scale = self.distance * 0.0022;
                    let right = [self.yaw.cos(), -self.yaw.sin(), 0.0];
                    self.target[0] -= right[0] * d.x * scale;
                    self.target[1] -= right[1] * d.x * scale;
                    self.target[2] += d.y * scale;
                }
                if resp.hovered() {
                    let scroll = ui.input(|i| i.smooth_scroll_delta.y);
                    if scroll.abs() > 0.01 {
                        let factor = (1.0 - scroll * 0.002).clamp(0.75, 1.35);
                        self.distance = (self.distance * factor).clamp(0.35, 12.0);
                    }
                }

                let aspect = (rect.width() / rect.height().max(1.0)).max(0.1);
                let eye = [
                    self.target[0] + self.distance * self.pitch.cos() * self.yaw.sin(),
                    self.target[1] - self.distance * self.pitch.cos() * self.yaw.cos(),
                    self.target[2] + self.distance * self.pitch.sin(),
                ];
                let view = look_at(eye, self.target, [0.0, 0.0, 1.0]);
                let proj = perspective(45.0_f32.to_radians(), aspect, 0.02, 50.0);
                let vp = mat4_mul(proj, view);

                let light_dir = normalize3([eye[0] + 0.5, eye[1] - 0.3, eye[2] + 1.2]);
                let cam = CameraUniform {
                    view_proj: vp,
                    light_dir: [light_dir[0], light_dir[1], light_dir[2], 0.0],
                };

                let cut_payload = if self.show_cut_plane
                    && let (Some(g), Some(sf)) = (&self.grid, slice_frame)
                {
                    let (bmin, bmax) = g.bounds();
                    let (origin, axis_u, axis_v, u_lines, v_lines) = match *plane {
                        SlicePlane::Xy => {
                            let z = g.z[(*slice_index).min(g.nz() - 1)];
                            let o = self.norm_pt([bmin[0], bmin[1], z]);
                            let u_end = self.norm_pt([bmax[0], bmin[1], z]);
                            let v_end = self.norm_pt([bmin[0], bmax[1], z]);
                            (o, sub3(u_end, o), sub3(v_end, o), &g.x, &g.y)
                        }
                        SlicePlane::Xz => {
                            let y = g.y[(*slice_index).min(g.ny() - 1)];
                            let o = self.norm_pt([bmin[0], y, bmin[2]]);
                            let u_end = self.norm_pt([bmax[0], y, bmin[2]]);
                            let v_end = self.norm_pt([bmin[0], y, bmax[2]]);
                            (o, sub3(u_end, o), sub3(v_end, o), &g.x, &g.z)
                        }
                        SlicePlane::Yz => {
                            let x = g.x[(*slice_index).min(g.nx() - 1)];
                            let o = self.norm_pt([x, bmin[1], bmin[2]]);
                            let u_end = self.norm_pt([x, bmax[1], bmin[2]]);
                            let v_end = self.norm_pt([x, bmin[1], bmax[2]]);
                            (o, sub3(u_end, o), sub3(v_end, o), &g.y, &g.z)
                        }
                    };
                    if self.cut_axis_plane != Some(*plane) {
                        let mut ax = Vec::with_capacity(u_lines.len() + v_lines.len());
                        push_norm_axis(&mut ax, u_lines);
                        push_norm_axis(&mut ax, v_lines);
                        self.cut_axis_cache = Arc::new(ax);
                        self.cut_axis_plane = Some(*plane);
                        self.cut_axis_gen = self.cut_axis_gen.wrapping_add(1).max(1);
                    }
                    let has_axis = u32::from(self.cut_axis_cache.len() == sf.width + sf.height);

                    Some(CutRenderPayload {
                        uniforms: CutPlaneUniform {
                            view_proj: vp,
                            origin: [origin[0], origin[1], origin[2], 1.0],
                            axis_u: [axis_u[0], axis_u[1], axis_u[2], 0.0],
                            axis_v: [axis_v[0], axis_v[1], axis_v[2], 0.0],
                            width: sf.width as u32,
                            height: sf.height as u32,
                            colormap: *colormap as u32,
                            log_scale: u32::from(*log_scale),
                            max_abs: peak_scale,
                            db_floor: *db_floor,
                            has_axis_coords: has_axis,
                            opacity: self.cut_opacity,
                        },
                        data: Arc::clone(&sf.data),
                        data_gen: sf.generation,
                        axis_coords: Arc::clone(&self.cut_axis_cache),
                        axis_gen: self.cut_axis_gen,
                    })
                } else {
                    None
                };

                let ppp = ui.ctx().pixels_per_point();
                let pw = (rect.width() * ppp).round().max(16.0) as u32;
                let ph = (rect.height() * ppp).round().max(16.0) as u32;

                let cb = egui_wgpu::Callback::new_paint_callback(
                    rect,
                    Scene3DCallback {
                        pixel_size: [pw, ph],
                        cam,
                        mesh_verts: Arc::clone(&self.combined_mesh),
                        mesh_gen: self.mesh_gen,
                        line_verts: if self.show_wireframe {
                            Arc::clone(&self.geom_lines)
                        } else {
                            Arc::new(Vec::new())
                        },
                        line_gen: self.line_gen,
                        cut_payload,
                    },
                );
                let painter = ui.painter().with_clip_rect(rect);
                painter.add(cb);

                // Corner XYZ axis triad gizmo (bottom-right)
                if rect.width() > 160.0 && rect.height() > 110.0 {
                    let origin = Pos2::new(rect.right() - 36.0, rect.bottom() - 36.0);
                    let len = 22.0;
                    let axes: [(&str, [f32; 3], Color32); 3] = [
                        ("X", [1.0, 0.0, 0.0], ERR),
                        ("Y", [0.0, 1.0, 0.0], OK),
                        ("Z", [0.0, 0.0, 1.0], Color32::from_rgb(0x4f, 0xc3, 0xf7)),
                    ];
                    for (lbl, dir, col) in axes {
                        let sx = view[0][0] * dir[0] + view[1][0] * dir[1] + view[2][0] * dir[2];
                        let sy = view[0][1] * dir[0] + view[1][1] * dir[1] + view[2][1] * dir[2];
                        let tip = Pos2::new(origin.x + sx * len, origin.y - sy * len);
                        painter.line_segment([origin, tip], Stroke::new(1.8, col));
                        painter.text(
                            Pos2::new(origin.x + sx * (len + 8.0), origin.y - sy * (len + 8.0)),
                            egui::Align2::CENTER_CENTER,
                            lbl,
                            egui::FontId::monospace(9.5),
                            col,
                        );
                    }
                }

                let mut hint = String::from("LMB: ORBIT | RMB: PAN | SCROLL: ZOOM | 0/7/1/F: CAM");
                if let Some(g) = &self.grid {
                    let (bmin, bmax) = g.bounds();
                    hint.push_str(&format!(
                        "  |  {:.1}x{:.1}x{:.1} mm",
                        (bmax[0] - bmin[0]) * 1e3,
                        (bmax[1] - bmin[1]) * 1e3,
                        (bmax[2] - bmin[2]) * 1e3,
                    ));
                }
                painter.text(
                    rect.left_bottom() + Vec2::new(8.0, -8.0),
                    egui::Align2::LEFT_BOTTOM,
                    hint,
                    egui::FontId::monospace(10.0),
                    TEXT_MUTED,
                );
            });

        slice_changed
    }
}

// ---------------------------------------------------------------------------
// Minimal 3D Linear Algebra & Primitive Tessellation Helpers
// ---------------------------------------------------------------------------

fn push_norm_axis(out: &mut Vec<f32>, lines: &[f64]) {
    let lo = lines.first().copied().unwrap_or(0.0);
    let hi = lines.last().copied().unwrap_or(1.0);
    let span = (hi - lo).max(1e-12);
    for &v in lines {
        out.push(((v - lo) / span) as f32);
    }
}

fn sub3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn cross3(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn dot3(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let l = dot3(v, v).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn look_at(eye: [f32; 3], target: [f32; 3], up: [f32; 3]) -> [[f32; 4]; 4] {
    let f = normalize3(sub3(target, eye));
    let s = normalize3(cross3(f, up));
    let u = cross3(s, f);
    [
        [s[0], u[0], -f[0], 0.0],
        [s[1], u[1], -f[1], 0.0],
        [s[2], u[2], -f[2], 0.0],
        [-dot3(s, eye), -dot3(u, eye), dot3(f, eye), 1.0],
    ]
}

fn perspective(fov_y: f32, aspect: f32, near: f32, far: f32) -> [[f32; 4]; 4] {
    let f = 1.0 / (0.5 * fov_y).tan();
    let nf = 1.0 / (near - far);
    [
        [f / aspect, 0.0, 0.0, 0.0],
        [0.0, f, 0.0, 0.0],
        [0.0, 0.0, far * nf, -1.0],
        [0.0, 0.0, near * far * nf, 0.0],
    ]
}

fn mat4_mul(a: [[f32; 4]; 4], b: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut out = [[0.0f32; 4]; 4];
    for c in 0..4 {
        for r in 0..4 {
            out[c][r] =
                a[0][r] * b[c][0] + a[1][r] * b[c][1] + a[2][r] * b[c][2] + a[3][r] * b[c][3];
        }
    }
    out
}

fn push_line(out: &mut Vec<MeshVertex>, a: [f32; 3], b: [f32; 3], color: [f32; 4]) {
    let n = [0.0, 0.0, 1.0];
    out.push(MeshVertex {
        pos: a,
        normal: n,
        color,
    });
    out.push(MeshVertex {
        pos: b,
        normal: n,
        color,
    });
}

fn push_quad(
    out: &mut Vec<MeshVertex>,
    p0: [f32; 3],
    p1: [f32; 3],
    p2: [f32; 3],
    p3: [f32; 3],
    normal: [f32; 3],
    color: [f32; 4],
) {
    let v = |pos| MeshVertex { pos, normal, color };
    out.extend_from_slice(&[v(p0), v(p1), v(p2), v(p0), v(p2), v(p3)]);
}

fn push_box_solid(out: &mut Vec<MeshVertex>, lo: [f32; 3], hi: [f32; 3], c: [f32; 4]) {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    // +Z, -Z, +Y, -Y, +X, -X
    push_quad(
        out,
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
        [0.0, 0.0, 1.0],
        c,
    );
    push_quad(
        out,
        [x0, y1, z0],
        [x1, y1, z0],
        [x1, y0, z0],
        [x0, y0, z0],
        [0.0, 0.0, -1.0],
        c,
    );
    push_quad(
        out,
        [x0, y1, z0],
        [x0, y1, z1],
        [x1, y1, z1],
        [x1, y1, z0],
        [0.0, 1.0, 0.0],
        c,
    );
    push_quad(
        out,
        [x0, y0, z1],
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y0, z1],
        [0.0, -1.0, 0.0],
        c,
    );
    push_quad(
        out,
        [x1, y0, z0],
        [x1, y1, z0],
        [x1, y1, z1],
        [x1, y0, z1],
        [1.0, 0.0, 0.0],
        c,
    );
    push_quad(
        out,
        [x0, y1, z0],
        [x0, y0, z0],
        [x0, y0, z1],
        [x0, y1, z1],
        [-1.0, 0.0, 0.0],
        c,
    );
}

fn push_box_wireframe(out: &mut Vec<MeshVertex>, lo: [f32; 3], hi: [f32; 3], c: [f32; 4]) {
    let [x0, y0, z0] = lo;
    let [x1, y1, z1] = hi;
    let pts = [
        [x0, y0, z0],
        [x1, y0, z0],
        [x1, y1, z0],
        [x0, y1, z0],
        [x0, y0, z1],
        [x1, y0, z1],
        [x1, y1, z1],
        [x0, y1, z1],
    ];
    let edges = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 0),
        (4, 5),
        (5, 6),
        (6, 7),
        (7, 4),
        (0, 4),
        (1, 5),
        (2, 6),
        (3, 7),
    ];
    for (a, b) in edges {
        push_line(out, pts[a], pts[b], c);
    }
}

fn push_cylinder_solid(
    out: &mut Vec<MeshVertex>,
    p0: [f32; 3],
    p1: [f32; 3],
    radius: f32,
    segs: usize,
    c: [f32; 4],
) {
    let axis = normalize3(sub3(p1, p0));
    let up = if axis[2].abs() < 0.9 {
        [0.0, 0.0, 1.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let u = normalize3(cross3(axis, up));
    let v = cross3(axis, u);
    for s in 0..segs {
        let a0 = (s as f32 / segs as f32) * std::f32::consts::TAU;
        let a1 = ((s + 1) as f32 / segs as f32) * std::f32::consts::TAU;
        let n0 = [
            u[0] * a0.cos() + v[0] * a0.sin(),
            u[1] * a0.cos() + v[1] * a0.sin(),
            u[2] * a0.cos() + v[2] * a0.sin(),
        ];
        let n1 = [
            u[0] * a1.cos() + v[0] * a1.sin(),
            u[1] * a1.cos() + v[1] * a1.sin(),
            u[2] * a1.cos() + v[2] * a1.sin(),
        ];
        let q0 = [
            p0[0] + n0[0] * radius,
            p0[1] + n0[1] * radius,
            p0[2] + n0[2] * radius,
        ];
        let q1 = [
            p0[0] + n1[0] * radius,
            p0[1] + n1[1] * radius,
            p0[2] + n1[2] * radius,
        ];
        let q2 = [
            p1[0] + n1[0] * radius,
            p1[1] + n1[1] * radius,
            p1[2] + n1[2] * radius,
        ];
        let q3 = [
            p1[0] + n0[0] * radius,
            p1[1] + n0[1] * radius,
            p1[2] + n0[2] * radius,
        ];
        let nm = normalize3([n0[0] + n1[0], n0[1] + n1[1], n0[2] + n1[2]]);
        push_quad(out, q0, q1, q2, q3, nm, c);
    }
}

fn push_sphere_solid(
    out: &mut Vec<MeshVertex>,
    center: [f32; 3],
    radius: f32,
    stacks: usize,
    slices: usize,
    c: [f32; 4],
) {
    let pt = |theta: f32, phi: f32| -> ([f32; 3], [f32; 3]) {
        let n = [
            theta.sin() * phi.cos(),
            theta.sin() * phi.sin(),
            theta.cos(),
        ];
        let p = [
            center[0] + n[0] * radius,
            center[1] + n[1] * radius,
            center[2] + n[2] * radius,
        ];
        (p, n)
    };
    for i in 0..stacks {
        let t0 = (i as f32 / stacks as f32) * std::f32::consts::PI;
        let t1 = ((i + 1) as f32 / stacks as f32) * std::f32::consts::PI;
        for j in 0..slices {
            let p0 = (j as f32 / slices as f32) * std::f32::consts::TAU;
            let p1 = ((j + 1) as f32 / slices as f32) * std::f32::consts::TAU;
            let (v00, n00) = pt(t0, p0);
            let (v10, _) = pt(t1, p0);
            let (v11, _) = pt(t1, p1);
            let (v01, _) = pt(t0, p1);
            push_quad(out, v00, v10, v11, v01, n00, c);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn update_scene_preserve_camera_keeps_orbit_state() {
        let mut vp = Viewport3D {
            yaw: 1.23,
            pitch: -0.42,
            distance: 3.15,
            target: [0.1, -0.2, 0.3],
            ..Default::default()
        };

        let s1 = gpuems_lua::eval_scene(
            r#"
ems.uniform_grid({ nx = 24, ny = 24, nz = 24, dx = 1e-3 })
ems.material("copper", { pec = true })
ems.box("copper", { start = { 0, 0, 0 }, stop = { 4e-3, 4e-3, 1e-3 }, priority = 10 })
"#,
        )
        .unwrap()
        .scene;
        vp.update_scene_preserve_camera(&s1);
        assert!(!vp.geom_mesh.is_empty());
        assert_eq!(vp.yaw, 1.23);
        assert_eq!(vp.pitch, -0.42);
        assert_eq!(vp.distance, 3.15);
        assert_eq!(vp.target, [0.1, -0.2, 0.3]);

        let s2 = gpuems_lua::eval_scene(
            r#"
ems.uniform_grid({ nx = 24, ny = 24, nz = 24, dx = 1e-3 })
ems.material("copper", { pec = true })
ems.box("copper", { start = { 0, 0, 0 }, stop = { 4e-3, 4e-3, 1e-3 }, priority = 10 })
ems.box("copper", { start = { 6e-3, 0, 0 }, stop = { 10e-3, 4e-3, 1e-3 }, priority = 10 })
"#,
        )
        .unwrap()
        .scene;
        let prev_verts = vp.geom_mesh.len();
        vp.update_scene_preserve_camera(&s2);
        assert!(vp.geom_mesh.len() > prev_verts);
        assert_eq!(vp.yaw, 1.23);
        assert_eq!(vp.pitch, -0.42);
        assert_eq!(vp.distance, 3.15);
        assert_eq!(vp.target, [0.1, -0.2, 0.3]);
    }
}
