//! Le rendu de la scène — étape 2 : un cube en 3D.
//!
//! Nouveautés par rapport au triangle :
//! - la géométrie vit dans des buffers GPU ([`crate::mesh`]) ;
//! - une matrice caméra ([`crate::camera`]) est envoyée au shader via un
//!   buffer « uniform » ;
//! - un **tampon de profondeur** (depth buffer) : pour chaque pixel, le GPU
//!   garde la distance du triangle le plus proche déjà dessiné, et rejette
//!   tout fragment plus lointain. Sans lui, les faces se dessineraient
//!   dans l'ordre de soumission, pas dans l'ordre de la scène.
//!
//! Le `Renderer` dessine toujours dans la `TextureView` qu'on lui donne,
//! fenêtre ou hors écran.

use glam::Mat4;
use wgpu::util::DeviceExt;

use crate::camera::Camera;
use crate::mesh::{self, Vertex};

/// La couleur de fond, un bleu nuit presque noir.
pub const CLEAR_COLOR: wgpu::Color = wgpu::Color {
    r: 0.013,
    g: 0.013,
    b: 0.025,
    a: 1.0,
};

/// Format du tampon de profondeur : 32 bits de précision par pixel.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Les données envoyées au shader à chaque image. Doit correspondre
/// exactement à `struct Uniforms` dans cube.wgsl, octet pour octet.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    mvp: Mat4,
}

pub struct Renderer {
    pipeline: wgpu::RenderPipeline,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    index_count: u32,
    uniform_buffer: wgpu::Buffer,
    uniform_bind_group: wgpu::BindGroup,
    depth_view: wgpu::TextureView,
    width: u32,
    height: u32,
    pub camera: Camera,
}

impl Renderer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("cube.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/cube.wgsl").into()),
        });

        // --- La géométrie, copiée une fois pour toutes dans la VRAM ------
        let (vertices, indices) = mesh::cube();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("vertex buffer cube"),
            contents: bytemuck::cast_slice(&vertices),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("index buffer cube"),
            contents: bytemuck::cast_slice(&indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // --- Le buffer uniform et son « bind group » ---------------------
        // Un bind group, c'est le paquet de ressources (buffers, textures)
        // qu'un shader peut lire, et le layout en est le contrat.
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms"),
            size: std::mem::size_of::<Uniforms>() as u64,
            // COPY_DST : le CPU écrira dedans à chaque image.
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layout uniforms"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });
        let uniform_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group uniforms"),
            layout: &uniform_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: uniform_buffer.as_entire_binding(),
            }],
        });

        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("layout pipeline cube"),
            bind_group_layouts: &[&uniform_layout],
            push_constant_ranges: &[],
        });

        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline cube"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[Vertex::layout()],
            },
            primitive: wgpu::PrimitiveState {
                // Élimine les faces vues de dos (l'intérieur du cube) :
                // moitié moins de pixels à colorier.
                cull_mode: Some(wgpu::Face::Back),
                ..Default::default()
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                // Un fragment passe s'il est PLUS PROCHE que ce qui est
                // déjà dessiné (profondeur plus petite).
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self {
            pipeline,
            vertex_buffer,
            index_buffer,
            index_count: indices.len() as u32,
            uniform_buffer,
            uniform_bind_group,
            depth_view: Self::create_depth(device, width, height),
            width,
            height,
            camera: Camera::default_orbit(),
        }
    }

    /// Le tampon de profondeur a la taille exacte de l'image : il doit
    /// être recréé quand la fenêtre change de taille.
    fn create_depth(device: &wgpu::Device, width: u32, height: u32) -> wgpu::TextureView {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("tampon de profondeur"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        texture.create_view(&Default::default())
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        self.depth_view = Self::create_depth(device, width, height);
    }

    /// Dessine une image complète : le cube, tourné selon `time_secs`.
    pub fn render(
        &self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        time_secs: f32,
    ) {
        // La matrice « modèle » : la transformation propre à l'objet.
        // Ici, une rotation continue autour de l'axe vertical.
        let model = Mat4::from_rotation_y(time_secs * 0.8);
        let aspect = self.width as f32 / self.height.max(1) as f32;
        let uniforms = Uniforms {
            mvp: self.camera.view_projection(aspect) * model,
        };
        // Envoi CPU → GPU des uniforms de cette image.
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("passe principale"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(CLEAR_COLOR),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &self.depth_view,
                depth_ops: Some(wgpu::Operations {
                    // 1.0 = « infiniment loin » : on repart d'un tampon vide.
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.uniform_bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.set_index_buffer(self.index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        pass.draw_indexed(0..self.index_count, 0, 0..1);
    }
}
