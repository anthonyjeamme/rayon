//! La BRUME VOLUMÉTRIQUE : la grille de brume collée à la caméra (voir
//! shaders/fog.wgsl) — ses textures, ses deux passes, ses réglages.
//!
//! Trois textures 3D de 160 × 90 × 64 cases (rgba16f, ~7 Mo chacune) :
//! deux pour l'INJECTION, en alternance (l'image du jour écrit l'une et
//! lit l'autre, celle d'hier), et une pour le CUMUL que lit le noyau
//! principal. Les passes ne tournent que si la grille est active (Gap,
//! brume non nulle).

use glam::Vec3;

/// Les dimensions de la grille : x, y suivent l'écran (16:9), z les
/// tranches de profondeur.
pub(crate) const DIMS: [u32; 3] = [160, 90, 64];
/// Les tranches vont de 1 m à 1 200 m, en progression géométrique (+12 %
/// par tranche) : fines près de l'œil, là où les rayons de lumière se
/// voient, épaisses au loin. Au-delà, la brume lisse de l'étape 1
/// prend le relais (le noyau la raccorde).
pub(crate) const NEAR: f32 = 1.0;
pub(crate) const FAR: f32 = 1200.0;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(crate) struct FogUniforms {
    pub(crate) eye: [f32; 3],
    pub(crate) time: f32,
    pub(crate) right: [f32; 3],
    pub(crate) half_w: f32,
    pub(crate) up: [f32; 3],
    pub(crate) half_h: f32,
    pub(crate) forward: [f32; 3],
    pub(crate) frame: u32,
    pub(crate) prev_eye: [f32; 3],
    pub(crate) prev_half_w: f32,
    pub(crate) prev_right: [f32; 3],
    pub(crate) prev_half_h: f32,
    pub(crate) prev_up: [f32; 3],
    pub(crate) history: f32,
    pub(crate) prev_forward: [f32; 3],
    pub(crate) sun_on: f32,
    pub(crate) to_sun: [f32; 3],
    pub(crate) g: f32,
    pub(crate) sun_energy: [f32; 3],
    pub(crate) density: f32,
    pub(crate) sky: [f32; 3],
    pub(crate) height: f32,
    pub(crate) wind: [f32; 3],
    pub(crate) base: f32,
    pub(crate) near: f32,
    pub(crate) far: f32,
    pub(crate) patchiness: f32,
    pub(crate) air_density: f32,
    pub(crate) dims: [u32; 3],
    pub(crate) air_g: f32,
    pub(crate) rayleigh: f32,
    pub(crate) pad1: f32,
    pub(crate) pad2: f32,
    pub(crate) pad3: f32,
    /// La POUSSIÈRE d'un volume clos (la salle aux rayons de Gap) : sa
    /// boîte, sa densité (1/m, 0 = aucune) et sa diffusion.
    pub(crate) dust_min: [f32; 3],
    pub(crate) dust_density: f32,
    pub(crate) dust_max: [f32; 3],
    pub(crate) dust_g: f32,
    /// Les deux OUVERTURES du volume clos (voir world::hall_openings) :
    /// rectangles (min, max) à x constant ; `open_count` en compte 0 ou 2.
    pub(crate) open0_min: [f32; 3],
    pub(crate) open_count: u32,
    pub(crate) open0_max: [f32; 3],
    /// L'épaisseur du mur percé (m).
    pub(crate) open_wall: f32,
    pub(crate) open1_min: [f32; 3],
    pub(crate) open_pad1: f32,
    pub(crate) open1_max: [f32; 3],
    pub(crate) open_pad2: f32,
}

pub(crate) struct FogGrid {
    uniform: wgpu::Buffer,
    /// Les deux grilles d'injection (alternées) et leurs vues.
    _grids: [wgpu::Texture; 2],
    /// [injection lisant hier = grille 1−i, écrivant la grille i].
    inject_groups: [wgpu::BindGroup; 2],
    /// [intégration lisant la grille i].
    integrate_groups: [wgpu::BindGroup; 2],
    _integrated: wgpu::Texture,
    /// Le CUMUL (rgb = lumière renvoyée, a = transmittance), lu par le
    /// noyau principal.
    pub(crate) integrated_view: wgpu::TextureView,
    /// L'échantillonneur linéaire, bords serrés.
    pub(crate) sampler: wgpu::Sampler,
    inject_pipeline: wgpu::ComputePipeline,
    integrate_pipeline: wgpu::ComputePipeline,
    /// Les uniformes, seuls (le groupe 0 de l'intégration).
    uniforms_group: wgpu::BindGroup,
    /// La dernière grille écrite (l'historique de la suivante), et si
    /// elle vaut quelque chose.
    parity: usize,
    history_valid: bool,
}

impl FogGrid {
    pub(crate) fn new(device: &wgpu::Device, tlas: &wgpu::Tlas) -> Self {
        let tex3d = |label: &str| {
            device.create_texture(&wgpu::TextureDescriptor {
                label: Some(label),
                size: wgpu::Extent3d {
                    width: DIMS[0],
                    height: DIMS[1],
                    depth_or_array_layers: DIMS[2],
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: wgpu::TextureFormat::Rgba16Float,
                usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
        };
        let grids = [tex3d("grille de brume A"), tex3d("grille de brume B")];
        let integrated = tex3d("brume cumulée");
        let grid_views: Vec<wgpu::TextureView> =
            grids.iter().map(|t| t.create_view(&Default::default())).collect();
        let integrated_view = integrated.create_view(&Default::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("brume linéaire"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let uniform = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniformes de la brume"),
            size: std::mem::size_of::<FogUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("fog.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/fog.wgsl").into()),
        });
        let entry = |binding, visibility, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty,
            count: None,
        };
        let c = wgpu::ShaderStages::COMPUTE;
        let sampled = wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        };
        let storage = wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format: wgpu::TextureFormat::Rgba16Float,
            view_dimension: wgpu::TextureViewDimension::D3,
        };
        let layout0 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("brume : injection"),
            entries: &[
                entry(
                    0,
                    c,
                    wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                ),
                entry(1, c, wgpu::BindingType::AccelerationStructure { vertex_return: false }),
                entry(2, c, sampled),
                entry(3, c, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering)),
                entry(4, c, storage),
            ],
        });
        let layout1 = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("brume : intégration"),
            entries: &[entry(0, c, sampled), entry(1, c, storage)],
        });
        let inject_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("brume : injection"),
            bind_group_layouts: &[Some(&layout0)],
            immediate_size: 0,
        });
        // L'intégration lit aussi les uniformes (groupe 0) — sans y
        // toucher aux textures d'injection : un groupe 0 dédié, sans elles.
        let layout0_integrate = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("brume : uniformes"),
            entries: &[entry(
                0,
                c,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            )],
        });
        let integrate_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("brume : intégration"),
            bind_group_layouts: &[Some(&layout0_integrate), Some(&layout1)],
            immediate_size: 0,
        });
        let pipeline = |label: &str, layout: &wgpu::PipelineLayout, entry_point: &str| {
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(label),
                layout: Some(layout),
                module: &module,
                entry_point: Some(entry_point),
                compilation_options: Default::default(),
                cache: None,
            })
        };
        let inject_pipeline = pipeline("brume : injection", &inject_layout, "inject_main");
        let integrate_pipeline = pipeline("brume : intégration", &integrate_layout, "integrate_main");

        let inject_groups = [0usize, 1].map(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("brume : injection"),
                layout: &layout0,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::AccelerationStructure(tlas),
                    },
                    wgpu::BindGroupEntry {
                        binding: 2,
                        resource: wgpu::BindingResource::TextureView(&grid_views[1 - i]),
                    },
                    wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::Sampler(&sampler) },
                    wgpu::BindGroupEntry {
                        binding: 4,
                        resource: wgpu::BindingResource::TextureView(&grid_views[i]),
                    },
                ],
            })
        });
        let uniforms_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("brume : uniformes"),
            layout: &layout0_integrate,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniform.as_entire_binding() }],
        });
        let integrate_groups = [0usize, 1].map(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("brume : intégration"),
                layout: &layout1,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&grid_views[i]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&integrated_view),
                    },
                ],
            })
        });
        FogGrid {
            uniform,
            _grids: grids,
            inject_groups,
            integrate_groups,
            _integrated: integrated,
            integrated_view,
            sampler,
            inject_pipeline,
            integrate_pipeline,
            parity: 0,
            history_valid: false,
            uniforms_group,
        }
    }

    /// L'historique ne vaut plus rien (téléportation, reprise).
    pub(crate) fn reset(&mut self) {
        self.history_valid = false;
    }

    /// Les deux passes de l'image : injection (dans la grille du jour,
    /// en lisant celle d'hier), puis intégration.
    pub(crate) fn dispatch(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        mut uniforms: FogUniforms,
    ) {
        let cur = 1 - self.parity;
        uniforms.history = if self.history_valid { 1.0 } else { 0.0 };
        uniforms.near = NEAR;
        uniforms.far = FAR;
        uniforms.dims = DIMS;
        queue.write_buffer(&self.uniform, 0, bytemuck::bytes_of(&uniforms));
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("brume volumétrique"),
            timestamp_writes: None,
        });
        pass.set_pipeline(&self.inject_pipeline);
        pass.set_bind_group(0, &self.inject_groups[cur], &[]);
        pass.dispatch_workgroups(DIMS[0].div_ceil(4), DIMS[1].div_ceil(4), DIMS[2].div_ceil(4));
        pass.set_pipeline(&self.integrate_pipeline);
        pass.set_bind_group(0, &self.uniforms_group, &[]);
        pass.set_bind_group(1, &self.integrate_groups[cur], &[]);
        pass.dispatch_workgroups(DIMS[0].div_ceil(8), DIMS[1].div_ceil(8), 1);
        drop(pass);
        self.parity = cur;
        self.history_valid = true;
    }
}

/// La direction VERS le soleil à une heure du jour (heure solaire, 6 h
/// → lever à l'est, 12 h → plein sud à 60° de haut, 18 h → coucher à
/// l'ouest). Monde : +x à l'est, +z au sud. Hors de 6 h–18 h, le soleil
/// est sous l'horizon : on le tient à peine au-dessus (la nuit, il est
/// éteint de toute façon).
pub fn sun_towards(hour: f32) -> Vec3 {
    let a = std::f32::consts::PI * ((hour - 6.0) / 12.0).clamp(0.0, 1.0);
    let el = (60f32.to_radians() * a.sin()).max(2f32.to_radians());
    Vec3::new(a.cos() * el.cos(), el.sin(), a.sin() * el.cos()).normalize()
}
