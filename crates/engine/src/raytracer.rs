//! Le raytracer v0 — brute force, en compute shader.
//!
//! Là où le [`Renderer`](crate::renderer::Renderer) donne des triangles au
//! GPU et le laisse les projeter, le raytracer fait l'inverse : pour chaque
//! pixel, un programme ([`shaders/raytrace.wgsl`]) lance un rayon dans la
//! scène et calcule ce qu'il voit. Aucune structure d'accélération encore :
//! chaque rayon teste TOUS les objets. Lent, mais correct — c'est notre
//! référence, celle que le BVH puis les cœurs RT devront battre.
//!
//! Le trajet d'une image : compute shader → texture de travail → recopie
//! plein écran vers la cible ([`shaders/blit.wgsl`]).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::camera::Camera;

/// Une sphère de la scène, telle que le shader la lit.
/// Miroir exact du `struct Sphere` de raytrace.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Sphere {
    pub center: [f32; 3],
    pub radius: f32,
    pub albedo: [f32; 3],
    /// 0 = mat, 1 = miroir parfait.
    pub reflectivity: f32,
}

/// Un triangle de la scène, tel que le shader le lit.
/// Miroir exact du `struct Triangle` de raytrace.wgsl (un vec3 occupe
/// 16 octets : chaque sommet traîne un f32 de rembourrage).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Triangle {
    pub v0: [f32; 3],
    /// Rembourrage GPU recyclé en méta-donnée CPU : 1.0 = ce triangle
    /// se déforme (l'ondulation du tore). Le shader ne le lit jamais.
    pub deformable: f32,
    pub v1: [f32; 3],
    _pad1: f32,
    pub v2: [f32; 3],
    _pad2: f32,
    /// Normales PAR SOMMET : le shader les interpole sur la surface du
    /// triangle (« smooth shading »). C'est ce qui fait paraître ronde
    /// une surface faite de facettes plates — sans ça, chaque facette a
    /// sa normale et l'éclairage saute d'une facette à l'autre.
    pub n0: [f32; 3],
    _pad3: f32,
    pub n1: [f32; 3],
    _pad4: f32,
    pub n2: [f32; 3],
    _pad5: f32,
    pub albedo: [f32; 3],
    pub reflectivity: f32,
}

impl Triangle {
    /// Triangle « lisse » : une normale par sommet (surfaces courbes).
    #[allow(clippy::too_many_arguments)]
    pub fn smooth(
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        albedo: [f32; 3],
        reflectivity: f32,
        deformable: bool,
    ) -> Self {
        Self {
            v0: v0.to_array(),
            deformable: deformable as u32 as f32,
            v1: v1.to_array(),
            _pad1: 0.0,
            v2: v2.to_array(),
            _pad2: 0.0,
            n0: n0.to_array(),
            _pad3: 0.0,
            n1: n1.to_array(),
            _pad4: 0.0,
            n2: n2.to_array(),
            _pad5: 0.0,
            albedo,
            reflectivity,
        }
    }

    /// Triangle « plat » : la normale de la face aux trois sommets
    /// (arêtes vives voulues, comme un cube).
    pub fn flat(v0: Vec3, v1: Vec3, v2: Vec3, albedo: [f32; 3], reflectivity: f32) -> Self {
        let n = (v1 - v0).cross(v2 - v0).normalize();
        Self::smooth(v0, v1, v2, n, n, n, albedo, reflectivity, false)
    }
}

/// La déformation : une vague qui court sur les triangles marqués
/// `deformable`. Fonction PURE de la position au repos et du temps —
/// l'ordre des triangles n'a aucune importance, et le rendu reste
/// parfaitement déterministe (même temps → même image, testable).
fn deform(rest: &Triangle, time: f32) -> Triangle {
    if rest.deformable == 0.0 {
        return *rest;
    }
    const AMPLITUDE: f32 = 0.12;
    let mut t = *rest;
    for (v, n) in [
        (&mut t.v0, &mut t.n0),
        (&mut t.v1, &mut t.n1),
        (&mut t.v2, &mut t.n2),
    ] {
        let phase = 3.0 * (v[0] + v[2]) + 4.0 * time;
        v[1] += AMPLITUDE * phase.sin();
        // La vague penche aussi les normales : pour une surface déplacée
        // en hauteur, la normale s'incline à l'opposé de la pente
        // (n' ∝ (nx - ny·∂d/∂x, ny, nz - ny·∂d/∂z)).
        let slope = 3.0 * AMPLITUDE * phase.cos();
        let old = Vec3::from(*n);
        *n = Vec3::new(old.x - old.y * slope, old.y, old.z - old.y * slope)
            .normalize()
            .to_array();
    }
    t
}

/// Les triangles de la démo : le cube de l'étape 2 (réutilisé tel quel)
/// et un tore généré ici. ~1600 triangles, testés un par un par chaque
/// rayon : c'est exprès, la douleur justifiera le BVH.
pub fn demo_triangles() -> Vec<Triangle> {
    let mut triangles = Vec::new();

    // Le cube, posé sur le damier à gauche, pivoté pour le mettre en valeur.
    let (vertices, indices) = crate::mesh::cube();
    let rotation = glam::Mat3::from_rotation_y(0.55);
    let scale = 0.62;
    let position = Vec3::new(-3.3, -1.0 + scale, -0.9);
    let place = |i: u16| position + rotation * (Vec3::from(vertices[i as usize].position) * scale);
    for tri in indices.chunks(3) {
        // `flat` : arêtes vives, c'est un cube.
        triangles.push(Triangle::flat(
            place(tri[0]),
            place(tri[1]),
            place(tri[2]),
            vertices[tri[0] as usize].color,
            0.06,
        ));
    }

    // Un tore : deux angles, le tour du grand cercle (theta) et le tour
    // du tube (phi) ; on maille en quads, chaque quad donne 2 triangles.
    // Au centre de la scène, surélevé pour que l'ondulation (±0.12)
    // ne passe pas sous le sol.
    let center = Vec3::new(0.0, -0.30, 0.0);
    let (big_r, small_r) = (1.30f32, 0.45f32);
    // Maillage dense : 256 × 128 quads = 65 536 triangles. C'est 40× la
    // scène précédente — le stress test du couple BVH + refit.
    let (rings, sides) = (256u32, 128u32);
    let point = |i: u32, j: u32| {
        let theta = i as f32 / rings as f32 * std::f32::consts::TAU;
        let phi = j as f32 / sides as f32 * std::f32::consts::TAU;
        let ring_dir = Vec3::new(theta.cos(), 0.0, theta.sin());
        center + ring_dir * (big_r + small_r * phi.cos()) + Vec3::Y * (small_r * phi.sin())
    };
    // La normale EXACTE du tore : la direction du centre du tube vers la
    // surface. C'est le luxe des formes analytiques — pour un maillage
    // importé, on moyennera les normales des faces autour de chaque sommet.
    let normal = |i: u32, j: u32| {
        let theta = i as f32 / rings as f32 * std::f32::consts::TAU;
        let ring_dir = Vec3::new(theta.cos(), 0.0, theta.sin());
        let tube_center = center + ring_dir * big_r;
        (point(i, j) - tube_center).normalize()
    };
    let albedo = [0.20, 0.65, 0.60];
    for i in 0..rings {
        for j in 0..sides {
            let (a, b, c, d) = (point(i, j), point(i + 1, j), point(i + 1, j + 1), point(i, j + 1));
            let (na, nb, nc, nd) = (normal(i, j), normal(i + 1, j), normal(i + 1, j + 1), normal(i, j + 1));
            triangles.push(Triangle::smooth(a, b, c, na, nb, nc, albedo, 0.15, true));
            triangles.push(Triangle::smooth(a, c, d, na, nc, nd, albedo, 0.15, true));
        }
    }

    triangles
}

/// Les sphères de la scène. Vide pour l'instant : la vedette est le tore.
/// (Le chemin analytique reste en place, prêt à resservir.)
pub fn demo_scene() -> Vec<Sphere> {
    Vec::new()
}

/// Miroir exact du `struct RtUniforms` de raytrace.wgsl (attention aux
/// alignements : un vec3 occupe 16 octets, le champ f32 suivant se loge
/// dans le trou).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RtUniforms {
    eye: [f32; 3],
    time: f32,
    right: [f32; 3],
    half_w: f32,
    up: [f32; 3],
    half_h: f32,
    forward: [f32; 3],
    sphere_count: u32,
    size: [u32; 2],
    triangle_count: u32,
    use_bvh: u32,
}

pub struct RayTracer {
    compute_pipeline: wgpu::ComputePipeline,
    blit_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    sphere_buffer: wgpu::Buffer,
    triangle_buffer: wgpu::Buffer,
    bvh_buffer: wgpu::Buffer,
    /// La géométrie au repos (ordre du BVH), source de la déformation.
    rest_triangles: Vec<Triangle>,
    /// La géométrie de la frame courante, renvoyée au GPU à chaque image.
    current_triangles: Vec<Triangle>,
    /// L'arbre, refit à chaque image sur la géométrie courante.
    nodes: Vec<crate::bvh::BvhNode>,
    sphere_count: u32,
    triangle_count: u32,
    /// Le BVH est la voie normale ; `false` = brute force, l'oracle.
    /// Les deux doivent produire la même image — c'est testé.
    pub use_bvh: bool,
    sampler: wgpu::Sampler,
    compute_layout: wgpu::BindGroupLayout,
    blit_layout: wgpu::BindGroupLayout,
    // Dépendent de la taille de l'image : recréés au resize.
    compute_bind_group: wgpu::BindGroup,
    blit_bind_group: wgpu::BindGroup,
    width: u32,
    height: u32,
}

impl RayTracer {
    pub fn new(
        device: &wgpu::Device,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raytrace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/raytrace.wgsl").into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });

        // --- Les données de la scène ------------------------------------
        let spheres = demo_scene();
        // Un buffer de taille zéro est interdit : s'il n'y a pas de sphère,
        // on alloue une entrée factice que le shader ne lira jamais
        // (sphere_count = 0).
        let sphere_data = if spheres.is_empty() {
            vec![Sphere::zeroed()]
        } else {
            spheres.clone()
        };
        let sphere_buffer = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("sphères"),
                contents: bytemuck::cast_slice(&sphere_data),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
        // La construction du BVH réordonne les triangles (chaque feuille
        // pointe vers une plage contiguë) : elle doit précéder l'envoi.
        let mut triangles = demo_triangles();
        let build_start = std::time::Instant::now();
        let bvh_nodes = crate::bvh::build(&mut triangles);
        log::info!(
            "BVH : {} triangles → {} nœuds, {:.1} Ko, construit en {:.1} ms",
            triangles.len(),
            bvh_nodes.len(),
            (bvh_nodes.len() * std::mem::size_of::<crate::bvh::BvhNode>()) as f32 / 1024.0,
            build_start.elapsed().as_secs_f32() * 1000.0,
        );
        // COPY_DST : la géométrie et l'arbre sont réécrits à chaque image
        // (déformation + refit).
        let triangle_buffer = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("triangles"),
                contents: bytemuck::cast_slice(&triangles),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        );
        let bvh_buffer = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("nœuds BVH"),
                contents: bytemuck::cast_slice(&bvh_nodes),
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            },
        );
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms raytracer"),
            size: std::mem::size_of::<RtUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Le pipeline de calcul --------------------------------------
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layout raytracer"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("layout pipeline raytracer"),
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline raytracer"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });

        // --- Le pipeline de recopie plein écran -------------------------
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sampler blit"),
            ..Default::default()
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layout blit"),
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
        let blit_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("layout pipeline blit"),
                bind_group_layouts: &[&blit_layout],
                push_constant_ranges: &[],
            });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline blit"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        let (compute_bind_group, blit_bind_group) = Self::create_size_dependent(
            device,
            &compute_layout,
            &blit_layout,
            &uniform_buffer,
            &sphere_buffer,
            &triangle_buffer,
            &bvh_buffer,
            &sampler,
            width,
            height,
        );

        Self {
            compute_pipeline,
            blit_pipeline,
            uniform_buffer,
            sphere_buffer,
            triangle_buffer,
            bvh_buffer,
            sphere_count: spheres.len() as u32,
            triangle_count: triangles.len() as u32,
            current_triangles: triangles.clone(),
            rest_triangles: triangles,
            nodes: bvh_nodes,
            use_bvh: true,
            sampler,
            compute_layout,
            blit_layout,
            compute_bind_group,
            blit_bind_group,
            width,
            height,
        }
    }

    /// La texture de travail a la taille de l'image : (re)créée ici, avec
    /// les bind groups qui la référencent.
    #[allow(clippy::too_many_arguments)]
    fn create_size_dependent(
        device: &wgpu::Device,
        compute_layout: &wgpu::BindGroupLayout,
        blit_layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        sphere_buffer: &wgpu::Buffer,
        triangle_buffer: &wgpu::Buffer,
        bvh_buffer: &wgpu::Buffer,
        sampler: &wgpu::Sampler,
        width: u32,
        height: u32,
    ) -> (wgpu::BindGroup, wgpu::BindGroup) {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("image raytracée"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Pas de sRGB ici : les formats sRGB n'acceptent pas l'écriture
            // directe par compute. On stocke du linéaire, la recopie vers la
            // cible sRGB fera la conversion.
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());

        let compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group raytracer"),
            layout: compute_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: sphere_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: triangle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bvh_buffer.as_entire_binding(),
                },
            ],
        });
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group blit"),
            layout: blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        (compute_bind_group, blit_bind_group)
    }

    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        let (compute_bg, blit_bg) = Self::create_size_dependent(
            device,
            &self.compute_layout,
            &self.blit_layout,
            &self.uniform_buffer,
            &self.sphere_buffer,
            &self.triangle_buffer,
            &self.bvh_buffer,
            &self.sampler,
            width,
            height,
        );
        self.compute_bind_group = compute_bg;
        self.blit_bind_group = blit_bg;
    }

    pub fn render(
        &mut self,
        queue: &wgpu::Queue,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &Camera,
        time_secs: f32,
    ) {
        // --- L'animation du maillage, chaque image ----------------------
        // 1. Déformer (fonction pure du repos et du temps) ;
        // 2. Refit du BVH sur la géométrie déformée ;
        // 3. Renvoyer les deux au GPU. Pour ~1600 triangles, tout ça se
        //    mesure en microsecondes — un rebuild complet serait déjà 5 ms.
        for (current, rest) in self.current_triangles.iter_mut().zip(&self.rest_triangles) {
            *current = deform(rest, time_secs);
        }
        crate::bvh::refit(&mut self.nodes, &self.current_triangles);
        queue.write_buffer(
            &self.triangle_buffer,
            0,
            bytemuck::cast_slice(&self.current_triangles),
        );
        queue.write_buffer(&self.bvh_buffer, 0, bytemuck::cast_slice(&self.nodes));

        // La caméra décomposée en repère orthonormé pour fabriquer les
        // rayons : avant, droite, haut, et l'ouverture (tan du fov).
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let half_h = (camera.fov_y_deg.to_radians() * 0.5).tan();
        let half_w = half_h * self.width as f32 / self.height.max(1) as f32;

        let uniforms = RtUniforms {
            eye: camera.eye.to_array(),
            time: time_secs,
            right: right.to_array(),
            half_w,
            up: up.to_array(),
            half_h,
            forward: forward.to_array(),
            sphere_count: self.sphere_count,
            size: [self.width, self.height],
            triangle_count: self.triangle_count,
            use_bvh: self.use_bvh as u32,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // Passe 1 : le calcul. Un groupe de 8×8 pixels par workgroup.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe raytracing"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &self.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 2 : la recopie plein écran vers la cible.
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("passe blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.blit_pipeline);
            pass.set_bind_group(0, &self.blit_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}
