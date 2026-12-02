//! Les ressources dépendantes de la RÉSOLUTION (textures de travail,
//! bind groups) et leur reconstruction au redimensionnement.

use super::*;

/// Les ressources qui dépendent de la résolution de RENDU : recréées à
/// chaque changement de taille ou de mode DLSS.
pub(crate) struct SizeDependent {
    pub(crate) compute_bind_group: wgpu::BindGroup,
    pub(crate) blit_bind_group: wgpu::BindGroup,
    pub(crate) hdr_view: wgpu::TextureView,
    pub(crate) depth_view: wgpu::TextureView,
    pub(crate) mv_view: wgpu::TextureView,
    pub(crate) normal_rough_view: wgpu::TextureView,
    pub(crate) diffuse_view: wgpu::TextureView,
    pub(crate) specular_view: wgpu::TextureView,
    /// Distance entre le point vu et ce que son reflet touche : le guide
    /// qui empêche DLSS de traîner les reflets.
    pub(crate) spec_mv_view: wgpu::TextureView,
    /// La brume du rayon caméra (rgb prémultiplié, a = opacité).
    pub(crate) fog_view: wgpu::TextureView,
}

impl RayTracer {
    /// La texture de travail a la taille de l'image : (re)créée ici, avec
    /// les bind groups qui la référencent.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn create_size_dependent(
        device: &wgpu::Device,
        compute_layout: &wgpu::BindGroupLayout,
        blit_layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        light_buffer: &wgpu::Buffer,
        light_grid_buffer: &wgpu::Buffer,
        triangle_buffer: &wgpu::Buffer,
        tri_pos_buffer: &wgpu::Buffer,
        prev_triangle_buffer: &wgpu::Buffer,
        order_buffer: &wgpu::Buffer,
        bvh_buffer: &wgpu::Buffer,
        tlas: &wgpu::Tlas,
        base_color_view: &wgpu::TextureView,
        data_view: &wgpu::TextureView,
        energy_lut_view: &wgpu::TextureView,
        sky_view: &wgpu::TextureView,
        base_sampler: &wgpu::Sampler,
        sampler: &wgpu::Sampler,
        cache_buffer: &wgpu::Buffer,
        fog_grid: &super::volumetric::FogGrid,
        width: u32,
        height: u32,
    ) -> SizeDependent {
        // L'accumulateur : un vec4f par pixel (rgb = somme, a = compte).
        // Créé à zéro par wgpu — l'accumulation démarre proprement.
        let accum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accumulateur Monte-Carlo"),
            size: (width.max(1) as u64) * (height.max(1) as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // Les réservoirs ReSTIR : deux pages ping-pong, 32 octets par
        // pixel et par page (l'échantillon + la normale et la distance
        // pour les heuristiques de similarité — le device demande les
        // vraies limites de la carte, les 128 Mo de WebGPU ne bornent
        // plus). Créés à zéro par wgpu : M = 0 partout, la première
        // fusion n'a naturellement pas d'historique — le
        // redimensionnement remet donc aussi l'historique à neuf.
        let reservoir_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("réservoirs ReSTIR"),
            size: (width.max(1) as u64) * (height.max(1) as u64) * 2 * 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // La carte de duplication : un score f32 par pixel, créé à zéro
        // (carte inerte tant que la passe dedup n'a pas tourné).
        let dup_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carte de duplication ReSTIR"),
            size: (width.max(1) as u64) * (height.max(1) as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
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

        // Les sorties pour DLSS, à la résolution de rendu.
        let aux = |label: &str, format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: width.max(1),
                        height: height.max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let hdr_view = aux("couleur HDR (entrée DLSS)", wgpu::TextureFormat::Rgba16Float);
        let depth_view = aux("profondeur (entrée DLSS)", wgpu::TextureFormat::R32Float);
        let mv_view = aux("motion vectors (entrée DLSS)", wgpu::TextureFormat::Rg32Float);
        let normal_rough_view = aux(
            "normales+rugosité (entrée DLSS-RR)",
            wgpu::TextureFormat::Rgba16Float,
        );
        let diffuse_view = aux("albedo diffus (entrée DLSS-RR)", wgpu::TextureFormat::Rgba8Unorm);
        let specular_view = aux(
            "albedo spéculaire (entrée DLSS-RR)",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let spec_mv_view = aux(
            "motion vectors des reflets (entrée DLSS-RR)",
            wgpu::TextureFormat::Rg32Float,
        );
        let fog_view = aux(
            "brume du rayon caméra (entrée transparence DLSS-RR)",
            wgpu::TextureFormat::Rgba16Float,
        );

        let compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group raytracer"),
            layout: compute_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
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
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: accum_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&mv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: order_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: prev_triangle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&normal_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&diffuse_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&specular_view),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(&spec_mv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 27,
                    resource: wgpu::BindingResource::TextureView(&fog_view),
                },
                wgpu::BindGroupEntry {
                    binding: 28,
                    resource: wgpu::BindingResource::TextureView(&fog_grid.integrated_view),
                },
                wgpu::BindGroupEntry {
                    binding: 29,
                    resource: wgpu::BindingResource::Sampler(&fog_grid.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::TextureView(energy_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: wgpu::BindingResource::TextureView(sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: tri_pos_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::TextureView(base_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::Sampler(base_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::AccelerationStructure(tlas),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: wgpu::BindingResource::TextureView(data_view),
                },
                wgpu::BindGroupEntry {
                    binding: 23,
                    resource: reservoir_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 24,
                    resource: dup_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: cache_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 26,
                    resource: light_grid_buffer.as_entire_binding(),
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
        SizeDependent {
            compute_bind_group,
            blit_bind_group,
            hdr_view,
            depth_view,
            mv_view,
            normal_rough_view,
            diffuse_view,
            specular_view,
            spec_mv_view,
            fog_view,
        }
    }

    pub(crate) fn rebuild_size_dependent(&mut self, device: &wgpu::Device) {
        self.size_dep = Self::create_size_dependent(
            device,
            &self.compute_layout,
            &self.blit_layout,
            &self.uniform_buffer,
            &self.light_buffer,
            &self.light_grid_buffer,
            &self.triangle_buffer,
            &self.tri_pos_buffer,
            &self.prev_triangle_buffer,
            &self.order_buffer,
            &self.bvh_buffer,
            &self.tlas,
            &self.base_color_view,
            &self.data_view,
            &self.energy_lut_view,
            &self.sky_view,
            &self.base_sampler,
            &self.sampler,
            &self.cache_buffer,
            &self.fog_grid,
            self.width,
            self.height,
        );
    }
}

/// Les PIPELINES du raytracer : compilés une fois à la création, tous
/// issus des deux modules WGSL (calcul + blit).
pub(crate) struct Pipelines {
    pub(crate) compute_layout: wgpu::BindGroupLayout,
    pub(crate) blit_layout: wgpu::BindGroupLayout,
    pub(crate) compute_pipeline: wgpu::ComputePipeline,
    pub(crate) dedup_pipeline: wgpu::ComputePipeline,
    pub(crate) spatial_pipeline: wgpu::ComputePipeline,
    pub(crate) spatial_copy_pipeline: wgpu::ComputePipeline,
    pub(crate) cache_resolve_pipeline: wgpu::ComputePipeline,
    pub(crate) blit_pipeline: wgpu::RenderPipeline,
    pub(crate) tonemap_blit_pipeline: wgpu::RenderPipeline,
    pub(crate) sampler: wgpu::Sampler,
}

/// Compile les deux shaders et monte layouts et pipelines.
pub(crate) fn build(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Pipelines {
    // Les VÉRIFICATIONS que wgpu injecte dans le shader compilé. Elles
    // protègent d'un shader hostile ; le nôtre ne l'est pas, et dans un
    // megakernel chacune se paie à chaque rayon. Mesuré au banc sur Gap
    // (2560×1417, DLSS Performance), noyau :
    //  - tout (le défaut de wgpu 30)                    : 10,2 ms ;
    //  - sans le suivi des ray queries (= wgpu 26)      :  5,5 ms ;
    //  - sans le compteur glissé dans chaque boucle     :  4,6 ms ;
    //  - sans les bornes des accès aux tableaux non plus :  4,5 ms.
    // On garde les BORNES (un accès hors tableau reste inoffensif, pour
    // 0,1 ms) et les divisions entières vérifiées ; on retire le suivi des
    // ray queries et le compteur de boucles.
    // `RAYON_SHADER_CHECKS` : `all` (tout), `loops` (comme wgpu 26),
    // `none` (rien) — pour mesurer ; le banc a `--shader-checks`.
    let checks = match std::env::var("RAYON_SHADER_CHECKS").as_deref() {
        Ok("all") => wgpu::ShaderRuntimeChecks::checked(),
        Ok("none") => wgpu::ShaderRuntimeChecks::unchecked(),
        Ok("loops") => wgpu::ShaderRuntimeChecks {
            ray_query_initialization_tracking: false,
            ..wgpu::ShaderRuntimeChecks::checked()
        },
        _ => wgpu::ShaderRuntimeChecks {
            force_loop_bounding: false,
            ray_query_initialization_tracking: false,
            ..wgpu::ShaderRuntimeChecks::checked()
        },
    };
    // SÛRETÉ : sans le suivi des ray queries, c'est à notre shader de
    // respecter leur protocole — rayQueryInitialize avant rayQueryProceed,
    // lecture de l'impact retenu seulement une fois la traversée finie.
    // raytrace.wgsl le fait partout (un seul rayQueryProceed sur des
    // rayons FORCE_OPAQUE, qui termine la traversée).
    // Sans le compteur de boucles, aucune boucle ne doit pouvoir tourner
    // sans fin : celles du shader sont des `for` bornés, les deux
    // parcours de BVH logiciel (ils s'arrêtent quand leur pile est vide)
    // et la boucle des segments de chemin (deux tours au plus).
    let compute_shader = unsafe {
        device.create_shader_module_trusted(
            wgpu::ShaderModuleDescriptor {
                label: Some("raytrace.wgsl"),
                source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/raytrace.wgsl").into()),
            },
            checks,
        )
    };
    let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("blit.wgsl"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/blit.wgsl").into()),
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
            // L'accumulateur Monte-Carlo (lecture-écriture).
            wgpu::BindGroupLayoutEntry {
                binding: 5,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // Les sorties pour DLSS : couleur HDR, profondeur, motion vectors.
            wgpu::BindGroupLayoutEntry {
                binding: 6,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 7,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::R32Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 8,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    // rg16float n'est pas un format de storage WebGPU.
                    format: wgpu::TextureFormat::Rg32Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            // 9 : l'ordre de parcours du BVH ; 10 : triangles précédents.
            wgpu::BindGroupLayoutEntry {
                binding: 9,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 10,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 11-13 : le G-buffer pour Ray Reconstruction.
            wgpu::BindGroupLayoutEntry {
                binding: 11,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 12,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 13,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba8Unorm,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            // 20 : les motion vectors des reflets (guide spéculaire).
            wgpu::BindGroupLayoutEntry {
                binding: 20,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rg32Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            // 28 : le cumul de la grille de brume volumétrique, et 29 son
            // échantillonneur (linéaire, bords serrés).
            wgpu::BindGroupLayoutEntry {
                binding: 28,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D3,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 29,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // 27 : la brume du rayon caméra (entrée transparence DLSS-RR).
            wgpu::BindGroupLayoutEntry {
                binding: 27,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::StorageTexture {
                    access: wgpu::StorageTextureAccess::WriteOnly,
                    format: wgpu::TextureFormat::Rgba16Float,
                    view_dimension: wgpu::TextureViewDimension::D2,
                },
                count: None,
            },
            // 14 : les lampes (échantillonnage direct des sources).
            wgpu::BindGroupLayoutEntry {
                binding: 14,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 15 : les positions seules (traversée).
            wgpu::BindGroupLayoutEntry {
                binding: 15,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 18 : la structure d'accélération matérielle (TLAS).
            wgpu::BindGroupLayoutEntry {
                binding: 18,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::AccelerationStructure {
                    vertex_return: false,
                },
                count: None,
            },
            // 16-17 : le tableau de textures et son échantillonneur.
            wgpu::BindGroupLayoutEntry {
                binding: 16,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 17,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                count: None,
            },
            // 19 : les MÊMES octets, lus en linéaire (relief, rugosité).
            wgpu::BindGroupLayoutEntry {
                binding: 19,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
                count: None,
            },
            // 21 : l'albédo directionnel GGX (R32Float : non filtrable,
            // le shader interpole lui-même).
            wgpu::BindGroupLayoutEntry {
                binding: 21,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: false },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 22 : le ciel équirectangulaire.
            wgpu::BindGroupLayoutEntry {
                binding: 22,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Float { filterable: true },
                    view_dimension: wgpu::TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            // 23 : les réservoirs ReSTIR (deux pages ping-pong).
            wgpu::BindGroupLayoutEntry {
                binding: 23,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 24 : la carte de duplication (un score par pixel de la
            // page d'hier — écrite par la passe dedup, lue par la
            // fusion pour son plafond de confiance adaptatif).
            wgpu::BindGroupLayoutEntry {
                binding: 24,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 25 : le cache de radiance (table de hachage monde,
            // persistante à travers les redimensionnements).
            wgpu::BindGroupLayoutEntry {
                binding: 25,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            // 26 : la GRILLE de lampes (en-tête + cellules + index) —
            // la boucle « toutes les lampes » devient locale.
            wgpu::BindGroupLayoutEntry {
                binding: 26,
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
            bind_group_layouts: &[Some(&compute_layout)],
            immediate_size: 0,
        });
    let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipeline raytracer"),
        layout: Some(&compute_pipeline_layout),
        module: &compute_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // La passe de duplication ReSTIR : même module, même layout —
    // elle lit la page d'hier des réservoirs et écrit la carte que
    // la fusion du jour consulte pour son plafond adaptatif.
    let dedup_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipeline duplication ReSTIR"),
        layout: Some(&compute_pipeline_layout),
        module: &compute_shader,
        entry_point: Some("dedup_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // L'étage spatial : les paires réciproques sur la page du jour,
    // après le rendu.
    let spatial_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("pipeline spatial ReSTIR"),
        layout: Some(&compute_pipeline_layout),
        module: &compute_shader,
        entry_point: Some("spatial_main"),
        compilation_options: Default::default(),
        cache: None,
    });
    // La recopie scratch → page du jour, après le gather.
    let spatial_copy_pipeline =
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline recopie spatiale ReSTIR"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("spatial_copy_main"),
            compilation_options: Default::default(),
            cache: None,
        });
    // La résolution du cache de radiance (repli des accumulateurs,
    // vieillissement, éviction).
    let cache_resolve_pipeline =
        device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline résolution cache"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("cache_resolve_main"),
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
            bind_group_layouts: &[Some(&blit_layout)],
            immediate_size: 0,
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
        multiview_mask: None,
        cache: None,
    });
    // Le même triangle plein écran, mais avec tone mapping (pour la
    // sortie HDR de DLSS).
    let tonemap_blit_pipeline =
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline blit tonemap"),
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
                entry_point: Some("fs_tonemap"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

    Pipelines {
        compute_layout,
        blit_layout,
        compute_pipeline,
        dedup_pipeline,
        spatial_pipeline,
        spatial_copy_pipeline,
        cache_resolve_pipeline,
        blit_pipeline,
        tonemap_blit_pipeline,
        sampler,
    }
}
