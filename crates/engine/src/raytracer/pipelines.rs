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
        }
    }

    pub(crate) fn rebuild_size_dependent(&mut self, device: &wgpu::Device) {
        self.size_dep = Self::create_size_dependent(
            device,
            &self.compute_layout,
            &self.blit_layout,
            &self.uniform_buffer,
            &self.light_buffer,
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
            self.width,
            self.height,
        );
    }
}
