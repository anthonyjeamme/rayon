//! DLSS : le mode demandé, l'état actif (Super Resolution ou Ray
//! Reconstruction), et la bascule de résolution de rendu.

use super::*;

/// Le mode DLSS demandé/actif.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DlssMode {
    Off,
    /// Upscaling seul (pour du rendu PROPRE — sur du bruit Monte-Carlo,
    /// il cristallise : c'est RayReconstruction qu'il faut).
    SuperResolution,
    /// Upscaling + DÉBRUITAGE par IA, conçu pour le path tracing.
    RayReconstruction,
}

pub(crate) enum DlssKind {
    SuperResolution(dlss_wgpu::super_resolution::DlssSuperResolution),
    RayReconstruction(dlss_wgpu::ray_reconstruction::DlssRayReconstruction),
}
/// DLSS actif : le path tracer rend en basse résolution, DLSS reconstruit
/// (et, en Ray Reconstruction, débruite) à la résolution d'affichage.
pub(crate) struct DlssState {
    pub(crate) kind: DlssKind,
    pub(crate) output_view: wgpu::TextureView,
    pub(crate) output_blit_bind_group: wgpu::BindGroup,
    /// Première image après (ré)activation : DLSS doit oublier son
    /// historique temporel.
    pub(crate) reset_history: bool,
}

impl RayTracer {
    /// Le mode DLSS actif.
    pub fn dlss_mode(&self) -> DlssMode {
        match &self.dlss {
            None => DlssMode::Off,
            Some(state) => match state.kind {
                DlssKind::SuperResolution(_) => DlssMode::SuperResolution,
                DlssKind::RayReconstruction(_) => DlssMode::RayReconstruction,
            },
        }
    }

    /// Change le mode DLSS. Retourne le mode effectif (repli sur Off si
    /// la feature n'est pas disponible).
    pub fn set_dlss_mode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        runtime: Option<&crate::gpu::DlssRuntime>,
        mode: DlssMode,
    ) -> DlssMode {
        if mode == self.dlss_mode() {
            return mode;
        }
        // Retour au rendu pleine résolution avant tout changement.
        if self.dlss.is_some() {
            self.dlss = None;
            self.width = self.display_width;
            self.height = self.display_height;
            self.rebuild_size_dependent(device);
        }
        if mode == DlssMode::Off {
            return DlssMode::Off;
        }
        let Some(runtime) = runtime else {
            log::warn!("DLSS indisponible sur ce device");
            return DlssMode::Off;
        };

        let display = glam::UVec2::new(self.display_width, self.display_height);
        // Couleur HDR linéaire, motion vectors à la résolution de rendu,
        // exposition gérée par DLSS.
        let flags = dlss_wgpu::DlssFeatureFlags::HighDynamicRange
            | dlss_wgpu::DlssFeatureFlags::LowResolutionMotionVectors
            | dlss_wgpu::DlssFeatureFlags::AutoExposure;

        let (kind, render_res) = match mode {
            DlssMode::SuperResolution if runtime.super_resolution_supported => {
                match dlss_wgpu::super_resolution::DlssSuperResolution::new(
                    display,
                    dlss_wgpu::DlssPerfQualityMode::Auto,
                    flags,
                    std::sync::Arc::clone(&runtime.sdk),
                    device,
                    queue,
                ) {
                    Ok(context) => {
                        let res = context.render_resolution();
                        (DlssKind::SuperResolution(context), res)
                    }
                    Err(err) => {
                        log::error!("création de la feature DLSS SR : {err}");
                        return DlssMode::Off;
                    }
                }
            }
            DlssMode::RayReconstruction if runtime.ray_reconstruction_supported => {
                match dlss_wgpu::ray_reconstruction::DlssRayReconstruction::new(
                    display,
                    // Performance (rendu à la moitié de la résolution dans
                    // chaque dimension = 4× moins de rayons). Choisi quand
                    // la traversée était encore logicielle ; les cœurs RT
                    // sont branchés depuis — le banc (`--bench`) dit ce
                    // que coûterait un mode plus fin.
                    dlss_wgpu::DlssPerfQualityMode::Performance,
                    flags,
                    // La rugosité voyage dans le canal alpha des normales.
                    dlss_wgpu::ray_reconstruction::DlssRayReconstructionRoughnessMode::Packed,
                    // Notre profondeur est la distance caméra, linéaire.
                    dlss_wgpu::ray_reconstruction::DlssRayReconstructionDepthMode::Linear,
                    std::sync::Arc::clone(&runtime.sdk),
                    device,
                    queue,
                ) {
                    Ok(context) => {
                        let res = context.render_resolution();
                        (DlssKind::RayReconstruction(context), res)
                    }
                    Err(err) => {
                        log::error!("création de la feature DLSS RR : {err}");
                        return DlssMode::Off;
                    }
                }
            }
            _ => {
                log::warn!("mode DLSS {mode:?} non supporté sur ce device");
                return DlssMode::Off;
            }
        };
        log::info!(
            "DLSS {mode:?} actif : rendu {}x{} → affichage {}x{}",
            render_res.x,
            render_res.y,
            display.x,
            display.y
        );

        // La sortie de DLSS : pleine résolution, écrite par DLSS
        // (storage) puis affichée par le blit avec tone mapping.
        let output_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("sortie DLSS"),
                size: wgpu::Extent3d {
                    width: display.x,
                    height: display.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                // COPY_DST : NGX efface cette image en interne (bug connu
                // du SDK) — sans ce flag, la validation Vulkan proteste.
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let output_blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group blit sortie DLSS"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        // Le path tracer passe en basse résolution.
        self.width = render_res.x;
        self.height = render_res.y;
        self.rebuild_size_dependent(device);
        self.dlss = Some(DlssState {
            kind,
            output_view,
            output_blit_bind_group,
            reset_history: true,
        });
        mode
    }
}
