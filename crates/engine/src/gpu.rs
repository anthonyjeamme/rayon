//! La connexion à la carte graphique.
//!
//! Vocabulaire wgpu, du plus abstrait au plus concret :
//! - **Instance** : le point d'entrée de wgpu, qui sait énumérer les GPU.
//! - **Adapter** : *un* GPU physique (ta RTX 3060, ou le GPU intégré).
//! - **Device** : la connexion ouverte avec ce GPU, par laquelle on crée
//!   toutes les ressources (textures, buffers, pipelines).
//! - **Queue** : la file dans laquelle on pousse le travail à exécuter.

use anyhow::{Context, Result};

/// Tout ce qu'il faut pour parler au GPU. Une seule fois par application.
pub struct GpuContext {
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Choisit un GPU et ouvre la connexion.
    ///
    /// `compatible_surface` : si on veut afficher dans une fenêtre, il faut
    /// choisir un GPU capable de dessiner dedans. `None` pour du rendu
    /// hors écran (captures, tests).
    pub async fn new(
        instance: &wgpu::Instance,
        compatible_surface: Option<&wgpu::Surface<'_>>,
    ) -> Result<Self> {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                // « HighPerformance » : sur un portable à deux GPU,
                // préférer la carte dédiée au GPU intégré.
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface,
                force_fallback_adapter: false,
            })
            .await
            .context("aucun GPU compatible trouvé")?;

        let info = adapter.get_info();
        log::info!(
            "GPU choisi : {} — backend {:?}, type {:?}",
            info.name,
            info.backend,
            info.device_type
        );

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device principal"),
                // On ne demande encore aucune capacité optionnelle ;
                // le raytracing matériel viendra s'ajouter ici plus tard.
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("ouverture du device GPU impossible")?;

        Ok(Self {
            instance: instance.clone(),
            adapter,
            device,
            queue,
        })
    }
}
