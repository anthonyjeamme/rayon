//! La connexion à la carte graphique.
//!
//! Vocabulaire wgpu, du plus abstrait au plus concret :
//! - **Instance** : le point d'entrée de wgpu, qui sait énumérer les GPU.
//! - **Adapter** : *un* GPU physique (ta RTX 3060, ou le GPU intégré).
//! - **Device** : la connexion ouverte avec ce GPU, par laquelle on crée
//!   toutes les ressources (textures, buffers, pipelines).
//! - **Queue** : la file dans laquelle on pousse le travail à exécuter.
//!
//! Pour DLSS, l'instance et le device Vulkan doivent être créés avec les
//! extensions qu'exige NGX. C'est `dlss_wgpu` (l'intégration de l'équipe
//! Bevy, vendorisée dans crates/dlss_wgpu) qui s'en charge — elle fait
//! proprement, contre les internes de wgpu, le pont qu'on avait d'abord
//! écrit à la main (l'historique est dans git ; notre crate `ngx` reste
//! pour le diagnostic `ngx-check`).

use std::sync::{Arc, Mutex};

use anyhow::{Context, Result};
use dlss_wgpu::{DlssSdk, FeatureSupport};

/// L'identifiant de projet exigé par NGX (format GUID).
const DLSS_PROJECT_ID: uuid::Uuid = uuid::uuid!("f4bbc39a-2f60-4b1a-9d5e-2c1a7d5e0b3c");

/// Le SDK DLSS, prêt à créer des features (Super Resolution, Ray
/// Reconstruction) sur le device partagé.
pub struct DlssRuntime {
    pub sdk: Arc<Mutex<DlssSdk>>,
    pub super_resolution_supported: bool,
    pub ray_reconstruction_supported: bool,
}

/// Tout ce qu'il faut pour parler au GPU. Une seule fois par application.
pub struct GpuContext {
    // Ordre des champs = ordre de destruction : le SDK DLSS s'éteint
    // avant que wgpu ne détruise le device en dessous.
    pub dlss: Option<DlssRuntime>,
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Ouvre la connexion GPU. Avec `enable_dlss`, tente la voie DLSS
    /// (Vulkan + extensions NGX) et retombe sur la voie simple en le
    /// disant si elle échoue.
    pub async fn new(enable_dlss: bool) -> Result<Self> {
        if enable_dlss {
            match Self::new_with_dlss().await {
                Ok(ctx) => return Ok(ctx),
                Err(err) => {
                    log::warn!("voie DLSS indisponible ({err:#}), repli sur la voie simple");
                }
            }
        }
        Self::new_plain().await
    }

    /// La voie DLSS : instance et device Vulkan créés avec les extensions
    /// NGX, puis le SDK DLSS initialisé dessus.
    async fn new_with_dlss() -> Result<Self> {
        let mut support = FeatureSupport::default();
        let instance = dlss_wgpu::create_instance(
            DLSS_PROJECT_ID,
            &wgpu::InstanceDescriptor {
                backends: wgpu::Backends::VULKAN,
                flags: instance_flags(),
                ..wgpu::InstanceDescriptor::new_without_display_handle()
            },
            &mut support,
        )
        .map_err(|e| anyhow::anyhow!("create_instance DLSS : {e}"))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .context("aucun GPU Vulkan trouvé")?;
        log_adapter(&adapter);

        let (device, queue) = dlss_wgpu::request_device(
            DLSS_PROJECT_ID,
            &adapter,
            &wgpu::DeviceDescriptor {
                label: Some("device principal (Vulkan + extensions DLSS)"),
                // Le raytracing MATÉRIEL (expérimental dans wgpu) : les
                // structures d'accélération du pilote + les ray queries
                // dans les shaders — les cœurs RT de la carte.
                // (Depuis wgpu 27 : une seule feature pour les structures
                // d'accélération et les ray queries, et un jeton explicite
                // pour accepter l'expérimental.)
                required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY
                    | timestamp_features(&adapter),
                // SÛRETÉ : on accepte que l'API de raytracing de wgpu, encore
                // expérimentale, puisse changer ou avoir des trous.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                required_limits: device_limits(&adapter),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            },
            &mut support,
            Some(device_limits(&adapter)),
        )
        .map_err(|e| anyhow::anyhow!("request_device DLSS : {e}"))?;

        let dlss = match DlssSdk::new(DLSS_PROJECT_ID, device.clone()) {
            Ok(sdk) => {
                log::info!(
                    "SDK DLSS initialisé — SR: {}, RayReconstruction: {}",
                    support.super_resolution_supported,
                    support.ray_reconstruction_supported
                );
                Some(DlssRuntime {
                    sdk,
                    super_resolution_supported: support.super_resolution_supported,
                    ray_reconstruction_supported: support.ray_reconstruction_supported,
                })
            }
            Err(err) => {
                log::warn!("SDK DLSS indisponible ({err}) — rendu sans DLSS");
                None
            }
        };

        Ok(Self {
            dlss,
            instance,
            adapter,
            device,
            queue,
        })
    }

    /// La voie simple : wgpu choisit et crée tout lui-même. Pas de DLSS.
    async fn new_plain() -> Result<Self> {
        let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
            flags: instance_flags(),
            ..wgpu::InstanceDescriptor::new_without_display_handle()
        });
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
                apply_limit_buckets: false,
            })
            .await
            .context("aucun GPU compatible trouvé")?;
        log_adapter(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device principal"),
                // Le raytracing MATÉRIEL (expérimental dans wgpu) : les
                // structures d'accélération du pilote + les ray queries
                // dans les shaders — les cœurs RT de la carte.
                // (Depuis wgpu 27 : une seule feature pour les structures
                // d'accélération et les ray queries, et un jeton explicite
                // pour accepter l'expérimental.)
                required_features: wgpu::Features::EXPERIMENTAL_RAY_QUERY
                    | timestamp_features(&adapter),
                // SÛRETÉ : on accepte que l'API de raytracing de wgpu, encore
                // expérimentale, puisse changer ou avoir des trous.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                required_limits: device_limits(&adapter),
                memory_hints: wgpu::MemoryHints::Performance,
                trace: wgpu::Trace::Off,
            })
            .await
            .context("ouverture du device GPU impossible")?;
        Ok(Self {
            dlss: None,
            instance,
            adapter,
            device,
            queue,
        })
    }
}

/// Les drapeaux de l'instance : ceux du build (validation Vulkan et
/// debug en dev), que l'environnement peut corriger — `WGPU_VALIDATION=0`
/// et `WGPU_DEBUG=0` les coupent (le banc le fait avec `--no-validation`).
fn instance_flags() -> wgpu::InstanceFlags {
    wgpu::InstanceFlags::from_build_config().with_env()
}

/// Les limites du device : la base WebGPU, plus ce que nos besoins réels
/// exigent — 7 textures de storage (limite par défaut : 4) et les limites
/// de raytracing matériel, qui valent ZÉRO tant qu'on ne les demande pas.
fn device_limits(adapter: &wgpu::Adapter) -> wgpu::Limits {
    let adapter_limits = adapter.limits();
    wgpu::Limits {
        // 9 textures de storage : la 9ᵉ, la brume du rayon caméra
        // (entrée transparence de DLSS-RR). La base WebGPU s'arrête à 4,
        // une RTX en offre bien plus — on prend ce qu'elle offre.
        max_storage_textures_per_shader_stage: adapter_limits
            .max_storage_textures_per_shader_stage
            .max(9),
        // 9 buffers de storage (le 9ᵉ : la carte de duplication ReSTIR) —
        // la base WebGPU s'arrête à 8.
        max_storage_buffers_per_shader_stage: adapter_limits.max_storage_buffers_per_shader_stage,
        // Les réservoirs ReSTIR (32 octets × 2 pages par pixel) crèvent
        // les 128 Mo par binding de WebGPU en natif 2560×1417 — on prend
        // ce que la carte offre vraiment.
        max_storage_buffer_binding_size: adapter_limits.max_storage_buffer_binding_size,
        max_buffer_size: adapter_limits.max_buffer_size,
        // Le tableau de textures : 256 couches par défaut — le Bistro
        // en demande ~170 à lui seul, on prend ce que la carte offre.
        max_texture_array_layers: adapter_limits.max_texture_array_layers,
        max_blas_geometry_count: adapter_limits.max_blas_geometry_count,
        max_blas_primitive_count: adapter_limits.max_blas_primitive_count,
        max_tlas_instance_count: adapter_limits.max_tlas_instance_count,
        max_acceleration_structures_per_shader_stage: adapter_limits
            .max_acceleration_structures_per_shader_stage,
        ..Default::default()
    }
}

/// Les CHRONOS GPU (timestamps par passe), si la carte les offre — le
/// profiler du moteur. INSIDE_ENCODERS en plus : les timestamps hors
/// passe, qui encadrent l'évaluation DLSS.
fn timestamp_features(adapter: &wgpu::Adapter) -> wgpu::Features {
    adapter.features()
        & (wgpu::Features::TIMESTAMP_QUERY | wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS)
}

fn log_adapter(adapter: &wgpu::Adapter) {
    let info = adapter.get_info();
    log::info!(
        "GPU choisi : {} — backend {:?}, type {:?}",
        info.name,
        info.backend,
        info.device_type
    );
}
