//! La connexion à la carte graphique.
//!
//! Vocabulaire wgpu, du plus abstrait au plus concret :
//! - **Instance** : le point d'entrée de wgpu, qui sait énumérer les GPU.
//! - **Adapter** : *un* GPU physique (ta RTX 3060, ou le GPU intégré).
//! - **Device** : la connexion ouverte avec ce GPU, par laquelle on crée
//!   toutes les ressources (textures, buffers, pipelines).
//! - **Queue** : la file dans laquelle on pousse le travail à exécuter.
//!
//! Deux façons de construire tout ça :
//!
//! 1. **La voie DLSS** ([`GpuContext::new`] avec une [`DlssConfig`]) :
//!    c'est NOUS qui créons l'instance et le device Vulkan (via `ash`),
//!    avec les extensions qu'exige NGX, puis nous les prêtons à wgpu par
//!    sa porte d'interop (`wgpu::hal`). wgpu pilote tout comme d'habitude,
//!    mais DLSS partage le même device.
//! 2. **La voie simple** (fallback automatique) : wgpu crée tout lui-même.
//!    Pas de DLSS possible, mais le moteur fonctionne partout pareil.

use std::ffi::CStr;
use std::path::PathBuf;

use anyhow::{Context, Result};
use ash::vk;
use wgpu::hal::api::Vulkan as HalVulkan;

/// Où trouver les DLL DLSS et où écrire les logs NGX.
pub struct DlssConfig {
    pub dll_dir: PathBuf,
    pub log_dir: PathBuf,
}

/// Les poignées Vulkan brutes partagées avec NGX. Elles resteront
/// nécessaires pour créer puis évaluer la feature DLSS à chaque frame.
pub struct DlssRuntime {
    /// Doit être déclaré avant les handles : il éteint NGX à la
    /// destruction, tant que le device existe encore.
    pub ngx: ngx::NgxVulkan,
    pub capabilities: ngx::NgxCapabilities,
    pub raw_instance: vk::Instance,
    pub raw_physical_device: vk::PhysicalDevice,
    pub raw_device: vk::Device,
}

/// Tout ce qu'il faut pour parler au GPU. Une seule fois par application.
pub struct GpuContext {
    // Ordre des champs = ordre de destruction : DLSS (NGX) doit
    // s'éteindre avant que wgpu ne détruise le device en dessous.
    pub dlss: Option<DlssRuntime>,
    pub instance: wgpu::Instance,
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
}

impl GpuContext {
    /// Ouvre la connexion GPU. Avec une [`DlssConfig`], tente la voie
    /// DLSS et retombe sur la voie simple si elle échoue (en le disant).
    pub async fn new(dlss: Option<&DlssConfig>) -> Result<Self> {
        if let Some(config) = dlss {
            match Self::new_vulkan_dlss(config) {
                Ok(ctx) => return Ok(ctx),
                Err(err) => {
                    log::warn!("voie DLSS indisponible ({err:#}), repli sur la voie simple");
                }
            }
        }
        Self::new_plain().await
    }

    /// La voie simple : wgpu choisit et crée tout lui-même.
    async fn new_plain() -> Result<Self> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: None,
                force_fallback_adapter: false,
            })
            .await
            .context("aucun GPU compatible trouvé")?;
        log_adapter(&adapter);
        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device principal"),
                required_features: wgpu::Features::empty(),
                required_limits: wgpu::Limits::default(),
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

    /// La voie DLSS : device Vulkan créé main, avec les extensions NGX,
    /// puis confié à wgpu.
    fn new_vulkan_dlss(config: &DlssConfig) -> Result<Self> {
        let entry = unsafe { ash::Entry::load() }.context("vulkan-1.dll introuvable")?;
        let api_version = vk::API_VERSION_1_3;
        let flags = wgpu::InstanceFlags::from_build_config().with_env();

        // --- 1. L'instance : extensions de wgpu + extensions de NGX ------
        let mut instance_exts =
            wgpu::hal::vulkan::Instance::desired_extensions(&entry, api_version, flags)
                .context("extensions d'instance wgpu")?;
        let (ngx_inst_exts, ngx_dev_exts) = ngx::required_extensions()
            .map_err(|e| anyhow::anyhow!("NGX RequiredExtensions : {e:?}"))?;
        for &ext in &ngx_inst_exts {
            // Les chaînes viennent de la lib statique NGX : vivantes pour
            // toute la durée du programme, donc 'static de fait.
            let ext: &'static CStr = unsafe { CStr::from_ptr(ext) };
            if !instance_exts.contains(&ext) {
                instance_exts.push(ext);
            }
        }

        let app_name = c"rayon";
        let app_info = vk::ApplicationInfo::default()
            .application_name(app_name)
            .api_version(api_version);
        let ext_ptrs: Vec<_> = instance_exts.iter().map(|e| e.as_ptr()).collect();
        let raw_instance = unsafe {
            entry.create_instance(
                &vk::InstanceCreateInfo::default()
                    .application_info(&app_info)
                    .enabled_extension_names(&ext_ptrs),
                None,
            )
        }
        .context("création de l'instance Vulkan")?;

        // On confie notre instance à wgpu-hal : il la pilotera (et la
        // détruira) comme si c'était la sienne.
        let hal_instance = unsafe {
            wgpu::hal::vulkan::Instance::from_raw(
                entry.clone(),
                raw_instance.clone(),
                api_version,
                0,     // version SDK Android : sans objet
                None,  // pas de couche debug_utils
                instance_exts,
                flags,
                wgpu::MemoryBudgetThresholds::default(),
                false, // pas de bidouille NV Optimus
                None,  // pas de callback de destruction : wgpu possède l'instance
            )
        }
        .context("interop wgpu-hal : from_raw(instance)")?;

        // --- 2. Le GPU physique : la carte NVIDIA ------------------------
        let physical_devices = unsafe { raw_instance.enumerate_physical_devices() }?;
        let raw_physical_device = physical_devices
            .into_iter()
            .find(|&pd| {
                let props = unsafe { raw_instance.get_physical_device_properties(pd) };
                props.vendor_id == 0x10DE
            })
            .context("aucun GPU NVIDIA trouvé (requis pour DLSS)")?;

        let hal_adapter = hal_instance
            .expose_adapter(raw_physical_device)
            .context("wgpu ne sait pas exposer ce GPU")?;
        // Toutes les capacités que wgpu sait offrir sur ce GPU : on prend
        // tout, le raytracing matériel en fera partie.
        let features = hal_adapter.features;

        // --- 3. Le device : extensions de wgpu + extensions de NGX -------
        let mut device_exts = hal_adapter.adapter.required_device_extensions(features);
        for &ext in &ngx_dev_exts {
            let ext: &'static CStr = unsafe { CStr::from_ptr(ext) };
            if !device_exts.contains(&ext) {
                device_exts.push(ext);
            }
        }

        // Une famille de queues qui sait faire graphique + calcul.
        let queue_families = unsafe {
            raw_instance.get_physical_device_queue_family_properties(raw_physical_device)
        };
        let queue_family_index = queue_families
            .iter()
            .position(|f| {
                f.queue_flags
                    .contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
            })
            .context("pas de famille de queues graphique+calcul")? as u32;

        let mut enabled_features = hal_adapter
            .adapter
            .physical_device_features(&device_exts, features);
        let dev_ext_ptrs: Vec<_> = device_exts.iter().map(|e| e.as_ptr()).collect();
        let queue_info = [vk::DeviceQueueCreateInfo::default()
            .queue_family_index(queue_family_index)
            .queue_priorities(&[1.0])];
        let device_info = enabled_features.add_to_device_create(
            vk::DeviceCreateInfo::default()
                .queue_create_infos(&queue_info)
                .enabled_extension_names(&dev_ext_ptrs),
        );
        let raw_device = unsafe {
            raw_instance.create_device(raw_physical_device, &device_info, None)
        }
        .context("création du device Vulkan")?;

        // --- 4. NGX s'initialise sur NOTRE device, avant que wgpu ne
        //        commence à s'en servir. ---------------------------------
        let ngx = unsafe {
            ngx::NgxVulkan::init(
                raw_instance.handle(),
                raw_physical_device,
                raw_device.handle(),
                &config.dll_dir,
                &config.log_dir,
            )
        }
        .map_err(|e| anyhow::anyhow!("init NGX : {e}"))?;
        let capabilities = ngx.capabilities().map_err(|e| anyhow::anyhow!(e))?;
        log::info!(
            "DLSS actif sur le device partagé — SR: {}, RayReconstruction: {}, FrameGen: {}",
            capabilities.super_resolution,
            capabilities.ray_reconstruction,
            capabilities.frame_generation
        );

        // --- 5. On remet le tout à wgpu --------------------------------
        let hal_device = unsafe {
            hal_adapter.adapter.device_from_raw(
                raw_device.clone(),
                None, // wgpu devient propriétaire du device
                &device_exts,
                features,
                &wgpu::MemoryHints::Performance,
                queue_family_index,
                0,
            )
        }
        .context("interop wgpu-hal : device_from_raw")?;

        let raw_instance_handle = raw_instance.handle();
        let raw_device_handle = raw_device.handle();

        let instance = unsafe { wgpu::Instance::from_hal::<HalVulkan>(hal_instance) };
        let adapter = unsafe { instance.create_adapter_from_hal(hal_adapter) };
        log_adapter(&adapter);
        let (device, queue) = unsafe {
            adapter.create_device_from_hal(
                hal_device,
                &wgpu::DeviceDescriptor {
                    label: Some("device principal (Vulkan partagé DLSS)"),
                    required_features: features,
                    required_limits: wgpu::Limits::default(),
                    memory_hints: wgpu::MemoryHints::Performance,
                    trace: wgpu::Trace::Off,
                },
            )
        }
        .context("adoption du device par wgpu")?;

        Ok(Self {
            dlss: Some(DlssRuntime {
                ngx,
                capabilities,
                raw_instance: raw_instance_handle,
                raw_physical_device,
                raw_device: raw_device_handle,
            }),
            instance,
            adapter,
            device,
            queue,
        })
    }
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
