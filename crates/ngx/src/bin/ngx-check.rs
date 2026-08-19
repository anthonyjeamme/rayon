//! Diagnostic DLSS : vérifie que toute la chaîne répond sur cette machine.
//!
//! Chaîne complète : créer un vrai device Vulkan avec les extensions
//! qu'exige NGX → initialiser NGX dessus → lui demander ce que le couple
//! GPU + pilote sait faire. C'est exactement ce que le moteur fera plus
//! tard ; ici on le fait à vide, sans rien afficher.
//!
//! Usage : `cargo run -p ngx --bin ngx-check`

use std::ffi::{c_char, CStr};
use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use ash::vk;

fn main() -> Result<()> {
    println!("=== Diagnostic DLSS / NGX ===\n");

    // --- 1. Vulkan : instance ---------------------------------------------
    let entry = unsafe { ash::Entry::load() }.context("vulkan-1.dll introuvable")?;

    let (ngx_instance_exts, ngx_device_exts) = ngx::required_extensions()
        .map_err(|e| anyhow::anyhow!("NVSDK_NGX_VULKAN_RequiredExtensions : {e:?}"))?;
    println!(
        "Extensions exigées par NGX : {} d'instance, {} de device",
        ngx_instance_exts.len(),
        ngx_device_exts.len()
    );
    for &ext in ngx_instance_exts.iter().chain(&ngx_device_exts) {
        println!("  - {}", unsafe { CStr::from_ptr(ext) }.to_string_lossy());
    }

    // On n'active que ce que le pilote connaît vraiment : une extension
    // inconnue ferait échouer toute la création.
    let supported_inst = unsafe { entry.enumerate_instance_extension_properties(None) }?;
    let instance_exts = filter_supported(&ngx_instance_exts, &supported_inst, "instance");

    let app_name = c"rayon-ngx-check";
    let app_info = vk::ApplicationInfo::default()
        .application_name(app_name)
        .api_version(vk::API_VERSION_1_3);
    let instance_info = vk::InstanceCreateInfo::default()
        .application_info(&app_info)
        .enabled_extension_names(&instance_exts);
    let instance = unsafe { entry.create_instance(&instance_info, None) }
        .context("création de l'instance Vulkan")?;

    // --- 2. Vulkan : choisir le GPU NVIDIA --------------------------------
    let physical_devices = unsafe { instance.enumerate_physical_devices() }?;
    let Some(physical_device) = physical_devices.iter().copied().find(|&pd| {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        props.vendor_id == 0x10DE // NVIDIA
    }) else {
        bail!("aucun GPU NVIDIA trouvé — DLSS est NVIDIA uniquement");
    };
    let props = unsafe { instance.get_physical_device_properties(physical_device) };
    let name = unsafe { CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    // Le numéro de version du pilote NVIDIA est encodé sur mesure :
    // 10 bits de majeur, 8 de mineur.
    let drv = props.driver_version;
    println!(
        "\nGPU : {name} — pilote NVIDIA {}.{}",
        drv >> 22,
        (drv >> 14) & 0xFF
    );

    // --- 3. Vulkan : le device --------------------------------------------
    let supported_dev =
        unsafe { instance.enumerate_device_extension_properties(physical_device) }?;
    let device_exts = filter_supported(&ngx_device_exts, &supported_dev, "device");

    let queue_family_index = 0u32; // la famille 0 fait toujours du graphique sur NVIDIA
    let queue_info = [vk::DeviceQueueCreateInfo::default()
        .queue_family_index(queue_family_index)
        .queue_priorities(&[1.0])];
    let device_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queue_info)
        .enabled_extension_names(&device_exts);
    let device = unsafe { instance.create_device(physical_device, &device_info, None) }
        .context("création du device Vulkan")?;

    // --- 4. NGX : init -----------------------------------------------------
    // Les DLL DLSS (« snippets ») vivent dans le SDK, pas près de l'exe :
    // on donne leur chemin à NGX.
    // Attention aux chemins donnés à NGX : `canonicalize()` produit un
    // préfixe Windows `\\?\` que les bibliothèques C digèrent mal, et les
    // `..` sont risqués aussi. On construit des chemins propres à la main.
    let workspace_root = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(|p| p.parent())
        .context("racine du workspace introuvable")?
        .to_path_buf();
    let sdk_dll_dir = workspace_root.join(r"third_party\dlss\lib\Windows_x86_64\rel");
    anyhow::ensure!(
        sdk_dll_dir.join("nvngx_dlss.dll").exists(),
        "nvngx_dlss.dll introuvable dans {}",
        sdk_dll_dir.display()
    );
    // Dossier où NGX écrit ses logs.
    let log_dir = workspace_root.join(r"target\ngx-logs");
    std::fs::create_dir_all(&log_dir)?;

    let dll_dir_w = ngx::to_wide(sdk_dll_dir.to_str().unwrap());
    let dll_paths = [dll_dir_w.as_ptr()];
    let log_dir_w = ngx::to_wide(log_dir.to_str().unwrap());

    let feature_info = ngx::FeatureCommonInfo {
        path_list_info: ngx::PathListInfo {
            path: dll_paths.as_ptr(),
            length: dll_paths.len() as u32,
        },
        internal_data: std::ptr::null_mut(),
        logging_info: ngx::LoggingInfo {
            logging_callback: None,
            // 2 = VERBOSE : on veut tout savoir pendant le diagnostic.
            minimum_logging_level: 2,
            disable_other_logging_sinks: false,
        },
    };

    // Sans app ID fourni par NVIDIA, on s'identifie par un GUID de projet.
    let project_id = c"f4bbc39a-2f60-4b1a-9d5e-2c1a7d5e0b3c";
    let engine_version = c"0.1.0";

    let res = unsafe {
        ngx::NVSDK_NGX_VULKAN_Init_with_ProjectID(
            project_id.as_ptr(),
            ngx::ENGINE_TYPE_CUSTOM,
            engine_version.as_ptr(),
            log_dir_w.as_ptr(),
            instance.handle(),
            physical_device,
            device.handle(),
            std::ptr::null(),
            std::ptr::null(),
            &feature_info,
            ngx::NGX_VERSION_API,
        )
    };
    println!("\nNVSDK_NGX_VULKAN_Init : {res:?}");
    if !res.is_ok() {
        bail!(
            "NGX refuse de s'initialiser ({res:?}). Voir les logs dans {}",
            log_dir.display()
        );
    }

    // --- 5. NGX : capacités ------------------------------------------------
    let mut params: *mut ngx::NgxParameter = std::ptr::null_mut();
    let res = unsafe { ngx::NVSDK_NGX_VULKAN_GetCapabilityParameters(&mut params) };
    if !res.is_ok() {
        bail!("GetCapabilityParameters : {res:?}");
    }

    let dlss = get_i(params, ngx::PARAM_SUPERSAMPLING_AVAILABLE);
    let ray_reconstruction = get_i(params, ngx::PARAM_RAY_RECONSTRUCTION_AVAILABLE);
    let frame_generation = get_i(params, ngx::PARAM_FRAME_GENERATION_AVAILABLE);
    let needs_driver = get_i(params, ngx::PARAM_SUPERSAMPLING_NEEDS_DRIVER);

    println!("\nCapacités rapportées par le pilote :");
    println!("  DLSS Super Resolution : {}", verdict(dlss));
    println!("  DLSS Ray Reconstruction : {}", verdict(ray_reconstruction));
    println!("  DLSS Frame Generation : {}", verdict(frame_generation));
    if needs_driver == Some(1) {
        let major = get_i(params, ngx::PARAM_SUPERSAMPLING_MIN_DRIVER_MAJOR).unwrap_or(0);
        let minor = get_i(params, ngx::PARAM_SUPERSAMPLING_MIN_DRIVER_MINOR).unwrap_or(0);
        println!("  ⚠ pilote trop ancien, minimum requis : {major}.{minor}");
    }

    // --- 6. Ménage ---------------------------------------------------------
    unsafe {
        ngx::NVSDK_NGX_VULKAN_DestroyParameters(params);
        ngx::NVSDK_NGX_VULKAN_Shutdown1(device.handle());
        device.destroy_device(None);
        instance.destroy_instance(None);
    }

    if dlss == Some(1) {
        println!("\n✅ DLSS est opérationnel sur cette machine.");
        Ok(())
    } else {
        bail!("DLSS indisponible — voir les logs NGX dans {}", log_dir.display());
    }
}

/// Lit un entier dans la map de paramètres NGX ; None si le paramètre
/// n'existe pas (pilote plus ancien, fonction inconnue…).
fn get_i(params: *mut ngx::NgxParameter, name: &'static [u8]) -> Option<i32> {
    let mut value = 0i32;
    let res = unsafe {
        ngx::NVSDK_NGX_Parameter_GetI(params, name.as_ptr() as *const c_char, &mut value)
    };
    res.is_ok().then_some(value)
}

fn verdict(v: Option<i32>) -> &'static str {
    match v {
        Some(1) => "✅ disponible",
        Some(_) => "❌ non disponible",
        None => "— non rapporté par le pilote",
    }
}

/// Garde uniquement les extensions demandées qui existent sur ce système,
/// en signalant celles qui manquent.
fn filter_supported(
    wanted: &[*const c_char],
    supported: &[vk::ExtensionProperties],
    kind: &str,
) -> Vec<*const c_char> {
    let supported_names: Vec<&CStr> = supported
        .iter()
        .map(|p| p.extension_name_as_c_str().unwrap_or(c""))
        .collect();
    wanted
        .iter()
        .copied()
        .filter(|&ext| {
            let name = unsafe { CStr::from_ptr(ext) };
            let ok = supported_names.contains(&name);
            if !ok {
                println!(
                    "  ⚠ extension {kind} absente, ignorée : {}",
                    name.to_string_lossy()
                );
            }
            ok
        })
        .collect()
}
