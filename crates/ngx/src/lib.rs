//! Binding Rust minimal vers NGX, le SDK NVIDIA qui porte DLSS.
//!
//! Écrit à la main (pas de bindgen) : seules les fonctions dont on a besoin
//! sont déclarées, en recopiant fidèlement les signatures des en-têtes C de
//! `third_party/dlss/include`. La lib statique `nvsdk_ngx_d.lib` est liée
//! par le build.rs ; à l'exécution, elle va chercher le « snippet » DLSS
//! (`nvngx_dlss.dll`) dans les chemins qu'on lui indique, et le cœur NGX
//! dans le pilote NVIDIA.
//!
//! Tout ici est `unsafe` par nature (FFI) ; le module [`check`] offre une
//! surcouche sûre pour le diagnostic.

use std::ffi::{c_char, c_void};

use ash::vk;

/// Version de l'API NGX recopiée de `nvsdk_ngx_defs.h`
/// (`NVSDK_NGX_VERSION_API_MACRO`).
pub const NGX_VERSION_API: u32 = 0x0000015;

pub const ENGINE_TYPE_CUSTOM: u32 = 0;

/// Code de retour NGX. 0x1 = succès, 0xBAD000xx = échec.
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct NgxResult(pub u32);

impl NgxResult {
    pub const SUCCESS: NgxResult = NgxResult(0x1);

    pub fn is_ok(self) -> bool {
        self == Self::SUCCESS
    }

    /// Nom lisible, recopié de l'enum `NVSDK_NGX_Result`.
    pub fn name(self) -> String {
        let fail = |n: &str| format!("FAIL_{n}");
        match self.0 {
            0x1 => "Success".to_string(),
            v if v & 0xBAD0_0000 == 0xBAD0_0000 => match v & 0xFF {
                1 => fail("FeatureNotSupported"),
                2 => fail("PlatformError"),
                3 => fail("FeatureAlreadyExists"),
                4 => fail("FeatureNotFound"),
                5 => fail("InvalidParameter"),
                6 => fail("ScratchBufferTooSmall"),
                7 => fail("NotInitialized"),
                8 => fail("UnsupportedInputFormat"),
                9 => fail("RWFlagMissing"),
                10 => fail("MissingInput"),
                11 => fail("UnableToInitializeFeature"),
                12 => fail("OutOfDate"),
                13 => fail("OutOfGPUMemory"),
                14 => fail("UnsupportedFormat"),
                15 => fail("UnableToWriteToAppDataPath"),
                16 => fail("UnsupportedParameter"),
                17 => fail("Denied"),
                18 => fail("NotImplemented"),
                _ => format!("Fail(0x{v:08X})"),
            },
            v => format!("Inconnu(0x{v:08X})"),
        }
    }
}

impl std::fmt::Debug for NgxResult {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "NgxResult::{}", self.name())
    }
}

/// Type opaque : la map de paramètres allouée et détruite par NGX.
#[repr(C)]
pub struct NgxParameter {
    _priv: [u8; 0],
}

/// `NVSDK_NGX_PathListInfo` — liste de dossiers où chercher les DLL DLSS.
#[repr(C)]
pub struct PathListInfo {
    pub path: *const *const u16,
    pub length: u32,
}

pub type AppLogCallback =
    Option<unsafe extern "C" fn(message: *const c_char, level: u32, source: u32)>;

/// `NVSDK_NGX_LoggingInfo`.
#[repr(C)]
pub struct LoggingInfo {
    pub logging_callback: AppLogCallback,
    pub minimum_logging_level: u32,
    pub disable_other_logging_sinks: bool,
}

/// `NVSDK_NGX_FeatureCommonInfo`.
#[repr(C)]
pub struct FeatureCommonInfo {
    pub path_list_info: PathListInfo,
    pub internal_data: *mut c_void,
    pub logging_info: LoggingInfo,
}

// Noms de paramètres (chaînes C) recopiés des en-têtes.
pub const PARAM_SUPERSAMPLING_AVAILABLE: &[u8] = b"SuperSampling.Available\0";
pub const PARAM_SUPERSAMPLING_NEEDS_DRIVER: &[u8] = b"SuperSampling.NeedsUpdatedDriver\0";
pub const PARAM_SUPERSAMPLING_MIN_DRIVER_MAJOR: &[u8] = b"SuperSampling.MinDriverVersionMajor\0";
pub const PARAM_SUPERSAMPLING_MIN_DRIVER_MINOR: &[u8] = b"SuperSampling.MinDriverVersionMinor\0";
/// Ray Reconstruction (« DLSS-D », débruitage raytracing).
pub const PARAM_RAY_RECONSTRUCTION_AVAILABLE: &[u8] = b"SuperSamplingDenoising.Available\0";
/// Frame Generation (« DLSS-G », série 40+ uniquement).
pub const PARAM_FRAME_GENERATION_AVAILABLE: &[u8] = b"FrameGeneration.Available\0";

extern "C" {
    pub fn NVSDK_NGX_VULKAN_RequiredExtensions(
        out_instance_ext_count: *mut u32,
        out_instance_exts: *mut *mut *const c_char,
        out_device_ext_count: *mut u32,
        out_device_exts: *mut *mut *const c_char,
    ) -> NgxResult;

    pub fn NVSDK_NGX_VULKAN_Init_with_ProjectID(
        project_id: *const c_char,
        engine_type: u32,
        engine_version: *const c_char,
        application_data_path: *const u16,
        instance: vk::Instance,
        physical_device: vk::PhysicalDevice,
        device: vk::Device,
        gipa: *const c_void,
        gdpa: *const c_void,
        feature_info: *const FeatureCommonInfo,
        sdk_version: u32,
    ) -> NgxResult;

    pub fn NVSDK_NGX_VULKAN_GetCapabilityParameters(
        out_parameters: *mut *mut NgxParameter,
    ) -> NgxResult;

    pub fn NVSDK_NGX_VULKAN_DestroyParameters(parameters: *mut NgxParameter) -> NgxResult;

    pub fn NVSDK_NGX_VULKAN_Shutdown1(device: vk::Device) -> NgxResult;

    pub fn NVSDK_NGX_Parameter_GetI(
        parameters: *mut NgxParameter,
        name: *const c_char,
        out_value: *mut i32,
    ) -> NgxResult;

    pub fn NVSDK_NGX_Parameter_GetUI(
        parameters: *mut NgxParameter,
        name: *const c_char,
        out_value: *mut u32,
    ) -> NgxResult;
}

/// Encode une chaîne Rust en « wide string » Windows (UTF-16 + nul final).
pub fn to_wide(s: &str) -> Vec<u16> {
    s.encode_utf16().chain(std::iter::once(0)).collect()
}

/// NGX initialisé sur un device Vulkan. Éteint proprement au `Drop`.
///
/// IMPORTANT : le device Vulkan doit survivre à cette valeur — il faut
/// la lâcher AVANT de détruire le device.
pub struct NgxVulkan {
    device: vk::Device,
}

/// Ce que le couple GPU + pilote sait faire, d'après NGX.
#[derive(Debug, Clone, Copy)]
pub struct NgxCapabilities {
    /// DLSS Super Resolution (l'upscaling).
    pub super_resolution: bool,
    /// DLSS Ray Reconstruction (débruitage raytracing par IA).
    pub ray_reconstruction: bool,
    /// DLSS Frame Generation (série 40+ uniquement).
    pub frame_generation: bool,
}

impl NgxVulkan {
    /// Initialise NGX sur un device Vulkan existant.
    ///
    /// `dll_dir` : dossier contenant les `nvngx_dlss*.dll` du SDK.
    /// `log_dir` : dossier (créé si besoin) où NGX écrit ses logs.
    ///
    /// # Safety
    /// Les trois handles Vulkan doivent être valides, et le device doit
    /// rester en vie tant que ce `NgxVulkan` existe.
    pub unsafe fn init(
        instance: vk::Instance,
        physical_device: vk::PhysicalDevice,
        device: vk::Device,
        dll_dir: &std::path::Path,
        log_dir: &std::path::Path,
    ) -> Result<Self, String> {
        // Jamais de chemin `canonicalize()` ici : son préfixe `\\?\` fait
        // échouer NGX en silence (capacités toutes à zéro).
        std::fs::create_dir_all(log_dir).map_err(|e| e.to_string())?;
        let dll_dir_w = to_wide(dll_dir.to_str().ok_or("chemin DLL non UTF-8")?);
        let dll_paths = [dll_dir_w.as_ptr()];
        let log_dir_w = to_wide(log_dir.to_str().ok_or("chemin logs non UTF-8")?);

        let feature_info = FeatureCommonInfo {
            path_list_info: PathListInfo {
                path: dll_paths.as_ptr(),
                length: dll_paths.len() as u32,
            },
            internal_data: std::ptr::null_mut(),
            logging_info: LoggingInfo {
                logging_callback: None,
                minimum_logging_level: 1, // ON (2 = VERBOSE pour déboguer)
                disable_other_logging_sinks: false,
            },
        };

        // Sans app ID fourni par NVIDIA, on s'identifie par un GUID projet.
        let project_id = c"f4bbc39a-2f60-4b1a-9d5e-2c1a7d5e0b3c";
        let engine_version = c"0.1.0";

        let res = NVSDK_NGX_VULKAN_Init_with_ProjectID(
            project_id.as_ptr(),
            ENGINE_TYPE_CUSTOM,
            engine_version.as_ptr(),
            log_dir_w.as_ptr(),
            instance,
            physical_device,
            device,
            std::ptr::null(),
            std::ptr::null(),
            &feature_info,
            NGX_VERSION_API,
        );
        if !res.is_ok() {
            return Err(format!("NVSDK_NGX_VULKAN_Init : {res:?}"));
        }
        Ok(Self { device })
    }

    /// Interroge le pilote sur les fonctions DLSS disponibles.
    pub fn capabilities(&self) -> Result<NgxCapabilities, String> {
        let mut params: *mut NgxParameter = std::ptr::null_mut();
        let res = unsafe { NVSDK_NGX_VULKAN_GetCapabilityParameters(&mut params) };
        if !res.is_ok() {
            return Err(format!("GetCapabilityParameters : {res:?}"));
        }
        let get = |name: &'static [u8]| -> bool {
            let mut value = 0i32;
            let res = unsafe {
                NVSDK_NGX_Parameter_GetI(params, name.as_ptr() as *const c_char, &mut value)
            };
            res.is_ok() && value == 1
        };
        let caps = NgxCapabilities {
            super_resolution: get(PARAM_SUPERSAMPLING_AVAILABLE),
            ray_reconstruction: get(PARAM_RAY_RECONSTRUCTION_AVAILABLE),
            frame_generation: get(PARAM_FRAME_GENERATION_AVAILABLE),
        };
        unsafe { NVSDK_NGX_VULKAN_DestroyParameters(params) };
        Ok(caps)
    }
}

impl Drop for NgxVulkan {
    fn drop(&mut self) {
        unsafe { NVSDK_NGX_VULKAN_Shutdown1(self.device) };
    }
}

/// Les extensions Vulkan (instance et device) que NGX exige.
/// Les pointeurs retournés vivent dans la lib statique : valides pour
/// toute la durée du programme.
pub fn required_extensions() -> Result<(Vec<*const c_char>, Vec<*const c_char>), NgxResult> {
    let mut inst_count = 0u32;
    let mut inst_ptr: *mut *const c_char = std::ptr::null_mut();
    let mut dev_count = 0u32;
    let mut dev_ptr: *mut *const c_char = std::ptr::null_mut();
    let res = unsafe {
        NVSDK_NGX_VULKAN_RequiredExtensions(
            &mut inst_count,
            &mut inst_ptr,
            &mut dev_count,
            &mut dev_ptr,
        )
    };
    if !res.is_ok() {
        return Err(res);
    }
    let inst = unsafe { std::slice::from_raw_parts(inst_ptr, inst_count as usize) }.to_vec();
    let dev = unsafe { std::slice::from_raw_parts(dev_ptr, dev_count as usize) }.to_vec();
    Ok((inst, dev))
}
