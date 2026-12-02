//! Rendu hors écran → pixels bruts (RGBA, 8 bits par canal).
//!
//! C'est la pièce maîtresse de la testabilité du moteur : même scène,
//! même caméra, même temps figé → même image, au pixel près. Les tests
//! de référence (`crates/engine/tests/golden.rs`) et les captures du
//! viewer passent tous les deux par ici.

use anyhow::{Context, Result};

use crate::camera::Camera;
use crate::gpu::GpuContext;
use crate::raytracer::{RayTracer, Traversal};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OffscreenMode {
    /// Le path tracer, voie par défaut (cœurs RT).
    RayTraced,
    /// Le path tracer sur notre BVH logiciel : l'oracle du matériel.
    RayTracedSoftware,
    /// Le path tracer en brute force : l'oracle absolu. Très lent —
    /// réservé aux tests, en petit.
    RayTracedBruteForce,
    /// Le test du four blanc : scène toute blanche sous un ciel blanc
    /// uniforme, sans soleil ni tone mapping. Résultat attendu : du blanc
    /// uniforme exact — l'assertion chiffrée de la conservation d'énergie.
    WhiteFurnace,
    /// Le même, mais pour la couche SPÉCULAIRE (GGX) — que le précédent
    /// ne regarde jamais, puisqu'il met le Fresnel à zéro.
    SpecularFurnace,
    /// Toutes les sources éteintes : l'image doit être un noir EXACT.
    Blackout,
}

/// Échantillons par pixel des rendus hors écran : assez pour une image
/// propre et stable, déterministe (graine fixe).
const OFFSCREEN_SPP: u32 = 16;

/// Configuration fine d'un rendu hors écran (surtout pour les tests).
#[derive(Clone, Copy, Default)]
pub struct OffscreenConfig {
    /// Voie de traversée forcée (None = celle par défaut, matérielle).
    pub traversal: Option<crate::raytracer::Traversal>,
    /// Mode four blanc (diffus ou spéculaire).
    pub furnace: crate::raytracer::Furnace,
    /// Horde réduite à n instances (l'oracle brute force ne peut pas
    /// avaler la horde entière dans le délai GPU de Windows).
    pub instance_limit: Option<usize>,
    /// Vue de diagnostic (maillage, densité…) au lieu du rendu. Ces vues
    /// sont déterministes : une capture en fait une référence utilisable
    /// dans un test.
    pub debug_view: Option<crate::raytracer::DebugView>,
    /// Forcer le SOLEIL allumé (il l'est déjà par défaut : la scène
    /// est en pleine journée — le flag survit pour la pièce noire, qui
    /// veut du plein jour dehors même en ambiance nuit).
    pub sun: bool,
    /// L'AMBIANCE NUIT d'origine : couchant équirectangulaire à 0,25,
    /// soleil éteint, les lampes reines — le décor des instruments
    /// ReSTIR et traînées, qui mesurent des signaux de lampes.
    pub night: bool,
    /// Intensité du ciel imposée (None = celle de la scène).
    pub sky_intensity: Option<f32>,
    /// ReSTIR temporel : rendre d'abord n − 1 frames de CHAUFFE (temps
    /// figé, graine qui avance) pour remplir les réservoirs, puis
    /// l'image mesurée. 0 = éteint (le défaut des tests dorés). Ne vaut
    /// qu'avec 1 échantillon par frame — comme le temps réel.
    pub restir_frames: u32,
    /// L'étage SPATIAL en plus du temporel (paires réciproques) —
    /// l'instrument d'A/B de l'étage, éteint par défaut comme au viewer.
    pub restir_spatial: bool,
    /// INSTRUMENT : jeter l'historique chaque frame (spatial seul,
    /// entrées réellement indépendantes — l'oracle de la fusion).
    pub restir_drop_history: bool,
    /// Le CACHE DE RADIANCE (terminaison des chemins au 2ᵉ rebond
    /// diffus). La chauffe (warmup/restir_frames) le remplit — la table
    /// démarre vide à chaque création de GpuContext.
    pub radiance_cache: bool,
    /// Rayon de résidence des chunks (None = celui du monde). Les tests
    /// d'ORACLE réduisent la scène : le brute force teste chaque
    /// triangle par rayon sous le TDR de Windows.
    pub resident_radius: Option<i32>,
    /// MOYENNER n frames dans l'accumulateur (linéaire, en float) avant
    /// la lecture : l'instrument à biais — une moyenne convergée ne
    /// souffre ni des étincelles écrêtées ni de la quantification 8
    /// bits qui faussent toute mesure à 1 spp. 0/1 = une seule frame.
    pub average_frames: u32,
    /// CHAUFFE simple : rendre n − 1 frames (graine qui avance) avant
    /// l'image mesurée, SANS toucher aux réservoirs. Deux appels avec
    /// n et n + 1 donnent deux frames CONSÉCUTIVES de la même séquence
    /// déterministe — la matière première de l'autocorrélation du bruit.
    pub warmup_frames: u32,
    /// Rendre À TRAVERS DLSS Ray Reconstruction : la sonde qui voit ce
    /// que l'œil voit. Tous les autres instruments mesurent le signal
    /// BRUT — sains, pendant que l'écran montrait du grain : le
    /// débruiteur est une boîte noire, on ne peut le juger qu'en
    /// mesurant sa sortie. Exige un GpuContext créé avec DLSS.
    pub dlss: bool,
    /// DÉRIVE de caméra par frame (translation œil + cible) : le régime
    /// EN MOUVEMENT — reprojection, rejets de similarité, historique
    /// DLSS — n'a rien à voir avec la caméra posée, et c'est en marchant
    /// que le grain se montre. [0,0,0] = statique.
    pub drift: [f32; 3],
    /// Les bits de SONDE du moteur (RayTracer::probe) : les A/B des
    /// instruments. 0 = le rendu normal.
    pub probe: u32,
    /// Imprimer les CHRONOS GPU par passe (dernière frame soumise) sur
    /// stderr — le profil du rendu. Exige TIMESTAMP_QUERY (silencieux
    /// sinon), et au moins une frame de chauffe ou de moyenne.
    pub print_pass_ms: bool,
}

/// Comme [`render_to_rgba`], avec le nombre d'échantillons par défaut
/// du mode choisi.
pub fn render_to_rgba(
    gpu: &GpuContext,
    mode: OffscreenMode,
    width: u32,
    height: u32,
    camera: &Camera,
    time_secs: f32,
) -> Result<Vec<u8>> {
    let spp = match mode {
        OffscreenMode::RayTraced
        | OffscreenMode::RayTracedSoftware
        | OffscreenMode::RayTracedBruteForce => OFFSCREEN_SPP,
        OffscreenMode::WhiteFurnace
        | OffscreenMode::SpecularFurnace
        | OffscreenMode::Blackout => 64,
    };
    render_to_rgba_with_spp(gpu, mode, width, height, camera, time_secs, spp)
}

/// Rend une image complète et rapatrie ses pixels vers le CPU.
/// Le trajet : rendre dans une texture → la copier dans un buffer →
/// attendre le GPU → lire les octets (en retirant le rembourrage de
/// fin de ligne que le GPU impose, aligné sur 256 octets).
pub fn render_to_rgba_with_spp(
    gpu: &GpuContext,
    mode: OffscreenMode,
    width: u32,
    height: u32,
    camera: &Camera,
    time_secs: f32,
    spp: u32,
) -> Result<Vec<u8>> {
    let config = match mode {
        OffscreenMode::RayTraced => OffscreenConfig::default(),
        OffscreenMode::RayTracedSoftware => OffscreenConfig {
            traversal: Some(Traversal::SoftwareBvh),
            ..Default::default()
        },
        OffscreenMode::RayTracedBruteForce => OffscreenConfig {
            traversal: Some(Traversal::BruteForce),
            ..Default::default()
        },
        OffscreenMode::WhiteFurnace => OffscreenConfig {
            furnace: crate::raytracer::Furnace::Diffuse,
            ..Default::default()
        },
        OffscreenMode::SpecularFurnace => OffscreenConfig {
            furnace: crate::raytracer::Furnace::Specular,
            ..Default::default()
        },
        OffscreenMode::Blackout => OffscreenConfig {
            furnace: crate::raytracer::Furnace::Black,
            ..Default::default()
        },
    };
    // Les rendus « par mode » sont ceux des TESTS — l'herbe dense a mis
    // la résidence pleine hors de portée du budget GPU d'une suite. La
    // scène RENDUE garde 3×3 chunks (l'identité visuelle proche) ; les
    // FOURS et le blackout jugent les MATÉRIAUX : un seul chunk suffit
    // (celui du spawn a de tout — herbe alpha, eau, métal, personnage),
    // et à 64 rebonds × 64 spp chaque chunk d'herbe se paie très cher.
    // Les sondes qui veulent le monde entier passent par
    // render_to_rgba_configured et choisissent.
    let radius = match mode {
        OffscreenMode::WhiteFurnace | OffscreenMode::SpecularFurnace | OffscreenMode::Blackout => 0,
        _ => 1,
    };
    let config = OffscreenConfig {
        resident_radius: Some(radius),
        ..config
    };
    render_to_rgba_configured(gpu, mode, width, height, camera, time_secs, spp, config)
}

/// La variante la plus explicite : tout se règle.
#[allow(clippy::too_many_arguments)]
pub fn render_to_rgba_configured(
    gpu: &GpuContext,
    mode: OffscreenMode,
    width: u32,
    height: u32,
    camera: &Camera,
    time_secs: f32,
    spp: u32,
    config: OffscreenConfig,
) -> Result<Vec<u8>> {
    // Rgba8UnormSrgb : exactement l'encodage qu'attend un PNG.
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cible hors écran"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("encodeur hors écran"),
        });
    match mode {
        OffscreenMode::RayTraced
        | OffscreenMode::RayTracedSoftware
        | OffscreenMode::RayTracedBruteForce
        | OffscreenMode::WhiteFurnace
        | OffscreenMode::SpecularFurnace
        | OffscreenMode::Blackout => {
            let mut raytracer = RayTracer::new(&gpu.device, &gpu.queue, format, width, height);
            raytracer.samples_per_frame = spp;
            raytracer.furnace = config.furnace;
            if let Some(traversal) = config.traversal {
                raytracer.traversal = traversal;
            }
            if let Some(n) = config.instance_limit {
                raytracer.limit_instances_for_tests(n);
            }
            if let Some(view) = config.debug_view {
                raytracer.debug_view = view;
            }
            // L'AMBIANCE : la scène naît en pleine journée ; `night`
            // restaure le crépuscule des instruments (lampes reines) ;
            // `sun` force le soleil par-dessus (la pièce noire éclaire
            // son dehors avec).
            if config.night {
                raytracer.sky_day = false;
                raytracer.sky_intensity = crate::raytracer::NIGHT_SKY_INTENSITY;
                raytracer.sun_enabled = false;
            }
            if config.sun {
                raytracer.sun_enabled = true;
            }
            if let Some(sky) = config.sky_intensity {
                raytracer.sky_intensity = sky;
            }
            if config.dlss {
                let mode = raytracer.set_dlss_mode(
                    &gpu.device,
                    &gpu.queue,
                    gpu.dlss.as_ref(),
                    crate::raytracer::DlssMode::RayReconstruction,
                );
                anyhow::ensure!(
                    mode == crate::raytracer::DlssMode::RayReconstruction,
                    "DLSS Ray Reconstruction indisponible pour la sonde"
                );
            }
            // La chauffe : même scène, seule la graine (frame_index)
            // avance — et la caméra DÉRIVE si la sonde le demande (le
            // régime en mouvement). Avec réservoirs (restir_frames) ou
            // sans (warmup_frames).
            raytracer.restir_temporal = config.restir_frames > 1;
            raytracer.restir_spatial = config.restir_spatial;
            raytracer.restir_drop_history = config.restir_drop_history;
            raytracer.radiance_cache = config.radiance_cache;
            raytracer.probe = config.probe;
            raytracer.resident_radius = config
                .resident_radius
                .unwrap_or(-1); // défaut : le monde de démo entier
            let drift = glam::Vec3::from(config.drift);
            let cam_at = |i: u32| -> Camera {
                let mut c = *camera;
                c.eye += drift * i as f32;
                c.target += drift * i as f32;
                c
            };
            let warmup = config.restir_frames.max(config.warmup_frames);
            let mut frame = 0u32;
            for _ in 1..warmup {
                let mut warm = gpu.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("chauffe"),
                    },
                );
                raytracer.render(gpu, &mut warm, &view, &cam_at(frame), time_secs, false);
                gpu.queue.submit([warm.finish()]);
                frame += 1;
            }
            // La moyenne : la première frame remet l'accumulateur à zéro,
            // les suivantes s'y additionnent ; la dernière part dans
            // l'encodeur de la relecture.
            let avg = config.average_frames.max(1);
            for i in 0..avg - 1 {
                let mut pass = gpu.device.create_command_encoder(
                    &wgpu::CommandEncoderDescriptor {
                        label: Some("frame moyennée"),
                    },
                );
                raytracer.render(gpu, &mut pass, &view, &cam_at(frame), time_secs, i > 0);
                gpu.queue.submit([pass.finish()]);
                frame += 1;
            }
            raytracer.render(gpu, &mut encoder, &view, &cam_at(frame), time_secs, avg > 1);
            // Les chronos lus ici viennent de la DERNIÈRE frame déjà
            // soumise (celle de la boucle) — la frame finale, encore
            // dans l'encodeur, est identique.
            if config.print_pass_ms {
                if let Some(ms) = raytracer.read_pass_timings(&gpu.device) {
                    let line: Vec<String> = crate::raytracer::PASS_NAMES
                        .iter()
                        .zip(ms.iter())
                        .map(|(n, m)| format!("{n} {m:.2}"))
                        .collect();
                    eprintln!("CHRONOS GPU (ms) : {}", line.join(" · "));
                }
            }
        }
    }

    let bytes_per_pixel = 4u32;
    let unpadded_bytes_per_row = width * bytes_per_pixel;
    let padded_bytes_per_row = unpadded_bytes_per_row.next_multiple_of(256);

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("buffer de relecture"),
        size: (padded_bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );
    gpu.queue.submit([encoder.finish()]);

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| {
        result.expect("mapping du buffer de relecture échoué");
    });
    gpu.device
        .poll(wgpu::PollType::Wait)
        .context("attente du GPU échouée")?;

    let data = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
    for row in data.chunks(padded_bytes_per_row as usize) {
        pixels.extend_from_slice(&row[..unpadded_bytes_per_row as usize]);
    }
    drop(data);
    readback.unmap();
    Ok(pixels)
}
