//! Le VERRE, jugé à travers DLSS : combien d'images lui faut-il pour se
//! stabiliser ?
//!
//! Un bloc de verre montre deux choses à la fois — un reflet et ce qu'il
//! y a derrière. Tant que le moteur n'en livre qu'une par pixel et par
//! image, ou qu'il décrit au débruiteur la vitre au lieu de ce qu'on voit
//! à travers, l'image met une seconde à se poser (la note d'Anthony : « la
//! transparence met du temps à se stabiliser »).
//!
//! Ce fichier est un binaire de test À PART parce qu'il pose RAYON_WORLD :
//! le pylône de verre de la vitrine vit dans le terrain nu.

mod common;

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba_configured, OffscreenConfig, OffscreenMode};
use engine::raytracer::DebugView;
use glam::Vec3;

/// La taille de sortie ; DLSS rend en interne à la moitié.
const W: u32 = 1280;
const H: u32 = 720;
const TIME: f32 = 0.8;

/// La caméra plantée devant le pylône de VERRE de la vitrine
/// (world::showcase : le 4ᵉ du cercle, à 157,5° et 8 m du point
/// d'apparition), à 2 m, qui regarde le monde à travers lui. Rend aussi
/// l'axe « de côté ».
fn devant_le_verre() -> (Camera, Vec3) {
    let spawn = engine::raytracer::CHARACTER_SPAWN;
    let center = Vec3::new(spawn[0], 0.0, spawn[2]);
    let a = 157.5f32.to_radians();
    let radial = Vec3::new(a.cos(), 0.0, a.sin());
    let side = Vec3::new(-a.sin(), 0.0, a.cos());
    let foot = center + radial * 8.0;
    let ground = -1.0 + engine::world::terrain_height(foot.x, foot.z) - 0.3;
    let glass = Vec3::new(foot.x, ground + 1.9, foot.z);
    // Légèrement de biais : on voit deux faces du bloc, donc deux
    // épaisseurs de verre différentes.
    let camera = Camera {
        eye: glass - radial * 2.0 + side * 0.5,
        target: glass,
        ..Camera::default_orbit()
    };
    (camera, side)
}

/// Les pixels de VERRE vus de `cam` : la vue albédo y vaut la teinte du
/// bloc (0,92 ; 0,97 ; 1,00), que rien d'autre ne porte dans ce monde.
fn glass_mask(gpu: &GpuContext, cam: &Camera) -> Vec<bool> {
    let albedo = render_to_rgba_configured(
        gpu,
        OffscreenMode::RayTraced,
        W,
        H,
        cam,
        TIME,
        1,
        OffscreenConfig {
            debug_view: Some(DebugView::Albedo),
            ..Default::default()
        },
    )
    .expect("vue albédo");
    albedo
        .chunks_exact(4)
        .map(|p| p[0].abs_diff(246) < 5 && p[1].abs_diff(252) < 5 && p[2] > 250)
        .collect()
}

/// `frames` images à travers DLSS Ray Reconstruction depuis un historique
/// vide, réglages du viewer ; rend la dernière. La caméra part de `start`
/// et dérive de `drift` par image.
fn through_dlss(gpu: &GpuContext, start: &Camera, drift: Vec3, frames: u32, probe: u32) -> Vec<u8> {
    render_to_rgba_configured(
        gpu,
        OffscreenMode::RayTraced,
        W,
        H,
        start,
        TIME,
        1,
        OffscreenConfig {
            restir_frames: frames,
            restir_spatial: true,
            radiance_cache: true,
            dlss: true,
            drift: drift.to_array(),
            probe,
            ..Default::default()
        },
    )
    .expect("rendu à travers DLSS")
}

/// L'écart moyen (niveaux sur 255) entre deux images sur le masque.
fn gap(a: &[u8], b: &[u8], mask: &[bool]) -> f64 {
    let (mut sum, mut n) = (0.0f64, 0usize);
    for (i, &m) in mask.iter().enumerate() {
        if !m {
            continue;
        }
        for c in 0..3 {
            sum += (a[i * 4 + c] as f64 - b[i * 4 + c] as f64).abs();
        }
        n += 3;
    }
    sum / n.max(1) as f64
}

/// L'INSTRUMENT : le pylône de verre à travers DLSS après 5, 15, 30, 60 et
/// 120 images, caméra posée, puis après 60 images de marche de côté.
/// Chaque image est comparée à la vérité (la même vue sans DLSS, 256
/// échantillons par pixel). `RAYON_PROBE` (bits de RayTracer::probe)
/// rejoue la mesure avec un ancien comportement, pour l'A/B.
/// `cargo test -p engine --test glass -- --ignored dump_verre_dlss --nocapture`
#[test]
#[ignore]
fn dump_verre_dlss() {
    std::env::set_var("RAYON_WORLD", "terrain");
    let probe: u32 = std::env::var("RAYON_PROBE")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let (camera, side) = devant_le_verre();
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let save = |img: &[u8], tag: &str| {
        image::RgbaImage::from_raw(W, H, img.to_vec())
            .unwrap()
            .save(dir.join(format!("verre-{probe}-{tag}.png")))
            .unwrap();
    };

    let mask = glass_mask(&gpu, &camera);
    let pixels = mask.iter().filter(|&&m| m).count();
    assert!(
        pixels > (W * H / 50) as usize,
        "le pylône de verre n'est pas dans le cadre ({pixels} pixels)"
    );
    let truth = render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        W,
        H,
        &camera,
        TIME,
        256,
        OffscreenConfig::default(),
    )
    .expect("rendu de référence");
    save(&truth, "verite");

    eprintln!("VERRE À TRAVERS DLSS (sonde {probe}) — {pixels} pixels de verre, écart à la vérité /255 :");
    for frames in [5u32, 15, 30, 60, 120] {
        let img = through_dlss(&gpu, &camera, Vec3::ZERO, frames, probe);
        save(&img, &format!("pose-{frames:03}"));
        eprintln!("  posée, {frames:3} images : {:5.2}", gap(&img, &truth, &mask));
    }
    // En marche (2 cm par image), la caméra ARRIVE sur la vue mesurée.
    const WALK: u32 = 60;
    let drift = side * 0.02;
    let back = drift * (WALK - 1) as f32;
    let start = Camera {
        eye: camera.eye - back,
        target: camera.target - back,
        ..camera
    };
    let img = through_dlss(&gpu, &start, drift, WALK, probe);
    save(&img, "marche");
    eprintln!("  en marche, {WALK} images : {:5.2}", gap(&img, &truth, &mask));
}

/// L'A/B rapide : la même mesure (15 et 60 images posées, 60 en marche)
/// pour le rendu actuel puis pour chaque ancien comportement du verre,
/// un bit de sonde à la fois.
/// `cargo test -p engine --test glass -- --ignored dump_verre_ab --nocapture`
#[test]
#[ignore]
fn dump_verre_ab() {
    std::env::set_var("RAYON_WORLD", "terrain");
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let (camera, side) = devant_le_verre();
    let mask = glass_mask(&gpu, &camera);
    let truth = render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        W,
        H,
        &camera,
        TIME,
        256,
        OffscreenConfig::default(),
    )
    .expect("rendu de référence");
    const WALK: u32 = 60;
    let drift = side * 0.02;
    let back = drift * (WALK - 1) as f32;
    let start = Camera {
        eye: camera.eye - back,
        target: camera.target - back,
        ..camera
    };
    let variants: [(&str, u32); 4] = [
        ("rendu actuel", 0),
        ("pile ou face au rayon primaire", 2048),
        ("tirage équilibré dans l'épaisseur", 4096),
        ("vitre décrite au débruiteur", 8192),
    ];
    eprintln!("VERRE, A/B (écart à la vérité /255 : 15 images, 60 images, 60 en marche) :");
    for (name, probe) in variants {
        let a = through_dlss(&gpu, &camera, Vec3::ZERO, 15, probe);
        let b = through_dlss(&gpu, &camera, Vec3::ZERO, 60, probe);
        let c = through_dlss(&gpu, &start, drift, WALK, probe);
        eprintln!(
            "  {name:<36} {:5.2}  {:5.2}  {:5.2}",
            gap(&a, &truth, &mask),
            gap(&b, &truth, &mask),
            gap(&c, &truth, &mask)
        );
    }
}

/// Ce qu'on voit À TRAVERS le verre se retrouve-t-il là où le moteur
/// l'annonce au débruiteur quand la caméra bouge ? Même épreuve que pour
/// le miroir (voir `common/mod.rs`), devant le pylône de verre, de plus
/// près pour qu'il couvre assez d'image. Jugé là où le regard traverse
/// deux faces opposées du bloc ; près des arêtes le bloc fait prisme,
/// l'image y est tordue et le guide n'y est qu'une approximation.
#[test]
fn le_decor_derriere_le_verre_se_reprojette() {
    std::env::set_var("RAYON_WORLD", "terrain");
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let (far, side) = devant_le_verre();
    let toward = (far.target - far.eye).normalize();
    let camera = Camera {
        eye: far.target - toward * 1.2,
        ..far
    };
    let moves = [
        ("lateral", side * 0.10),
        ("avance", toward * 0.10),
        ("monte", Vec3::Y * 0.10),
    ];
    let image_a = common::view(&gpu, &camera, DebugView::SpecularContent, None);
    let mut failures = Vec::new();
    for (name, drift) in moves {
        let m = common::reprojection(&gpu, &camera, &image_a, drift, &format!("verre-{name}"));
        if let Some(msg) = common::verdict("VERRE", name, &m, 500) {
            failures.push(msg);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join(" ; "));
}

/// Le COÛT : les chronos GPU par passe (la ligne « CHRONOS GPU ») devant
/// le verre, rendu actuel puis ancien rendu du verre (sondes 2048 + 4096
/// + 8192), deux fois chacun en alternance. Le verre couvre ici environ
/// un cinquième de l'image.
/// `cargo test -p engine --test glass -- --ignored dump_verre_cout --nocapture`
#[test]
#[ignore]
fn dump_verre_cout() {
    std::env::set_var("RAYON_WORLD", "terrain");
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let (camera, _side) = devant_le_verre();
    for round in 0..2 {
        for (name, probe) in [("rendu actuel", 0u32), ("ancien verre", 2048 | 4096 | 8192)] {
            eprintln!("COÛT tour {round}, {name} :");
            render_to_rgba_configured(
                &gpu,
                OffscreenMode::RayTraced,
                W,
                H,
                &camera,
                TIME,
                1,
                OffscreenConfig {
                    restir_frames: 30,
                    restir_spatial: true,
                    radiance_cache: true,
                    dlss: true,
                    probe,
                    print_pass_ms: true,
                    ..Default::default()
                },
            )
            .expect("rendu chronométré");
        }
    }
}
