//! Les LAMPES NOMBREUSES : la place de fête de Gap met ~270 ampoules dans
//! les mêmes cases de la grille. Le moteur n'y parcourt plus la liste à
//! chaque impact, il en tire quelques-unes (voir LIGHT_EXACT_MAX dans le
//! shader). Cet instrument dit ce que ce tirage change à l'IMAGE, contre
//! l'ancienne sélection exacte (bit 14 de `RayTracer::probe`) :
//!
//!  - la LUMINANCE moyenne d'une image convergée (un tirage sans biais ne
//!    la déplace pas) ;
//!  - le BRUIT d'une image temps réel brute, en écart à l'image convergée ;
//!  - le même écart À TRAVERS DLSS, après 15 et 60 images.
//!
//! Les images sont écrites dans target/golden-failures/lampes-*.png.
//! `cargo test --release -p engine --test lights -- --ignored dump_lampes --nocapture`
//!
//! Un binaire de test à part : il pose RAYON_WORLD.

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba_configured, OffscreenConfig, OffscreenMode};
use glam::Vec3;

const W: u32 = 1280;
const H: u32 = 720;
const TIME: f32 = 0.8;
/// La sélection exacte d'avant, partout.
const EXACT: u32 = 16384;

/// La caméra du viewer à l'apparition (comme le banc, tests/perf.rs).
fn spawn_camera() -> Camera {
    let spawn = Vec3::from(engine::raytracer::character_spawn());
    let ground = -1.0 + engine::world::terrain_height_render(spawn.x, spawn.z);
    let base = Vec3::new(spawn.x, ground + 1.0, spawn.z);
    let orbit = Camera::default_orbit();
    Camera {
        eye: base + orbit.eye,
        target: base + orbit.target,
        ..orbit
    }
}

fn render(gpu: &GpuContext, camera: &Camera, spp: u32, config: OffscreenConfig) -> Vec<u8> {
    render_to_rgba_configured(gpu, OffscreenMode::RayTraced, W, H, camera, TIME, spp, config)
        .expect("rendu")
}

/// La moyenne des trois canaux, sur 255.
fn mean(img: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    for px in img.chunks_exact(4) {
        sum += px[0] as f64 + px[1] as f64 + px[2] as f64;
    }
    sum / (img.len() / 4 * 3) as f64
}

/// L'écart moyen entre deux images, sur 255.
fn gap(a: &[u8], b: &[u8]) -> f64 {
    let mut sum = 0.0f64;
    for (pa, pb) in a.chunks_exact(4).zip(b.chunks_exact(4)) {
        for c in 0..3 {
            sum += (pa[c] as f64 - pb[c] as f64).abs();
        }
    }
    sum / (a.len() / 4 * 3) as f64
}

#[test]
#[ignore]
fn dump_lampes() {
    std::env::set_var("RAYON_WORLD", "gap");
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let camera = spawn_camera();
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let save = |img: &[u8], tag: &str| {
        image::RgbaImage::from_raw(W, H, img.to_vec())
            .unwrap()
            .save(dir.join(format!("lampes-{tag}.png")))
            .unwrap();
    };
    let variants = [("tirage", 0u32), ("exacte", EXACT)];

    // 1. Le biais : l'estimateur nu (ni réservoirs ni cache), convergé.
    let mut truths = Vec::new();
    for (name, probe) in variants {
        let img = render(
            &gpu,
            &camera,
            4,
            OffscreenConfig {
                average_frames: 256,
                probe,
                ..Default::default()
            },
        );
        save(&img, &format!("converge-{name}"));
        eprintln!("LAMPES convergé, sélection {name:<7} : moyenne {:.3} /255", mean(&img));
        truths.push(img);
    }
    eprintln!(
        "LAMPES écart entre les deux images convergées : {:.3} /255",
        gap(&truths[0], &truths[1])
    );
    let truth = &truths[1];

    // 2. Le pipeline temps réel complet, convergé lui aussi : les
    //    réservoirs et le cache ne doivent pas déplacer la moyenne.
    for (name, probe) in variants {
        let img = render(
            &gpu,
            &camera,
            1,
            OffscreenConfig {
                restir_frames: 30,
                restir_spatial: true,
                radiance_cache: true,
                average_frames: 256,
                probe,
                ..Default::default()
            },
        );
        eprintln!(
            "LAMPES temps réel moyenné, sélection {name:<7} : moyenne {:.3} /255, écart à la vérité {:.3}",
            mean(&img),
            gap(&img, truth)
        );
    }

    // 3. Le bruit d'UNE image temps réel brute, puis à travers DLSS.
    for (name, probe) in variants {
        let raw = render(
            &gpu,
            &camera,
            1,
            OffscreenConfig {
                restir_frames: 30,
                restir_spatial: true,
                radiance_cache: true,
                probe,
                ..Default::default()
            },
        );
        save(&raw, &format!("brut-{name}"));
        let mut line = format!(
            "LAMPES sélection {name:<7} : brut 1 image {:.2}",
            gap(&raw, truth)
        );
        for frames in [15u32, 60] {
            let img = render(
                &gpu,
                &camera,
                1,
                OffscreenConfig {
                    restir_frames: frames,
                    restir_spatial: true,
                    radiance_cache: true,
                    dlss: true,
                    probe,
                    ..Default::default()
                },
            );
            save(&img, &format!("dlss-{frames:03}-{name}"));
            line += &format!(" · DLSS {frames} images {:.2}", gap(&img, truth));
        }
        eprintln!("{line} (écart à la vérité /255)");
    }
}

/// Le BASSIN de la place de fête (world::fete), vu de près à travers DLSS
/// après 60 images : ce que la fenêtre montre de la réfraction.
/// Écrit target/golden-failures/bassin.png.
/// `cargo test --release -p engine --test lights -- --ignored dump_bassin --nocapture`
#[test]
#[ignore]
fn dump_bassin() {
    std::env::set_var("RAYON_WORLD", "gap");
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let (px, pz) = (2.8f32, -4.2f32);
    let g = -1.0 + engine::world::terrain_height_render(px, pz);
    let camera = Camera {
        eye: Vec3::new(px - 1.2, g + 2.1, pz + 4.6),
        target: Vec3::new(px, g + 0.5, pz),
        ..Camera::default_orbit()
    };
    let img = render(
        &gpu,
        &camera,
        1,
        OffscreenConfig {
            restir_frames: 60,
            restir_spatial: true,
            radiance_cache: true,
            dlss: true,
            ..Default::default()
        },
    );
    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    image::RgbaImage::from_raw(W, H, img)
        .unwrap()
        .save(dir.join("bassin.png"))
        .unwrap();
}
