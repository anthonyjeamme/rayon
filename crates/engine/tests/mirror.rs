//! Le MIROIR, jugé comme DLSS le juge : par reprojection.
//!
//! Le débruiteur (DLSS Ray Reconstruction) recolle chaque pixel de reflet
//! sur son historique grâce au guide « mouvement du reflet ». Si ce guide
//! ment, il mélange le reflet avec un AUTRE endroit de l'image d'avant :
//! le reflet nage dès que la caméra bouge. Aucun test d'image fixe ne le
//! voit — il faut deux images et le guide entre les deux.
//!
//! La méthode (deux caméras voisines, le guide entre les deux, des images
//! sans bruit) est dans `common/mod.rs`.
//!
//! Ce fichier est un binaire de test À PART parce qu'il pose RAYON_WORLD :
//! le miroir vit dans le terrain nu, les autres tests dans la démo.

mod common;

use common::{reprojection, verdict, view, H, TIME, W};
use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba_configured, OffscreenConfig, OffscreenMode};
use engine::raytracer::DebugView;
use glam::Vec3;

/// La caméra plantée devant le grand miroir de la vitrine
/// (world::showcase : à 10 m du point d'apparition, à 225°, tourné vers
/// lui), et les deux axes utiles : vers le miroir, et de côté.
fn devant_le_miroir() -> (Camera, Vec3, Vec3) {
    let spawn = engine::raytracer::CHARACTER_SPAWN;
    let center = Vec3::new(spawn[0], 0.0, spawn[2]);
    let a = 225.0f32.to_radians();
    let radial = Vec3::new(a.cos(), 0.0, a.sin());
    let side = Vec3::new(-a.sin(), 0.0, a.cos());
    let foot = center + radial * 10.0;
    let ground = -1.0 + engine::world::terrain_height(foot.x, foot.z) - 0.3;
    let mirror = Vec3::new(foot.x, ground + 1.8, foot.z);
    // À 3 m devant, décalée d'un mètre : on voit le monde dans le miroir,
    // pas seulement la caméra dans son propre axe.
    let camera = Camera {
        eye: mirror - radial * 3.0 + side * 1.0,
        target: mirror,
        ..Camera::default_orbit()
    };
    (camera, radial, side)
}

#[test]
fn le_reflet_du_miroir_se_reprojette() {
    // Les deux tests de ce binaire veulent le même monde : poser la
    // variable ici est sans danger.
    std::env::set_var("RAYON_WORLD", "terrain");
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let (camera, radial, side) = devant_le_miroir();

    // Trois mouvements de caméra, par petits pas (10 cm : le pylône tout
    // proche du miroir y glisse déjà de plusieurs pixels) : de côté, vers
    // le miroir, vers le haut.
    let moves = [
        ("lateral", side * 0.10),
        ("avance", radial * 0.10),
        ("monte", Vec3::Y * 0.10),
    ];
    let image_a = view(&gpu, &camera, DebugView::SpecularContent, None);
    let mut failures = Vec::new();
    for (name, drift) in moves {
        let m = reprojection(&gpu, &camera, &image_a, drift, &format!("miroir-{name}"));
        if let Some(msg) = verdict("MIROIR", name, &m, 1000) {
            failures.push(msg);
        }
    }
    assert!(failures.is_empty(), "{}", failures.join(" ; "));
}

/// L'INSTRUMENT de bout en bout : le miroir vu À TRAVERS DLSS Ray
/// Reconstruction, caméra qui marche de côté (2 cm par frame, 60 frames),
/// et caméra posée, comparé à la vérité (la même vue sans DLSS, 64
/// échantillons). Mesuré avec le rendu actuel, puis sans le remplacement
/// de surface des miroirs (sonde 1024), puis avec l'ancien guide de
/// mouvement en plus (sonde 512).
/// `cargo test -p engine --test mirror -- --ignored dump_miroir_dlss --nocapture`
#[test]
#[ignore]
fn dump_miroir_dlss() {
    std::env::set_var("RAYON_WORLD", "terrain");
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let (camera, _radial, side) = devant_le_miroir();
    const FRAMES: u32 = 60;
    // L'image de sortie : le double du masque (DLSS rend en interne à la
    // taille du masque).
    let (ow, oh) = (W * 2, H * 2);
    let drift = side * 0.02;
    let through_dlss = |start: &Camera, drift: Vec3, probe: u32| -> Vec<u8> {
        render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            ow,
            oh,
            start,
            TIME,
            1,
            OffscreenConfig {
                restir_frames: FRAMES,
                restir_spatial: true,
                radiance_cache: true,
                dlss: true,
                drift: drift.to_array(),
                probe,
                ..Default::default()
            },
        )
        .expect("rendu à travers DLSS")
    };
    // La caméra en marche ARRIVE sur `camera` à la dernière frame.
    let back = drift * (FRAMES - 1) as f32;
    let start = Camera {
        eye: camera.eye - back,
        target: camera.target - back,
        ..camera
    };
    let still = through_dlss(&camera, Vec3::ZERO, 0);
    let moving = through_dlss(&start, drift, 0);
    let still_flat = through_dlss(&camera, Vec3::ZERO, 1024);
    let moving_flat = through_dlss(&start, drift, 1024);
    let moving_old = through_dlss(&start, drift, 1024 | 512);
    // La VÉRITÉ : la même vue sans DLSS, à la taille de sortie, 64
    // échantillons par pixel.
    let truth = render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        ow,
        oh,
        &camera,
        TIME,
        64,
        OffscreenConfig::default(),
    )
    .expect("rendu de référence");
    let mask = view(&gpu, &camera, DebugView::SpecularMotionRaw, None);

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let images = [
        (&truth, "verite"),
        (&still, "pose"),
        (&moving, "marche"),
        (&still_flat, "pose-sans-remplacement"),
        (&moving_flat, "marche-sans-remplacement"),
        (&moving_old, "marche-ancien-guide"),
    ];
    for (img, tag) in images {
        image::RgbaImage::from_raw(ow, oh, img.clone())
            .unwrap()
            .save(dir.join(format!("miroir-dlss-{tag}.png")))
            .unwrap();
    }
    // Les pixels du miroir à plus de 12 pixels (du masque) de son bord.
    let inside = |x: u32, y: u32| -> bool {
        let (mx, my) = ((x / 2) as i32, (y / 2) as i32);
        for (dx, dy) in [(0, 0), (-12, 0), (12, 0), (0, -12), (0, 12)] {
            let (px, py) = (mx + dx, my + dy);
            if px < 0 || py < 0 || px >= W as i32 || py >= H as i32 {
                return false;
            }
            if mask[((py as u32 * W + px as u32) * 4) as usize + 2] < 128 {
                return false;
            }
        }
        true
    };
    // L'écart moyen à la vérité, et la NETTETÉ : la moyenne des sauts de
    // luminance entre pixels voisins (une image floue en a moins).
    let luma = |img: &[u8], x: u32, y: u32| -> f64 {
        let i = ((y * ow + x) * 4) as usize;
        0.2126 * img[i] as f64 + 0.7152 * img[i + 1] as f64 + 0.0722 * img[i + 2] as f64
    };
    let judge = |img: &[u8]| -> (f64, f64) {
        let (mut gap, mut sharp, mut n) = (0.0f64, 0.0f64, 0usize);
        for y in 0..oh - 1 {
            for x in 0..ow - 1 {
                if !inside(x, y) {
                    continue;
                }
                let i = ((y * ow + x) * 4) as usize;
                for c in 0..3 {
                    gap += (img[i + c] as f64 - truth[i + c] as f64).abs() / 3.0;
                }
                sharp += (luma(img, x + 1, y) - luma(img, x, y)).abs()
                    + (luma(img, x, y + 1) - luma(img, x, y)).abs();
                n += 1;
            }
        }
        (gap / n.max(1) as f64, sharp / n.max(1) as f64)
    };
    eprintln!("MIROIR À TRAVERS DLSS, dans le miroir (écart à la vérité /255, netteté) :");
    for (img, tag) in images {
        let (gap, sharp) = judge(img);
        eprintln!("  {tag:<26} écart {gap:5.2}   netteté {sharp:5.2}");
    }
}
