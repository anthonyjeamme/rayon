//! Tests de référence (« golden tests ») du rendu.
//!
//! Principe : le rendu hors écran est déterministe — même scène, même
//! caméra, même temps figé → même image. Chaque test rend une image et la
//! compare pixel par pixel à une référence versionnée dans `tests/refs/`.
//! Une petite tolérance absorbe les différences mineures entre pilotes.
//!
//! Quand un changement d'image est VOULU (nouvelle fonctionnalité) :
//!     cargo test -p engine --test golden -- --ignored bless_references
//! régénère les références — à relire et commiter avec le changement.
//! En cas d'échec, l'image obtenue est écrite dans target/golden-failures/
//! pour comparaison à l'œil.

use std::path::PathBuf;

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba, OffscreenMode};

// Petites images : suffisant pour détecter une régression, léger dans git.
const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const TIME: f32 = 0.8;
/// Écart par canal toléré avant de compter un pixel comme différent.
const CHANNEL_TOLERANCE: u8 = 3;
/// Part de pixels différents tolérée (0.2 %) — absorbe les arrondis de
/// pilotes, pas les vraies régressions.
const MAX_DIFFERING_RATIO: f64 = 0.002;

#[test]
fn raster_reference() {
    check_against_reference("raster", OffscreenMode::Raster);
}

#[test]
fn raytraced_reference() {
    check_against_reference("raytrace", OffscreenMode::RayTraced);
}

/// Le test de non-régression du BVH : l'accélération ne doit RIEN changer
/// au résultat. Même scène rendue avec et sans, comparaison stricte
/// (zéro tolérance : les maths d'intersection sont identiques, seul
/// l'ordre des tests diffère).
#[test]
fn bvh_matches_brute_force() {
    let with_bvh = render(OffscreenMode::RayTraced);
    let oracle = render(OffscreenMode::RayTracedBruteForce);
    let differing = with_bvh
        .pixels()
        .zip(oracle.pixels())
        .filter(|(a, b)| a != b)
        .count();
    assert_eq!(
        differing, 0,
        "le BVH change l'image : {differing} pixels diffèrent de l'oracle brute force"
    );
}

/// Régénère les images de référence. Ignoré par défaut : à lancer
/// explicitement quand un changement d'image est voulu.
#[test]
#[ignore]
fn bless_references() {
    for (name, mode) in [
        ("raster", OffscreenMode::Raster),
        ("raytrace", OffscreenMode::RayTraced),
    ] {
        let img = render(mode);
        let ref_path = reference_path(name);
        std::fs::create_dir_all(ref_path.parent().unwrap()).unwrap();
        img.save(&ref_path).expect("écriture de la référence");
        eprintln!("référence régénérée : {}", ref_path.display());
    }
}

fn reference_path(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(format!("tests/refs/{name}.png"))
}

fn render(mode: OffscreenMode) -> image::RgbaImage {
    let gpu = pollster::block_on(GpuContext::new(None)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let pixels =
        render_to_rgba(&gpu, mode, WIDTH, HEIGHT, &camera, TIME).expect("rendu hors écran");
    image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels).expect("dimensions incohérentes")
}

fn check_against_reference(name: &str, mode: OffscreenMode) {
    let actual = render(mode);
    let ref_path = reference_path(name);

    let reference = image::open(&ref_path)
        .unwrap_or_else(|_| {
            panic!(
                "référence absente : {} — lance `cargo test -p engine --test golden -- \
                 --ignored bless_references` pour la créer",
                ref_path.display()
            )
        })
        .to_rgba8();
    assert_eq!(
        reference.dimensions(),
        actual.dimensions(),
        "les dimensions ont changé"
    );

    let differing = reference
        .pixels()
        .zip(actual.pixels())
        .filter(|(a, b)| {
            a.0.iter()
                .zip(b.0.iter())
                .any(|(&x, &y)| x.abs_diff(y) > CHANNEL_TOLERANCE)
        })
        .count();
    let ratio = differing as f64 / (WIDTH * HEIGHT) as f64;

    if ratio > MAX_DIFFERING_RATIO {
        let failure_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../target/golden-failures");
        std::fs::create_dir_all(&failure_dir).unwrap();
        let failure_path = failure_dir.join(format!("{name}.png"));
        actual.save(&failure_path).unwrap();
        panic!(
            "l'image « {name} » a changé : {differing} pixels différents ({:.3} %). \
             Obtenue : {} — référence : {}. Si le changement est voulu, \
             régénère avec BLESS=1.",
            ratio * 100.0,
            failure_path.display(),
            ref_path.display()
        );
    }
}
