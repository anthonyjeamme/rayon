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

/// Le test du four blanc : une scène toute blanche sous un ciel blanc
/// uniforme doit rendre un blanc uniforme EXACT. Plus sombre = le rendu
/// perd de l'énergie, plus clair = il en invente. C'est la seule
/// assertion chiffrée sur la justesse du transport de lumière — le bug
/// qu'elle attrape produit des images belles et fausses.
#[test]
fn white_furnace() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let pixels = render_to_rgba(&gpu, OffscreenMode::WhiteFurnace, WIDTH, HEIGHT, &camera, TIME)
        .expect("rendu four blanc");

    // Moyenne de la luminance, en LINÉAIRE (les octets sont encodés sRGB).
    let srgb_to_linear = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for px in pixels.chunks_exact(4) {
        sum += (srgb_to_linear(px[0]) + srgb_to_linear(px[1]) + srgb_to_linear(px[2])) / 3.0;
        count += 1;
    }
    // Le shader écrit la mesure à mi-échelle (×0.5) pour que le bruit de
    // la roulette russe ne soit pas écrêté à 1.0 — on re-multiplie ici.
    let mean = 2.0 * sum / count as f64;

    // 1.0 exact est impossible : roulette russe plafonnée à 64 rebonds
    // (résidu infime) et quantification 8 bits. Toute dérive au-delà de
    // ces miettes est un vrai bug d'énergie.
    assert!(
        (0.97..=1.03).contains(&mean),
        "four blanc : luminance moyenne {mean:.4} au lieu de ~1.0 — le transport \
         de lumière perd ou invente de l'énergie"
    );
}

// Très petite image, 1 échantillon : le brute force teste TOUS les
// triangles (~430k avec la horde cuite) pour CHAQUE rayon — au-delà,
// Windows tue le GPU (TDR, ~2 s par commande).
const SMALL_W: u32 = 48;
const SMALL_H: u32 = 27;

fn render_small(mode: OffscreenMode) -> image::RgbaImage {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let pixels =
        engine::offscreen::render_to_rgba_with_spp(&gpu, mode, SMALL_W, SMALL_H, &camera, TIME, 1)
            .expect("rendu hors écran");
    image::RgbaImage::from_raw(SMALL_W, SMALL_H, pixels).expect("dimensions incohérentes")
}

/// Le test de non-régression du BVH logiciel : l'accélération ne doit
/// RIEN changer au résultat. Comparaison stricte (zéro tolérance : les
/// maths d'intersection sont identiques, seul l'ordre des tests diffère).
#[test]
fn bvh_matches_brute_force() {
    // Horde réduite à UNE instance : l'oracle brute force ne peut pas
    // avaler 430k triangles dans le délai GPU de Windows (TDR ~2 s), et
    // l'égalité des traversées se vérifie aussi bien à cette échelle.
    let render_reduced = |traversal| -> image::RgbaImage {
        let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
        let camera = Camera::default_orbit();
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            SMALL_W,
            SMALL_H,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                traversal: Some(traversal),
                furnace: false,
                instance_limit: Some(1),
            },
        )
        .expect("rendu hors écran");
        image::RgbaImage::from_raw(SMALL_W, SMALL_H, pixels).expect("dimensions incohérentes")
    };
    let with_bvh = render_reduced(engine::raytracer::Traversal::SoftwareBvh);
    let oracle = render_reduced(engine::raytracer::Traversal::BruteForce);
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

/// Le test des cœurs RT : le matériel doit raconter la même scène que
/// notre BVH logiciel. Pas d'égalité stricte ici — l'arithmétique des
/// unités RT diffère légèrement de la nôtre (arrondis, ordre des tests),
/// quelques pixels de bordure peuvent basculer. Au-delà du seuil, c'est
/// un vrai bug (mauvais triangle, barycentriques inversées…).
#[test]
fn hardware_matches_software() {
    let hardware = render_small(OffscreenMode::RayTraced);
    let software = render_small(OffscreenMode::RayTracedSoftware);
    let differing = hardware
        .pixels()
        .zip(software.pixels())
        .filter(|(a, b)| {
            a.0.iter()
                .zip(b.0.iter())
                .any(|(&x, &y)| x.abs_diff(y) > CHANNEL_TOLERANCE)
        })
        .count();
    let ratio = differing as f64 / (SMALL_W as f64 * SMALL_H as f64);
    assert!(
        ratio <= 0.01,
        "matériel (scène instanciée) vs logiciel (scène cuite) : {differing} pixels \
         diffèrent ({:.2} %) — erreur de repère probable (le piège des deux étages)",
        ratio * 100.0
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
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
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
        let failure_dir =
            PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
        std::fs::create_dir_all(&failure_dir).unwrap();
        let failure_path = failure_dir.join(format!("{name}.png"));
        actual.save(&failure_path).unwrap();
        panic!(
            "l'image « {name} » a changé : {differing} pixels différents ({:.3} %). \
             Obtenue : {} — référence : {}. Si le changement est voulu, régénère \
             avec bless_references.",
            ratio * 100.0,
            failure_path.display(),
            ref_path.display()
        );
    }
}
