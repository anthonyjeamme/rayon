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

/// Le four blanc SPÉCULAIRE : le même principe, mais sur la couche
/// brillante — celle que le four ordinaire ne regarde jamais, puisqu'il
/// met le Fresnel à zéro. Ici : plus de diffus du tout, miroir parfait
/// (F0 = 1), et chaque matériau garde SA rugosité — la scène en couvre
/// toute la plage, du cube presque poli (0,08) au mur de briques (0,85).
///
/// Depuis la compensation de multi-diffusion (Kulla-Conty/Turquin, voir
/// ggx.rs), le rendement doit frôler 1 : mesuré à 0,984 — le résidu est
/// l'approximation de Turquin (le multi-rebond est réinjecté dans le
/// lobe simple au lieu de sa vraie distribution). Avant elle : 0,60.
#[test]
fn specular_furnace() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let pixels = render_to_rgba(
        &gpu,
        OffscreenMode::SpecularFurnace,
        WIDTH,
        HEIGHT,
        &camera,
        TIME,
    )
    .expect("rendu four spéculaire");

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
    let mean = 2.0 * sum / count as f64; // le shader écrit à mi-échelle
    eprintln!("four spéculaire : rendement moyen du lobe = {mean:.4}");

    assert!(
        mean <= 1.03,
        "four spéculaire : luminance moyenne {mean:.4} — le lobe GGX INVENTE \
         de l'énergie (pdf ou terme de masquage faux)"
    );
    assert!(
        mean >= 0.95,
        "four spéculaire : luminance moyenne {mean:.4} — le lobe (compensé) \
         perd de l'énergie"
    );
}

/// Le four NOIR : toutes les sources éteintes, matériaux et transport
/// réels — l'image doit être un zéro EXACT, sans aucune tolérance. Par
/// linéarité, même une pdf fausse rend zéro sans source : ce que ce test
/// attrape, c'est l'énergie née de nulle part — une lecture hors bornes
/// qui ramasse une émission (l'index de couche décalé nous l'a déjà
/// fait), un buffer mal remis à zéro, un NaN avalé par le tone mapping.
#[test]
fn blackout() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let pixels = render_to_rgba(&gpu, OffscreenMode::Blackout, WIDTH, HEIGHT, &camera, TIME)
        .expect("rendu four noir");
    let lit = pixels
        .chunks_exact(4)
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count();
    assert_eq!(
        lit, 0,
        "four noir : {lit} pixels non noirs — de l'énergie sort de nulle part"
    );
}

/// La PIÈCE NOIRE : l'inverse exact du four noir. Toutes les sources à
/// FOND — plein soleil, ciel de jour — mais la caméra est enfermée dans
/// le bunker du monde, une boîte de pierre close. L'image doit être un
/// noir exact : par où passerait la lumière ? Chaque pixel non noir est
/// une FUITE — fissure d'epsilon entre deux triangles, rayon d'ombre
/// qui transperce un mur, trou de maillage. Le four noir vérifie qu'on
/// n'invente pas d'énergie ; la pièce noire vérifie qu'on n'en laisse
/// pas passer À TRAVERS la matière.
#[test]
fn piece_noire() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let center = glam::Vec3::from(engine::world::BUNKER_CENTER);
    let camera = Camera {
        eye: center + glam::Vec3::new(-1.4, -0.6, -1.1),
        target: center,
        ..Camera::default_orbit()
    };
    let pixels = engine::offscreen::render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        WIDTH,
        HEIGHT,
        &camera,
        TIME,
        64,
        engine::offscreen::OffscreenConfig {
            sun: true,
            sky_intensity: Some(1.2), // plein jour dehors
            // 3×3 chunks autour du bunker : le test juge SES murs, pas
            // le monde — et l'herbe dense a rendu la résidence pleine
            // intenable (la suite entière moulinait des minutes).
            resident_radius: Some(1),
            ..Default::default()
        },
    )
    .expect("rendu pièce noire");
    let lit = pixels
        .chunks_exact(4)
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count();
    if lit != 0 {
        for (i, px) in pixels.chunks_exact(4).enumerate() {
            if px[0] != 0 || px[1] != 0 || px[2] != 0 {
                eprintln!(
                    "  fuite en ({}, {}) : rgb({}, {}, {})",
                    i as u32 % WIDTH,
                    i as u32 / WIDTH,
                    px[0],
                    px[1],
                    px[2]
                );
            }
        }
        // L'image de la fuite : là où c'est noir, rien ; ailleurs, la
        // lumière qui n'aurait jamais dû entrer — amplifiée pour la voir.
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
        std::fs::create_dir_all(&dir).unwrap();
        let mut img = image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels.clone()).unwrap();
        for px in img.pixels_mut() {
            px.0 = [
                px.0[0].saturating_mul(16),
                px.0[1].saturating_mul(16),
                px.0[2].saturating_mul(16),
                255,
            ];
        }
        img.save(dir.join("piece-noire.png")).unwrap();
    }
    assert_eq!(
        lit, 0,
        "pièce noire : {lit} pixels non noirs — la lumière fuit à travers les murs \
         (voir target/golden-failures/piece-noire.png, amplifiée ×16)"
    );
}

// Très petite image, 1 échantillon : le brute force teste TOUS les
// triangles pour CHAQUE rayon — au-delà d'environ 2 s par commande,
// Windows tue le GPU (TDR) et le process meurt en
// STATUS_STACK_BUFFER_OVERRUN, PAR INTERMITTENCE (la scène à ~500k
// triangles depuis l'herbe frôlait la limite : tantôt dessous, tantôt
// dessus — deux nuits de fausses pistes). 32×18 : marge ×2.
const SMALL_W: u32 = 32;
const SMALL_H: u32 = 18;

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
                // 2 instances : une de CHAQUE espèce (la grille alterne) —
                // le cuisson multi-espèces est couverte par l'oracle.
                instance_limit: Some(2),
                // Scène réduite à UN chunk, IDENTIQUE des deux côtés :
                // le brute force paie chaque triangle à chaque rayon —
                // et l'herbe dense (~27k triangles par chunk) rend tout
                // rayon de résidence supérieur intenable sous le TDR.
                // Le chunk du spawn contient de tout : herbe (alpha),
                // bac (eau), pylônes, lanternes, personnage.
                resident_radius: Some(0),
                ..Default::default()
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
/// notre BVH logiciel. Pas de comparaison pixel à pixel ici : le moindre
/// écart d'arrondi entre les unités RT et nos maths fait bifurquer un
/// chemin Monte-Carlo entier — du bruit, pas un bug. On compare donc des
/// MOYENNES PAR BLOCS : le bruit s'annule dans une moyenne, alors qu'un
/// vrai bug (mauvais offset d'attributs, mauvaise texture, erreur de
/// repère) décale des blocs entiers d'un coup.
#[test]
fn hardware_matches_software() {
    const W: u32 = 96;
    const H: u32 = 54;
    const BLOCK: u32 = 6;
    // 256 spp : le bloc de VERRE a rendu ce test plus exigeant. À travers
    // deux interfaces réfractantes (et la réflexion totale interne, à
    // bascule), un epsilon d'écart d'arrondi entre les cœurs RT et notre
    // BVH bifurque des chaînes entières — du bruit de comparaison, pas un
    // biais, mais il ne fond qu'en moyennant plus fort.
    let render = |traversal| -> image::RgbaImage {
        let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
        let camera = Camera::default_orbit();
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            W,
            H,
            &camera,
            TIME,
            256,
            engine::offscreen::OffscreenConfig {
                traversal,
                // Scène réduite à UN chunk, IDENTIQUE des deux côtés :
                // 256 spp sur le BVH logiciel à 25 chunks d'herbe dense
                // crevait le TDR de Windows. Le chunk du spawn a de
                // tout : herbe (alpha), eau, pylônes, personnage.
                resident_radius: Some(0),
                ..Default::default()
            },
        )
        .expect("rendu hors écran");
        image::RgbaImage::from_raw(W, H, pixels).expect("dimensions incohérentes")
    };
    let hardware = render(None);
    let software = render(Some(engine::raytracer::Traversal::SoftwareBvh));

    // Les moyennes se comparent en LINÉAIRE ÉCRÊTÉ, pas en sRGB nu.
    // Deux pièges de la scène nocturne, appris à la dure :
    // - dans les sombres, la pente du gamma sRGB amplifie ~10× un écart
    //   linéaire minuscule — l'oracle voyait 15/255 là où le transport
    //   déviait d'un souffle ;
    // - les CAUSTIQUES (l'accent bleu à travers le bloc de verre) sont un
    //   chaos déterministe : cœurs RT et BVH logiciel bifurquent sur des
    //   epsilons, et une seule firefly déplace la moyenne d'un bloc noir.
    //   L'écrêtage borne sa contribution ; un VRAI bug (offset, repère)
    //   décale tout le bloc, écrêté ou pas.
    let srgb_to_linear = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    const CLAMP: f64 = 0.25; // les flaques de lanternes passent, pas les fireflies
    let block_means = |img: &image::RgbaImage| -> Vec<[f64; 3]> {
        let mut means = Vec::new();
        for by in 0..H / BLOCK {
            for bx in 0..W / BLOCK {
                let mut sum = [0.0f64; 3];
                for y in by * BLOCK..(by + 1) * BLOCK {
                    for x in bx * BLOCK..(bx + 1) * BLOCK {
                        let p = img.get_pixel(x, y);
                        for c in 0..3 {
                            sum[c] += srgb_to_linear(p.0[c]).min(CLAMP);
                        }
                    }
                }
                // Ramené sur l'échelle familière 0-255 (linéaire).
                means.push(sum.map(|s| s * 255.0 / (BLOCK * BLOCK) as f64));
            }
        }
        means
    };
    let mut diffs: Vec<(f64, u32, u32)> = block_means(&hardware)
        .iter()
        .zip(block_means(&software).iter())
        .enumerate()
        .map(|(i, (a, b))| {
            let d = (0..3)
                .map(|c| (a[c] - b[c]).abs())
                .fold(0.0f64, f64::max);
            (d, (i as u32 % (W / BLOCK)) * BLOCK, (i as u32 / (W / BLOCK)) * BLOCK)
        })
        .collect();
    diffs.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
    for (d, x, y) in diffs.iter().take(8) {
        eprintln!("bloc ({x:3},{y:3}) : {d:.2}/255");
    }
    let worst = diffs[0].0;
    // Seuil calibré sur le plancher MESURÉ de l'instrument (en métrique
    // linéaire écrêtée) : 4,3/255 sur la scène nocturne, dont le pire
    // bloc est le couloir de caustiques verre + accent bleu. Un vrai bug
    // (offset d'attributs, erreur de repère) décale des blocs ÉCLAIRÉS
    // entiers — bien au-delà, écrêtage ou pas : le bug des normales
    // d'espèce non tournées vaudrait ici ~13/255.
    eprintln!("pire déviation de bloc : {worst:.2}/255");
    assert!(
        worst <= 8.0,
        "matériel (scène instanciée) vs logiciel (scène cuite) : un bloc dévie de \
         {worst:.1}/255 en moyenne (linéaire écrêté) — erreur de repère ou d'offset \
         probable (le piège des deux étages)"
    );
}

/// Diagnostic : l'albédo moyen (linéaire) des textures des personnages —
/// pour distinguer « le personnage est sombre parce que sa texture l'est »

/// Régénère les images de référence. Ignoré par défaut : à lancer
/// explicitement quand un changement d'image est voulu.
#[test]
#[ignore]
fn bless_references() {
    for (name, mode) in [("raytrace", OffscreenMode::RayTraced)] {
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
