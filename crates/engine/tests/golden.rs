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
/// Attention à ce que ce test dit, et à ce qu'il ne dit PAS : GGX à
/// simple diffusion perd de l'énergie quand la surface est rugueuse,
/// parce qu'un rayon qui rebondit d'une micro-facette à l'autre n'est
/// compté qu'une fois. C'est une limite CONNUE du modèle (la compenser
/// demande un terme de multi-diffusion, à la Kulla-Conty). La borne
/// basse tolère donc cette perte ; la borne haute, elle, reste serrée —
/// inventer de l'énergie n'a aucune excuse.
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
    // Borne basse lâche, et assumée : la scène est dominée par des
    // surfaces très rugueuses (0,85 pour le mur, 0,55 pour les
    // personnages), où GGX simple diffusion perd beaucoup. Vérifié en
    // forçant la rugosité à 0,1 : la mesure remonte alors au-dessus de
    // 0,80, ce qui prouve que le lobe lui-même est juste et que la perte
    // vient bien du modèle, pas du code. Elle se resserrera le jour où
    // la multi-diffusion sera compensée.
    assert!(
        mean >= 0.55,
        "four spéculaire : luminance moyenne {mean:.4} — au-delà même de la \
         perte connue de GGX simple diffusion ; le lobe perd de l'énergie"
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

// Très petite image, 1 échantillon : le brute force teste TOUS les
// triangles (~430k avec la horde cuite) pour CHAQUE rayon — au-delà,
// Windows tue le GPU (TDR, ~2 s par commande).
const SMALL_W: u32 = 48;
const SMALL_H: u32 = 27;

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
                furnace: Default::default(),
                // 2 instances : une de CHAQUE espèce (la grille alterne) —
                // le cuisson multi-espèces est couverte par l'oracle.
                instance_limit: Some(2),
                debug_view: None,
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
    let render = |mode| -> image::RgbaImage {
        let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
        let camera = Camera::default_orbit();
        let pixels =
            engine::offscreen::render_to_rgba_with_spp(&gpu, mode, W, H, &camera, TIME, 64)
                .expect("rendu hors écran");
        image::RgbaImage::from_raw(W, H, pixels).expect("dimensions incohérentes")
    };
    let hardware = render(OffscreenMode::RayTraced);
    let software = render(OffscreenMode::RayTracedSoftware);

    let block_means = |img: &image::RgbaImage| -> Vec<[f64; 3]> {
        let mut means = Vec::new();
        for by in 0..H / BLOCK {
            for bx in 0..W / BLOCK {
                let mut sum = [0.0f64; 3];
                for y in by * BLOCK..(by + 1) * BLOCK {
                    for x in bx * BLOCK..(bx + 1) * BLOCK {
                        let p = img.get_pixel(x, y);
                        for c in 0..3 {
                            sum[c] += p.0[c] as f64;
                        }
                    }
                }
                means.push(sum.map(|s| s / (BLOCK * BLOCK) as f64));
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
    // Seuil calibré : ~2/255 de dérive résiduelle observée entre pilote
    // et BVH maison sur cette scène — un vrai bug en met des dizaines.
    eprintln!("pire déviation de bloc : {worst:.2}/255");
    assert!(
        worst <= 8.0,
        "matériel (scène instanciée) vs logiciel (scène cuite) : un bloc dévie de \
         {worst:.1}/255 en moyenne — erreur de repère ou d'offset probable \
         (le piège des deux étages)"
    );
}

/// Diagnostic : l'albédo moyen (linéaire) des textures des personnages —
/// pour distinguer « le personnage est sombre parce que sa texture l'est »
/// d'un vrai bug d'éclairage.
#[test]
#[ignore]
fn dump_albedo_stats() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
    let srgb_to_linear = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    for file in ["Alien.glb", "Goat.glb"] {
        let bytes = match std::fs::read(format!("{root}{file}")) {
            Ok(b) => b,
            Err(_) => {
                eprintln!("{file} absent");
                continue;
            }
        };
        let model = engine::skinned::SkinnedModel::from_glb(
            &bytes,
            1.0,
            [1.0; 3],
            glam::Vec3::ZERO,
            0.0,
        )
        .expect("modèle illisible");
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
        std::fs::create_dir_all(&dir).unwrap();
        for (i, (w, h, data)) in model.images.iter().enumerate() {
            let mut sum = [0.0f64; 3];
            for px in data.chunks_exact(4) {
                for c in 0..3 {
                    sum[c] += srgb_to_linear(px[c]);
                }
            }
            let n = (w * h) as f64;
            eprintln!(
                "{file} image {i} : {w}x{h}, moyenne linéaire = [{:.3}, {:.3}, {:.3}]",
                sum[0] / n,
                sum[1] / n,
                sum[2] / n
            );
            // Vignette 512² pour l'œil.
            let img = image::RgbaImage::from_raw(*w, *h, data.clone()).unwrap();
            let thumb = image::imageops::resize(&img, 512, 512, image::imageops::FilterType::Triangle);
            thumb.save(dir.join(format!("{file}-img{i}.png"))).unwrap();
        }
        for (i, m) in model.materials.iter().enumerate() {
            eprintln!(
                "{file} matériau {i} : base {:?}, émissive {:?}, facteur {:?}, rugosité {:.2}",
                m.base_image, m.emissive_image, m.factor, m.roughness
            );
        }
    }
}

/// Diagnostic temporaire : dumpe les rendus matériel/logiciel côte à
/// côte (plus grands que le test) pour voir OÙ ils divergent.
#[test]
#[ignore]
fn dump_hw_sw_pair() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let mut imgs = Vec::new();
    for (name, mode) in [
        ("pair-hardware", OffscreenMode::RayTraced),
        ("pair-software", OffscreenMode::RayTracedSoftware),
    ] {
        let pixels = engine::offscreen::render_to_rgba_with_spp(
            &gpu, mode, 320, 180, &camera, TIME, 16,
        )
        .expect("rendu hors écran");
        let img = image::RgbaImage::from_raw(320, 180, pixels).unwrap();
        img.save(dir.join(format!("{name}.png"))).unwrap();
        imgs.push(img);
    }
    // Masque : rouge là où ça diverge (au-delà de la tolérance), sinon
    // l'image matérielle assombrie.
    let mut mask = imgs[0].clone();
    let mut differing = 0usize;
    for (m, (a, b)) in mask.pixels_mut().zip(imgs[0].pixels().zip(imgs[1].pixels())) {
        let differs = a
            .0
            .iter()
            .zip(b.0.iter())
            .any(|(&x, &y)| x.abs_diff(y) > CHANNEL_TOLERANCE);
        if differs {
            differing += 1;
            *m = image::Rgba([255, 0, 0, 255]);
        } else {
            *m = image::Rgba([a.0[0] / 3, a.0[1] / 3, a.0[2] / 3, 255]);
        }
    }
    mask.save(dir.join("pair-diff.png")).unwrap();
    eprintln!(
        "diff : {differing} pixels ({:.2} %)",
        100.0 * differing as f64 / (320.0 * 180.0)
    );
}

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
