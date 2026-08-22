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

/// Diagnostic : la carte de chaleur du four spéculaire — OÙ le lobe
/// invente-t-il de l'énergie ? Vert : conserve (≈1). Bleu : perd.
/// Rouge : INVENTE, saturé à +10 %. Le ciel (exactement 1) reste noir.
#[test]
#[ignore]
fn dump_furnace_map() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let pixels = engine::offscreen::render_to_rgba_with_spp(
        &gpu,
        OffscreenMode::SpecularFurnace,
        320,
        180,
        &camera,
        TIME,
        512,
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
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let mut map = image::RgbaImage::new(320, 180);
    let mut over = 0usize;
    let mut bands = [0.0f64; 6]; // moyenne par bande horizontale
    let mut band_n = [0usize; 6];
    for (i, px) in pixels.chunks_exact(4).enumerate() {
        // Le shader écrit à mi-échelle : ×2 pour la vraie valeur.
        let lum = 2.0
            * (srgb_to_linear(px[0]) + srgb_to_linear(px[1]) + srgb_to_linear(px[2]))
            / 3.0;
        let (x, y) = (i as u32 % 320, i as u32 / 320);
        bands[(y as usize * 6) / 180] += lum;
        band_n[(y as usize * 6) / 180] += 1;
        let p = if (lum - 1.0).abs() < 0.005 {
            image::Rgba([0, 60, 0, 255]) // conserve
        } else if lum > 1.0 {
            over += 1;
            let t = (((lum - 1.0) / 0.10).min(1.0) * 255.0) as u8;
            image::Rgba([t.max(60), 0, 0, 255]) // invente
        } else {
            let t = (((1.0 - lum) / 0.30).min(1.0) * 255.0) as u8;
            image::Rgba([0, 0, t.max(40), 255]) // perd
        };
        map.put_pixel(x, y, p);
    }
    map.save(dir.join("furnace-map.png")).unwrap();
    for b in 0..6 {
        eprintln!(
            "bande y {:3}-{:3} : moyenne {:.4}",
            b * 30,
            (b + 1) * 30,
            bands[b] / band_n[b].max(1) as f64
        );
    }
    eprintln!("{over} pixels > 1 — carte : furnace-map.png");
}

/// Diagnostic temporaire : dumpe les rendus matériel/logiciel côte à
/// côte (plus grands que le test) pour voir OÙ ils divergent.
#[test]
#[ignore]
fn dump_restir_ab() {
    // Le tableau de bord du ReSTIR temporel, trois instruments :
    //  1. BIAIS : moyennes CONVERGÉES (accumulateur linéaire, 300
    //     frames) — à 1 spp brute, étincelles écrêtées et 8 bits
    //     gonflent la moyenne de +5 % même sans ReSTIR, mesure invalide ;
    //  2. BRUIT SPATIAL : l'énergie haute fréquence d'une frame ;
    //  3. COLLANCE TEMPORELLE : l'autocorrélation du bruit entre deux
    //     frames consécutives — LA métrique qui prédit ce que DLSS-RR
    //     sait fondre. Un débruiteur temporel moyenne du bruit
    //     décorrélé (corr ≈ 0) ; un bruit qui « colle » (corr → 1)
    //     passe pour du signal et reste à l'écran. C'est l'instrument
    //     qui manquait : le grain du sol était INVISIBLE aux deux
    //     premiers (le bruit spatial baissait !).
    // `cargo test -p engine --test golden -- --ignored dump_restir_ab --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let lin = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let luminances = |pixels: &[u8]| -> Vec<f64> {
        pixels
            .chunks_exact(4)
            .map(|p| (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0)
            .collect()
    };
    let mut render = |name: &str, restir: u32, warmup: u32, avg: u32, spatial: u32| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                restir_frames: restir,
                warmup_frames: warmup,
                average_frames: avg,
                // 0 = temporel seul, 1 = + étage spatial, 2 = spatial
                // SEUL (historique jeté chaque frame : l'ORACLE de la
                // fusion par paires — deux réservoirs frais sont
                // réellement indépendants, la théorie s'applique sans
                // excuse, le biais doit être ~nul).
                restir_spatial: spatial >= 1,
                restir_drop_history: spatial == 2,
                ..Default::default()
            },
        )
        .expect("rendu hors écran");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels.clone())
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        luminances(&pixels)
    };

    let truth = render("restir-truth", 0, 0, 300, 0);
    // Le TÉMOIN du plancher Monte-Carlo : une seconde moyenne 300 frames
    // SANS réservoirs, sur des graines indépendantes (frames 300-599).
    // L'écart local |témoin − vérité| dit ce que 300 frames laissent de
    // bruit ; tout écart de la version ReSTIR AU-DELÀ est du biais LOCAL
    // — celui qu'une moyenne globale cache (les ± s'annulent).
    let off_avg2 = render("restir-off-avg2", 0, 301, 300, 0);
    let on_avg = render("restir-on-avg", 30, 0, 300, 0);
    let off_a = render("restir-off", 0, 30, 1, 0);
    let off_b = render("restir-off-next", 0, 31, 1, 0);
    let off_d = render("restir-off-lag4", 0, 34, 1, 0);
    let on_a = render("restir-on", 30, 0, 1, 0);
    let on_b = render("restir-on-next", 31, 0, 1, 0);
    let on_d = render("restir-on-lag4", 34, 0, 1, 0);
    // Les bras de l'ÉTAGE SPATIAL : complet, et « oracle » sans
    // historique.
    let spa_avg = render("restir-spa-avg", 30, 0, 300, 1);
    let spa_a = render("restir-spa", 30, 0, 1, 1);
    let spa_b = render("restir-spa-next", 31, 0, 1, 1);
    let spa_d = render("restir-spa-lag4", 34, 0, 1, 1);
    let solo_avg = render("restir-spa-solo-avg", 30, 0, 300, 2);

    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let hf = |v: &[f64]| {
        let mut sum = 0.0;
        for y in 0..HEIGHT as usize {
            for x in 1..WIDTH as usize {
                sum += (v[y * WIDTH as usize + x] - v[y * WIDTH as usize + x - 1]).abs();
            }
        }
        sum / ((WIDTH - 1) as f64 * HEIGHT as f64)
    };
    // Toutes les mesures de bruit se font sur le SOL ÉCLAIRÉ (les
    // pixels où la vérité porte une vraie lumière) : le ciel, le noir
    // et les rayures émissives — sans bruit — diluaient la mesure, et
    // le plancher de quantification 8 bits corrélait tout le monde
    // (l'OFF « collait » à +0,13 alors que ses graines sont
    // indépendantes : c'était le quantum, pas le bruit).
    let mask: Vec<bool> = truth.iter().map(|&t| t > 0.01).collect();
    let masked = mask.iter().filter(|&&m| m).count();
    // L'autocorrélation lag-1 du BRUIT (l'écart à la vérité), par pixel.
    let autocorr = |a: &[f64], b: &[f64]| {
        let (mut num, mut da, mut db) = (0.0, 0.0, 0.0);
        for i in 0..truth.len() {
            if !mask[i] {
                continue;
            }
            let na = a[i] - truth[i];
            let nb = b[i] - truth[i];
            num += na * nb;
            da += na * na;
            db += nb * nb;
        }
        num / (da * db).sqrt().max(1e-12)
    };
    // Le bruit RMS (L2) : sensible aux QUEUES LOURDES — les rares
    // pixels au poids W énorme que la moyenne des différences (L1)
    // ne voit presque pas.
    let rms = |a: &[f64]| {
        let sum: f64 = truth
            .iter()
            .zip(a.iter())
            .zip(mask.iter())
            .filter(|(_, &m)| m)
            .map(|((t, x), _)| (x - t) * (x - t))
            .sum();
        (sum / masked as f64).sqrt()
    };

    eprintln!(
        "BIAIS (moyennes convergées) : {:+.2} % — masque « sol éclairé » : {} % des pixels",
        100.0 * (mean(&on_avg) - mean(&truth)) / mean(&truth),
        100 * masked / truth.len()
    );
    // Le biais LOCAL : l'écart absolu par pixel, comparé au plancher du
    // témoin. Moyenne et queue (p95) sur le masque — et une carte de
    // chaleur pour VOIR où il se concentre (cases claires ? frontières
    // du damier ?).
    let local = |img: &[f64]| -> (f64, f64) {
        let mut devs: Vec<f64> = truth
            .iter()
            .zip(img.iter())
            .zip(mask.iter())
            .filter(|(_, &m)| m)
            .map(|((t, x), _)| (x - t).abs() / t.max(1e-4))
            .collect();
        devs.sort_by(f64::total_cmp);
        let mean_dev = devs.iter().sum::<f64>() / devs.len() as f64;
        (mean_dev, devs[devs.len() * 95 / 100])
    };
    let (floor_mean, floor_p95) = local(&off_avg2);
    let (on_mean, on_p95) = local(&on_avg);
    eprintln!(
        "biais LOCAL |Δ|/vérité (masqué) : témoin MC {:.1} % (p95 {:.1} %) — \
         ReSTIR {:.1} % (p95 {:.1} %) — l'excès au-delà du témoin est du biais",
        100.0 * floor_mean,
        100.0 * floor_p95,
        100.0 * on_mean,
        100.0 * on_p95
    );
    let mut heat = image::RgbImage::new(WIDTH, HEIGHT);
    for (i, px) in heat.pixels_mut().enumerate() {
        let d = (on_avg[i] - truth[i]) / truth[i].max(1e-4);
        // Rouge = ReSTIR invente, bleu = il perd ; gain ×4 (25 % = plein).
        let r = (d.max(0.0) * 4.0 * 255.0).min(255.0) as u8;
        let b = ((-d).max(0.0) * 4.0 * 255.0).min(255.0) as u8;
        *px = image::Rgb([r, if mask[i] { 24 } else { 0 }, b]);
    }
    heat.save(dir.join("restir-bias-map.png")).unwrap();
    eprintln!(
        "bruit spatial HF à 1 spp : {:.1} % du nu ({:.5} vs {:.5})",
        100.0 * hf(&on_a) / hf(&off_a),
        hf(&on_a),
        hf(&off_a)
    );
    eprintln!(
        "bruit RMS (masqué, queues lourdes comprises) : sans ReSTIR {:.5}, avec {:.5} ({:.1} %)",
        rms(&off_a),
        rms(&on_a),
        100.0 * rms(&on_a) / rms(&off_a)
    );
    eprintln!(
        "COLLANCE du bruit (autocorr masquée) : lag-1 sans {:+.3} avec {:+.3} — \
         lag-4 sans {:+.3} avec {:+.3} \
         — un débruiteur temporel ne fond que ce qui est proche de zéro",
        autocorr(&off_a, &off_b),
        autocorr(&on_a, &on_b),
        autocorr(&off_a, &off_d),
        autocorr(&on_a, &on_d)
    );
    let (spa_mean, spa_p95) = local(&spa_avg);
    eprintln!(
        "ÉTAGE SPATIAL — biais : {:+.2} % — local {:.1} % (p95 {:.1} %) — \
         RMS {:.5} ({:.1} % du sans) — collance lag-1 {:+.3}, lag-4 {:+.3}",
        100.0 * (mean(&spa_avg) - mean(&truth)) / mean(&truth),
        100.0 * spa_mean,
        100.0 * spa_p95,
        rms(&spa_a),
        100.0 * rms(&spa_a) / rms(&off_a),
        autocorr(&spa_a, &spa_b),
        autocorr(&spa_a, &spa_d)
    );
    let (solo_mean, solo_p95) = local(&solo_avg);
    eprintln!(
        "ORACLE spatial seul (sans historique) — biais : {:+.2} % — \
         local {:.1} % (p95 {:.1} %) — un écart ici est un BUG de la fusion, \
         pas une corrélation",
        100.0 * (mean(&solo_avg) - mean(&truth)) / mean(&truth),
        100.0 * solo_mean,
        100.0 * solo_p95
    );
}

#[test]
#[ignore]
fn dump_restir_dlss() {
    // LA SONDE QUI VOIT CE QUE L'ŒIL VOIT : le rendu à travers DLSS Ray
    // Reconstruction, ReSTIR éteint puis allumé, caméra posée, 60
    // frames de régime établi. Tous les autres instruments mesurent le
    // signal BRUT — ils juraient « sain » pendant que l'écran montrait
    // du grain : le débruiteur est une boîte noire, on ne juge sa
    // sortie qu'en la mesurant. Métrique : l'énergie haute fréquence de
    // la SORTIE débruitée, sur le sol éclairé — le grain résiduel — et
    // le PAPILLOTEMENT (la différence entre deux sorties consécutives).
    // `cargo test -p engine --test golden -- --ignored dump_restir_dlss --nocapture`
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU DLSS");
    // La caméra du TÉMOIN : posée au pied d'une lanterne, regardant sa
    // flaque de lumière en angle rasant — le cadrage exact des captures
    // où le grain est apparu. La caméra par défaut (esplanade au loin)
    // le manquait : ses sorties étaient propres dans les deux modes. Les
    // lampes sont hachées des coordonnées : on demande au monde.
    let world = engine::world::World::new(
        engine::raytracer::BrickMaps::default(),
        &engine::displace::HeightMap::flat(),
    );
    let mut lamp = glam::Vec3::new(6.0, 0.5, 6.0);
    'chunks: for cz in 0..4 {
        for cx in 0..4 {
            let c = world.generate(cx, cz);
            if let Some(l) = c.lights.first() {
                lamp = glam::Vec3::from(l.corner)
                    + 0.5 * (glam::Vec3::from(l.edge1) + glam::Vec3::from(l.edge2));
                break 'chunks;
            }
        }
    }
    let pool = glam::Vec3::new(lamp.x, -1.0, lamp.z);
    let camera = Camera {
        eye: pool + glam::Vec3::new(2.4, 0.9, 2.4),
        target: pool + glam::Vec3::new(-1.2, 0.0, -1.2),
        ..Camera::default_orbit()
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let lin = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    // La résolution du VIEWER (fenêtre 1280×720 → DLSS reçoit du
    // 640×360) : à 640×360 de sonde, DLSS ne recevait que du 320×180 et
    // lissait tout autrement.
    const PW: u32 = 1280;
    const PH: u32 = 720;
    let mut render = |name: &str, restir: u32, warmup: u32, drift: [f32; 3]| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                restir_frames: restir,
                warmup_frames: warmup,
                dlss: true,
                drift,
                ..Default::default()
            },
        )
        .expect("rendu DLSS hors écran");
        image::RgbaImage::from_raw(PW, PH, pixels.clone())
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        pixels
            .chunks_exact(4)
            .map(|p| (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0)
            .collect()
    };
    let off_a = render("dlss-off", 0, 60, [0.0; 3]);
    let off_b = render("dlss-off-next", 0, 61, [0.0; 3]);
    let on_a = render("dlss-on", 60, 0, [0.0; 3]);
    let on_b = render("dlss-on-next", 61, 0, [0.0; 3]);
    // Le régime EN MOUVEMENT : la caméra marche (≈1,8 m/s à 60 Hz),
    // comme le joueur quand le grain apparaît — reprojection, rejets de
    // similarité et historique DLSS travaillent VRAIMENT.
    const WALK: [f32; 3] = [-0.021, 0.0, -0.021];
    let m_off = render("dlss-move-off", 0, 60, WALK);
    let m_on = render("dlss-move-on", 60, 0, WALK);

    // Le masque « sol éclairé » depuis la sortie propre (OFF).
    let mask: Vec<bool> = off_a.iter().map(|&l| l > 0.01).collect();
    let masked = mask.iter().filter(|&&m| m).count().max(1);
    // Le GRAIN : l'énergie haute fréquence de la sortie débruitée —
    // absolue, et RELATIVE à la luminance locale (le grain des zones
    // sombres pèse peu en absolu mais saute aux yeux ; l'œil voit du
    // contraste, pas des watts).
    let hf = |v: &[f64]| {
        let mut sum = 0.0;
        let mut rel = 0.0;
        let mut count = 0usize;
        for y in 0..PH as usize {
            for x in 1..PW as usize {
                let i = y * PW as usize + x;
                if mask[i] && mask[i - 1] {
                    let d = (v[i] - v[i - 1]).abs();
                    sum += d;
                    rel += d / (0.5 * (v[i] + v[i - 1]) + 1e-3);
                    count += 1;
                }
            }
        }
        (sum / count.max(1) as f64, rel / count.max(1) as f64)
    };
    // Le PAPILLOTEMENT : ce qui change d'une sortie à la suivante.
    let flicker = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b.iter())
            .zip(mask.iter())
            .filter(|(_, &m)| m)
            .map(|((x, y), _)| (x - y).abs())
            .sum::<f64>()
            / masked as f64
    };
    let (off_abs, off_rel) = hf(&off_a);
    let (on_abs, on_rel) = hf(&on_a);
    eprintln!(
        "SORTIE DLSS-RR (masque {} %) — GRAIN : absolu sans {:.5} avec {:.5} \
         ({:.0} %) — RELATIF sans {:.4} avec {:.4} ({:.0} %)",
        100 * masked / off_a.len(),
        off_abs,
        on_abs,
        100.0 * on_abs / off_abs.max(1e-12),
        off_rel,
        on_rel,
        100.0 * on_rel / off_rel.max(1e-12)
    );
    eprintln!(
        "PAPILLOTEMENT : sans ReSTIR {:.5}, avec {:.5} ({:.0} %)",
        flicker(&off_a, &off_b),
        flicker(&on_a, &on_b),
        100.0 * flicker(&on_a, &on_b) / flicker(&off_a, &off_b).max(1e-12)
    );
    // En mouvement : le masque vient de l'image OFF en mouvement (les
    // deux séquences finissent à la même caméra).
    let mask_m: Vec<bool> = m_off.iter().map(|&l| l > 0.01).collect();
    let hf_m = |v: &[f64]| {
        let mut sum = 0.0;
        let mut rel = 0.0;
        let mut count = 0usize;
        for y in 0..PH as usize {
            for x in 1..PW as usize {
                let i = y * PW as usize + x;
                if mask_m[i] && mask_m[i - 1] {
                    let d = (v[i] - v[i - 1]).abs();
                    sum += d;
                    rel += d / (0.5 * (v[i] + v[i - 1]) + 1e-3);
                    count += 1;
                }
            }
        }
        (sum / count.max(1) as f64, rel / count.max(1) as f64)
    };
    let (moff_abs, moff_rel) = hf_m(&m_off);
    let (mon_abs, mon_rel) = hf_m(&m_on);
    eprintln!(
        "EN MOUVEMENT — GRAIN : absolu sans {:.5} avec {:.5} ({:.0} %) — \
         RELATIF sans {:.4} avec {:.4} ({:.0} %)",
        moff_abs,
        mon_abs,
        100.0 * mon_abs / moff_abs.max(1e-12),
        moff_rel,
        mon_rel,
        100.0 * mon_rel / moff_rel.max(1e-12)
    );
}

#[test]
#[ignore]
fn dump_bac() {
    // Le BAC À EAU du spawn, cadré de trois quarts : reflets des
    // lanternes et du ciel sur la nappe, damier du fond par réfraction.
    // `cargo test -p engine --test golden -- --ignored dump_bac --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera {
        eye: glam::Vec3::new(6.2, 0.4, 6.0),
        target: glam::Vec3::new(9.0, -0.8, 9.0),
        ..Camera::default_orbit()
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let mut shoot = |name: &str, cam: &Camera| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            cam,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                average_frames: 64,
                ..Default::default()
            },
        )
        .expect("rendu bac");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    shoot("bac", &camera);
    // Vu de DESSUS (l'aplomb : on doit voir le fond ET un voile de
    // ciel) et en RASANT (le reflet domine mais le fond doit rester
    // lisible) — les deux angles du verdict d'Anthony.
    shoot(
        "bac-dessus",
        &Camera {
            eye: glam::Vec3::new(9.0, 1.6, 8.2),
            target: glam::Vec3::new(9.0, -0.8, 9.0),
            ..Camera::default_orbit()
        },
    );
    shoot(
        "bac-rasant",
        &Camera {
            eye: glam::Vec3::new(7.3, -0.38, 7.3),
            target: glam::Vec3::new(9.6, -0.72, 9.6),
            ..Camera::default_orbit()
        },
    );
}

#[test]
#[ignore]
fn dump_bac_dlss() {
    // Le bac VU PAR L'ŒIL : 1 spp à travers DLSS Ray Reconstruction,
    // une seule frame après chauffe — le régime exact du viewer, celui
    // où l'eau virait au « bain d'étain » pendant que les moyennes
    // 64 frames juraient que tout allait bien. C'est la sonde du split
    // de l'eau : les deux couches doivent exister dans UNE frame.
    // `cargo test -p engine --test golden -- --ignored dump_bac_dlss --nocapture`
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let mut shoot = |name: &str, cam: &Camera| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            cam,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                restir_frames: 90,
                restir_spatial: true,
                radiance_cache: true,
                dlss: true,
                resident_radius: Some(1),
                ..Default::default()
            },
        )
        .expect("rendu bac DLSS");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    shoot(
        "bac-dlss",
        &Camera {
            eye: glam::Vec3::new(6.2, 0.4, 6.0),
            target: glam::Vec3::new(9.0, -0.8, 9.0),
            ..Camera::default_orbit()
        },
    );
    shoot(
        "bac-dessus-dlss",
        &Camera {
            eye: glam::Vec3::new(9.0, 1.6, 8.2),
            target: glam::Vec3::new(9.0, -0.8, 9.0),
            ..Camera::default_orbit()
        },
    );
    shoot(
        "bac-rasant-dlss",
        &Camera {
            eye: glam::Vec3::new(7.3, -0.38, 7.3),
            target: glam::Vec3::new(9.6, -0.72, 9.6),
            ..Camera::default_orbit()
        },
    );
}

#[test]
#[ignore]
fn dump_montagnes() {
    // Le PAYSAGE de la démo : depuis le terrain de jeu, plein cadre sur
    // l'anneau de montagnes — le relief, les couleurs par pente et
    // altitude, l'horizon fermé.
    // `cargo test -p engine --test golden -- --ignored dump_montagnes --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let mut shoot = |name: &str, cam: &Camera| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            cam,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                average_frames: 48,
                ..Default::default()
            },
        )
        .expect("rendu paysage");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    shoot(
        "montagnes",
        &Camera {
            eye: glam::Vec3::new(0.6, 0.6, 10.0),
            target: glam::Vec3::new(-8.0, 8.0, -46.0),
            ..Camera::default_orbit()
        },
    );
    shoot(
        "montagnes-vallee",
        &Camera {
            eye: glam::Vec3::new(2.0, 4.5, 2.0),
            target: glam::Vec3::new(30.0, 10.0, 42.0),
            ..Camera::default_orbit()
        },
    );
    // La vue des GROUPES sur le même paysage : une couleur par
    // instance TLAS — les paliers de LOD du terrain se lisent d'un
    // coup d'œil (chaque chunk change de couleur avec son niveau).
    let pixels = engine::offscreen::render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        WIDTH,
        HEIGHT,
        &Camera {
            eye: glam::Vec3::new(0.6, 3.0, 10.0),
            target: glam::Vec3::new(-8.0, 6.0, -46.0),
            ..Camera::default_orbit()
        },
        TIME,
        1,
        engine::offscreen::OffscreenConfig {
            debug_view: Some(engine::raytracer::DebugView::Clusters),
            ..Default::default()
        },
    )
    .expect("rendu groupes");
    image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
        .unwrap()
        .save(dir.join("montagnes-groupes.png"))
        .unwrap();
}

#[test]
#[ignore]
fn dump_traine_dlss() {
    // La sonde des TRAÎNÉES au saut : caméra qui MONTE vite (la dérive
    // verticale du saut), lanternes contre le ciel, 1 spp à travers
    // DLSS Ray Reconstruction — la frame capturée doit montrer des
    // lampes nettes, pas des comètes. C'est la note d'Anthony : « quand
    // on saute, les lumières font des traînées, surtout sur le skybox ».
    // `cargo test -p engine --test golden -- --ignored dump_traine_dlss --nocapture`
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    // Contre-plongée sur la PREMIÈRE lanterne du monde : cadrée contre
    // le ciel — c'est là que la traînée se voit.
    let world = engine::world::World::new(
        engine::raytracer::BrickMaps::default(),
        &engine::displace::HeightMap::flat(),
    );
    let mut lamp = glam::Vec3::new(6.0, 0.5, 6.0);
    'chunks: for cz in 0..4 {
        for cx in 0..4 {
            let c = world.generate(cx, cz);
            if let Some(l) = c.lights.first() {
                lamp = glam::Vec3::from(l.corner)
                    + 0.5 * (glam::Vec3::from(l.edge1) + glam::Vec3::from(l.edge2));
                break 'chunks;
            }
        }
    }
    // Sous la lanterne, à la regarder presque à la verticale : la
    // plaque émissive au centre du cadre, le CIEL derrière — le fond
    // LOINTAIN où Anthony voit les comètes (sur fond proche, le mur
    // est éclairé par la même lampe : le contraste est faible et la
    // traînée invisible).
    let camera = Camera {
        eye: glam::Vec3::new(
            lamp.x + 0.2,
            (lamp.y - 1.9).max(-0.85),
            lamp.z + 1.6,
        ),
        target: lamp + glam::Vec3::new(0.0, 0.1, 0.0),
        ..Camera::default_orbit()
    };
    let pixels = engine::offscreen::render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        WIDTH,
        HEIGHT,
        &camera,
        TIME,
        1,
        engine::offscreen::OffscreenConfig {
            restir_frames: 60,
            restir_spatial: true,
            radiance_cache: true,
            dlss: true,
            resident_radius: Some(1),
            // ~4,3 m/s vertical à 60 fps — l'ordre de grandeur du saut.
            drift: [0.0, 0.072, 0.0],
            ..Default::default()
        },
    )
    .expect("rendu traînées");
    image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
        .unwrap()
        .save(dir.join("traine-dlss.png"))
        .unwrap();
    // La CONTRE-ÉPREUVE : caméra POSÉE là où la dérive ARRIVE (l'œil a
    // monté de drift × 60 frames pendant la chauffe). Ce qui reste dans
    // le ciel ici est de la skybox (un rai peint n'est pas une comète) —
    // seule la DIFFÉRENCE entre les deux images accuse le mouvement.
    let lift = glam::Vec3::new(0.0, 0.072 * 60.0, 0.0);
    let arrived = Camera {
        eye: camera.eye + lift,
        target: camera.target + lift,
        ..camera
    };
    let still = engine::offscreen::render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        WIDTH,
        HEIGHT,
        &arrived,
        TIME,
        1,
        engine::offscreen::OffscreenConfig {
            restir_frames: 60,
            restir_spatial: true,
            radiance_cache: true,
            dlss: true,
            resident_radius: Some(1),
            ..Default::default()
        },
    )
    .expect("rendu témoin posé");
    image::RgbaImage::from_raw(WIDTH, HEIGHT, still)
        .unwrap()
        .save(dir.join("traine-statique.png"))
        .unwrap();
}

#[test]
#[ignore]
fn dump_batiment() {
    // La ruine industrielle glTF (assets/buildings), vue du spawn.
    // `cargo test -p engine --test golden -- --ignored dump_batiment --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera {
        eye: glam::Vec3::new(0.6, 1.2, 2.5),
        target: glam::Vec3::new(3.0, 1.0, -6.5),
        ..Camera::default_orbit()
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let mut shoot = |name: &str, cam: &Camera| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            cam,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                average_frames: 64,
                ..Default::default()
            },
        )
        .expect("rendu bâtiment");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    shoot("batiment", &camera);
    // L'herbe du chunk (0,0), au ras du sol : le foyer calculé à la
    // main est vers (4.9, 4.7) — voisin d'un second en (5.8, 3.2).
    shoot(
        "herbe",
        &Camera {
            eye: glam::Vec3::new(3.2, -0.45, 2.4),
            target: glam::Vec3::new(5.2, -0.95, 4.2),
            ..Camera::default_orbit()
        },
    );
}

#[test]
#[ignore]
fn dump_ombre_chrono() {
    // Le CHRONO du régime temps réel sur la vue la plus chère : l'herbe
    // plein cadre, au ras du sol. 1 spp, ReSTIR complet + cache — le
    // profil du viewer, en 640×360. C'est l'instrument de l'A/B des
    // ombres opaques du feuillage : chaque rayon d'ombre qui traverse
    // une touffe alpha-testée marche de trou en trou (jusqu'à 32
    // relances + 1 lecture de texture chacune).
    // `cargo test -p engine --test golden -- --ignored dump_ombre_chrono --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera {
        eye: glam::Vec3::new(3.2, -0.45, 2.4),
        target: glam::Vec3::new(5.2, -0.95, 4.2),
        ..Camera::default_orbit()
    };
    let t0 = std::time::Instant::now();
    let _ = engine::offscreen::render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        WIDTH,
        HEIGHT,
        &camera,
        TIME,
        1,
        engine::offscreen::OffscreenConfig {
            restir_frames: 40,
            restir_spatial: true,
            radiance_cache: true,
            average_frames: 200,
            resident_radius: Some(1),
            print_pass_ms: true,
            ..Default::default()
        },
    )
    .expect("rendu chrono");
    let ms = t0.elapsed().as_secs_f64() / 240.0 * 1000.0;
    eprintln!("CHRONO herbe plein cadre (240 frames, 1 spp, ReSTIR+cache) : {ms:.2} ms/frame");
}

#[test]
#[ignore]
fn dump_cache_ab() {
    // Le tableau de bord du CACHE DE RADIANCE : biais convergé (le
    // cache remplace les rebonds 2+ par une valeur apprise — s'il perd
    // ou invente de l'énergie indirecte, c'est ici), biais local, et
    // bruit d'une frame (la promesse : MOINS de bruit indirect, les
    // rebonds profonds ne re-flottent plus). La chauffe (240 frames)
    // remplit la table avant toute mesure — un cache froid ne termine
    // rien (confiance sous le seuil) et mesurerait le chemin nu.
    // `cargo test -p engine --test golden -- --ignored dump_cache_ab --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let camera = Camera::default_orbit();
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let lin = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut render = |name: &str, warmup: u32, avg: u32, cache: bool| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                warmup_frames: warmup,
                average_frames: avg,
                radiance_cache: cache,
                ..Default::default()
            },
        )
        .expect("rendu hors écran");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels.clone())
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        pixels
            .chunks_exact(4)
            .map(|p| (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0)
            .collect()
    };
    let truth = render("cache-truth", 0, 300, false);
    let off_avg2 = render("cache-off-avg2", 301, 300, false);
    let on_avg = render("cache-on-avg", 240, 300, true);
    let off_a = render("cache-off", 30, 1, false);
    let on_a = render("cache-on", 240, 1, true);
    let mask: Vec<bool> = truth.iter().map(|&t| t > 0.01).collect();
    let masked = mask.iter().filter(|&&m| m).count().max(1);
    let mean = |v: &[f64]| v.iter().sum::<f64>() / v.len() as f64;
    let local = |img: &[f64]| -> (f64, f64) {
        let mut devs: Vec<f64> = truth
            .iter()
            .zip(img.iter())
            .zip(mask.iter())
            .filter(|(_, &m)| m)
            .map(|((t, x), _)| (x - t).abs() / t.max(1e-4))
            .collect();
        devs.sort_by(f64::total_cmp);
        let mean_dev = devs.iter().sum::<f64>() / devs.len() as f64;
        (mean_dev, devs[devs.len() * 95 / 100])
    };
    let rms = |a: &[f64]| {
        let sum: f64 = truth
            .iter()
            .zip(a.iter())
            .zip(mask.iter())
            .filter(|(_, &m)| m)
            .map(|((t, x), _)| (x - t) * (x - t))
            .sum();
        (sum / masked as f64).sqrt()
    };
    eprintln!(
        "CACHE DE RADIANCE — biais convergé : {:+.2} %",
        100.0 * (mean(&on_avg) - mean(&truth)) / mean(&truth)
    );
    let (floor_mean, floor_p95) = local(&off_avg2);
    let (on_mean, on_p95) = local(&on_avg);
    eprintln!(
        "biais LOCAL : témoin MC {:.1} % (p95 {:.1} %) — cache {:.1} % (p95 {:.1} %)",
        100.0 * floor_mean,
        100.0 * floor_p95,
        100.0 * on_mean,
        100.0 * on_p95
    );
    eprintln!(
        "bruit RMS 1 frame : sans {:.5}, avec {:.5} ({:.1} %)",
        rms(&off_a),
        rms(&on_a),
        100.0 * rms(&on_a) / rms(&off_a)
    );
    // Le TEMPS : 200 frames au chrono, cache éteint puis allumé (cache
    // déjà chaud — la chauffe est dans le warmup). Si la terminaison ne
    // raccourcit presque rien — la roulette russe tue déjà la plupart
    // des chemins avant le 2ᵉ rebond — ce chiffre le dira sans pitié.
    let mut clock = |cache: bool| -> f64 {
        let t0 = std::time::Instant::now();
        let _ = render("cache-clock", 240, 200, cache);
        t0.elapsed().as_secs_f64() / 440.0 * 1000.0
    };
    let ms_off = clock(false);
    let ms_on = clock(true);
    eprintln!(
        "TEMPS par frame (chauffe+mesure, 440 frames) : sans {:.2} ms, avec {:.2} ms ({:+.1} %)",
        ms_off,
        ms_on,
        100.0 * (ms_on - ms_off) / ms_off
    );
    // La carte du biais : rouge = le cache invente, bleu = il perd.
    let mut heat = image::RgbImage::new(WIDTH, HEIGHT);
    for (i, px) in heat.pixels_mut().enumerate() {
        let d = (on_avg[i] - truth[i]) / truth[i].max(1e-4);
        let r = (d.max(0.0) * 4.0 * 255.0).min(255.0) as u8;
        let b = ((-d).max(0.0) * 4.0 * 255.0).min(255.0) as u8;
        *px = image::Rgb([r, if mask[i] { 24 } else { 0 }, b]);
    }
    heat.save(dir.join("cache-bias-map.png")).unwrap();
}

#[test]
#[ignore]
fn dump_cache_noire() {
    // La PIÈCE NOIRE, version cache de radiance : le test de FUITE le
    // plus dur. La caméra commence DEHORS en plein jour (la chauffe
    // remplit le cache de cellules très lumineuses), puis dérive à
    // travers le mur jusqu'au cœur du bunker — la frame mesurée est à
    // l'intérieur, à 1 échantillon, cache actif. Le danger propre au
    // cache : un voxel à cheval sur un mur (ou le sol qui continue
    // dessous) sert sa lumière du dehors à un chemin du dedans. Le
    // seau de normale coupe les faces opposées ; ce test dit ce qui
    // reste. Zéro strict attendu ; chaque pixel non noir est chiffré.
    // `cargo test -p engine --test golden -- --ignored dump_cache_noire --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let center = glam::Vec3::from(engine::world::BUNKER_CENTER);
    let inside = center + glam::Vec3::new(-1.4, -0.6, -1.1);
    let outside = center + glam::Vec3::new(14.0, 6.0, 11.0);
    const WARM: u32 = 150;
    let drift = (inside - outside) / WARM as f32;
    let camera = Camera {
        eye: outside,
        target: outside + (center - outside).normalize() * 4.0,
        ..Camera::default_orbit()
    };
    let mut shoot = |cache: bool| -> Vec<u8> {
        engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                sun: true,
                sky_intensity: Some(1.2),
                warmup_frames: WARM,
                radiance_cache: cache,
                drift: drift.to_array(),
                ..Default::default()
            },
        )
        .expect("rendu pièce noire cache")
    };
    // Le TÉMOIN sans cache : la même trajectoire, le même 1 spp — si
    // lui aussi fuit, la fuite n'est pas dans le cache.
    let control = shoot(false);
    let control_lit = control
        .chunks_exact(4)
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count();
    eprintln!("témoin SANS cache : {control_lit} pixels non noirs");
    // Le DISCRIMINANT : cache actif mais chauffe ENTIÈREMENT dedans
    // (aucune frame n'a vu le soleil). Tout dépôt intérieur vaut zéro —
    // un pixel brillant ici ne peut venir que de la mécanique du cache
    // elle-même, pas d'une vraie lumière stockée.
    let inside_only = engine::offscreen::render_to_rgba_configured(
        &gpu,
        OffscreenMode::RayTraced,
        WIDTH,
        HEIGHT,
        &Camera {
            eye: inside,
            target: center,
            ..Camera::default_orbit()
        },
        TIME,
        1,
        engine::offscreen::OffscreenConfig {
            sun: true,
            sky_intensity: Some(1.2),
            warmup_frames: WARM,
            radiance_cache: true,
            ..Default::default()
        },
    )
    .expect("rendu pièce noire cache statique");
    let inside_lit = inside_only
        .chunks_exact(4)
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count();
    eprintln!("cache, chauffe DEDANS uniquement : {inside_lit} pixels non noirs");
    let pixels = shoot(true);
    let lit = pixels
        .chunks_exact(4)
        .filter(|px| px[0] != 0 || px[1] != 0 || px[2] != 0)
        .count();
    let max = pixels
        .chunks_exact(4)
        .map(|px| px[0].max(px[1]).max(px[2]))
        .max()
        .unwrap_or(0);
    eprintln!(
        "PIÈCE NOIRE avec cache : {lit} pixels non noirs (sur {}), maximum {max}/255",
        pixels.len() / 4
    );
    if lit != 0 {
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
        img.save(dir.join("cache-noire.png")).unwrap();
    }
}

#[test]
#[ignore]
fn dump_restir_noir() {
    // L'instrument des POINTS NOIRS COLLANTS. Observation d'Anthony
    // (2026-08-21, DLSS coupé) : un nombre anormal de pixels NOIRS dans
    // les zones éclairées, exactement là où le grain vit — et DLSS
    // « répand » le problème. Hypothèse à chiffrer AVANT toute
    // correction : le réservoir temporel élit une lampe OCCLUDÉE depuis
    // ce pixel (p̂ ignore la visibilité par construction) et la
    // réutilisation rend ce mauvais choix COLLANT — sans ReSTIR le
    // pile-ou-face se rejoue chaque frame, avec ReSTIR il se fige.
    // Trois chiffres tranchent :
    //  1. DENSITÉ : la part de pixels noirs dans la zone éclairée,
    //     avec et sans ReSTIR — même tirage en moyenne, ou pas ?
    //  2. COLLANCE : P(noir à t+1 | noir à t). Pile-ou-face indépendant
    //     → égale à la densité ; réservoir figé → proche de 1.
    //  3. PERSISTANCE : la part de pixels noirs sur SIX frames d'affilée
    //     (densité⁶ si indépendant, c.-à-d. quasi zéro).
    // Carte : restir-noir-map.png, blanc = noir 6 frames de suite avec
    // ReSTIR — à comparer aux zones granuleuses des captures.
    // `cargo test -p engine --test golden -- --ignored dump_restir_noir --nocapture`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    // La vue du SPAWN, recalculée par la formule exacte du viewer :
    // caméra d'épaule derrière le personnage, orientation déduite de la
    // caméra par défaut — le cadrage des captures d'Anthony.
    let spawn = glam::Vec3::from(engine::raytracer::CHARACTER_SPAWN);
    let base = Camera::default_orbit();
    let dir0 = (base.target - base.eye).normalize();
    let pitch = dir0.y.asin();
    let look = glam::Vec3::new(0.0, pitch.sin(), -pitch.cos());
    let head = spawn + glam::Vec3::new(0.0, 1.7, 0.0);
    let mut eye = head - look * 4.5;
    eye.y = eye.y.max(-0.85);
    let camera = Camera {
        eye,
        target: head,
        ..base
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    const PW: u32 = 1280;
    const PH: u32 = 720;
    let lin = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut render = |name: &str, restir: u32, warmup: u32, avg: u32| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                restir_frames: restir,
                warmup_frames: warmup,
                average_frames: avg,
                ..Default::default()
            },
        )
        .expect("rendu hors écran");
        image::RgbaImage::from_raw(PW, PH, pixels.clone())
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        pixels
            .chunks_exact(4)
            .map(|p| (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0)
            .collect()
    };
    // La vérité convergée (sans réservoirs) donne le masque « éclairé »
    // et le niveau attendu de chaque pixel.
    let truth = render("noir-truth", 0, 0, 300);
    const FRAMES: usize = 6;
    let mut offs: Vec<Vec<f64>> = Vec::new();
    let mut ons: Vec<Vec<f64>> = Vec::new();
    for i in 0..FRAMES as u32 {
        offs.push(render(&format!("noir-off-{i}"), 0, 60 + i, 1));
        ons.push(render(&format!("noir-on-{i}"), 60 + i, 0, 1));
    }
    // « Noir » : quasi rien à l'écran là où la vérité porte une vraie
    // lumière — le pixel a payé son rayon d'ombre pour une lampe qui ne
    // le voit pas (ou élu une lampe marginale).
    let mask: Vec<bool> = truth.iter().map(|&t| t > 0.01).collect();
    let masked = mask.iter().filter(|&&m| m).count().max(1);
    let black = |v: &[f64]| -> Vec<bool> {
        v.iter()
            .zip(mask.iter())
            .map(|(&l, &m)| m && l < 0.0015)
            .collect()
    };
    let stats = |frames: &[Vec<f64>], label: &str| -> Vec<bool> {
        let blacks: Vec<Vec<bool>> = frames.iter().map(|f| black(f)).collect();
        let density = blacks
            .iter()
            .map(|b| b.iter().filter(|&&x| x).count())
            .sum::<usize>() as f64
            / (FRAMES * masked) as f64;
        // Collance : sur les paires consécutives, part des noirs de t
        // encore noirs à t+1.
        let mut still = 0usize;
        let mut total = 0usize;
        let mut always: Vec<bool> = blacks[0].clone();
        for t in 0..FRAMES - 1 {
            for i in 0..blacks[t].len() {
                if blacks[t][i] {
                    total += 1;
                    if blacks[t + 1][i] {
                        still += 1;
                    }
                }
            }
        }
        for b in &blacks[1..] {
            for (a, &x) in always.iter_mut().zip(b.iter()) {
                *a = *a && x;
            }
        }
        let persistent = always.iter().filter(|&&x| x).count();
        eprintln!(
            "{label} — densité de noirs (zone éclairée) : {:.2} % — \
             collance P(noir t+1 | noir t) : {:.1} % (indépendant ⇒ {:.2} %) — \
             noirs {FRAMES} frames d'affilée : {:.2} % (indépendant ⇒ {:.4} %)",
            100.0 * density,
            100.0 * still as f64 / total.max(1) as f64,
            100.0 * density,
            100.0 * persistent as f64 / masked as f64,
            100.0 * density.powi(FRAMES as i32)
        );
        always
    };
    let off_always = stats(&offs, "SANS ReSTIR");
    let on_always = stats(&ons, "AVEC ReSTIR");
    // La carte des noirs persistants (rouge = avec ReSTIR, vert = sans,
    // sur la vérité assombrie) : elle doit dessiner les zones granuleuses
    // des captures — mur derrière les piliers, bords de flaques.
    let mut map = image::RgbaImage::new(PW, PH);
    for (i, px) in map.pixels_mut().enumerate() {
        let t = (truth[i].min(1.0).powf(1.0 / 2.4) * 100.0) as u8;
        *px = image::Rgba([
            if on_always[i] { 255 } else { t },
            if off_always[i] { 255 } else { t },
            t,
            255,
        ]);
    }
    map.save(dir.join("restir-noir-map.png")).unwrap();
}

#[test]
#[ignore]
fn dump_restir_noir_dlss() {
    // La MÊME vue de spawn, mais À TRAVERS DLSS-RR : l'observation
    // d'Anthony est que le grain est là à l'ouverture (ReSTIR ON par
    // défaut) et que DLSS « répand » les points noirs en plaques. Le
    // signal brut est comparable avec/sans ReSTIR (dump_restir_noir) ;
    // si la sortie débruitée diverge, c'est la RÉPONSE DE DLSS au
    // caractère du bruit (collance 39 % contre 33 %) qui fait le grain.
    // `cargo test -p engine --test golden -- --ignored dump_restir_noir_dlss --nocapture`
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU DLSS");
    let spawn = glam::Vec3::from(engine::raytracer::CHARACTER_SPAWN);
    let base = Camera::default_orbit();
    let dir0 = (base.target - base.eye).normalize();
    let pitch = dir0.y.asin();
    let look = glam::Vec3::new(0.0, pitch.sin(), -pitch.cos());
    let head = spawn + glam::Vec3::new(0.0, 1.7, 0.0);
    let mut eye = head - look * 4.5;
    eye.y = eye.y.max(-0.85);
    let camera = Camera {
        eye,
        target: head,
        ..base
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    const PW: u32 = 1280;
    const PH: u32 = 720;
    let lin = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut render = |name: &str, restir: u32, warmup: u32, spatial: bool| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                restir_frames: restir,
                warmup_frames: warmup,
                restir_spatial: spatial,
                dlss: true,
                ..Default::default()
            },
        )
        .expect("rendu DLSS hors écran");
        image::RgbaImage::from_raw(PW, PH, pixels.clone())
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        pixels
            .chunks_exact(4)
            .map(|p| (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0)
            .collect()
    };
    let off_a = render("noir-dlss-off", 0, 60, false);
    let off_b = render("noir-dlss-off-next", 0, 61, false);
    let on_a = render("noir-dlss-on", 60, 0, false);
    let on_b = render("noir-dlss-on-next", 61, 0, false);
    let spa_a = render("noir-dlss-spa", 60, 0, true);
    let spa_b = render("noir-dlss-spa-next", 61, 0, true);
    let mask: Vec<bool> = off_a.iter().map(|&l| l > 0.01).collect();
    let masked = mask.iter().filter(|&&m| m).count().max(1);
    let hf = |v: &[f64]| {
        let mut sum = 0.0;
        let mut rel = 0.0;
        let mut count = 0usize;
        for y in 0..PH as usize {
            for x in 1..PW as usize {
                let i = y * PW as usize + x;
                if mask[i] && mask[i - 1] {
                    let d = (v[i] - v[i - 1]).abs();
                    sum += d;
                    rel += d / (0.5 * (v[i] + v[i - 1]) + 1e-3);
                    count += 1;
                }
            }
        }
        (sum / count.max(1) as f64, rel / count.max(1) as f64)
    };
    let (off_abs, off_rel) = hf(&off_a);
    let (on_abs, on_rel) = hf(&on_a);
    eprintln!(
        "SPAWN via DLSS-RR — GRAIN : absolu sans {:.5} avec {:.5} ({:.0} %) — \
         RELATIF sans {:.4} avec {:.4} ({:.0} %)",
        off_abs,
        on_abs,
        100.0 * on_abs / off_abs.max(1e-12),
        off_rel,
        on_rel,
        100.0 * on_rel / off_rel.max(1e-12)
    );
    let flicker = |a: &[f64], b: &[f64]| {
        a.iter()
            .zip(b.iter())
            .zip(mask.iter())
            .filter(|(_, &m)| m)
            .map(|((x, y), _)| (x - y).abs())
            .sum::<f64>()
            / masked as f64
    };
    eprintln!(
        "PAPILLOTEMENT : sans {:.5}, avec {:.5} ({:.0} %)",
        flicker(&off_a, &off_b),
        flicker(&on_a, &on_b),
        100.0 * flicker(&on_a, &on_b) / flicker(&off_a, &off_b).max(1e-12)
    );
    let (spa_abs, spa_rel) = hf(&spa_a);
    eprintln!(
        "AVEC ÉTAGE SPATIAL — GRAIN : absolu {:.5} ({:.0} % du sans-ReSTIR) — \
         RELATIF {:.4} ({:.0} %) — PAPILLOTEMENT {:.5} ({:.0} %)",
        spa_abs,
        100.0 * spa_abs / off_abs.max(1e-12),
        spa_rel,
        100.0 * spa_rel / off_rel.max(1e-12),
        flicker(&spa_a, &spa_b),
        100.0 * flicker(&spa_a, &spa_b) / flicker(&off_a, &off_b).max(1e-12)
    );
    // La CARTE DE CHALEUR du grain : le gradient local RELATIF à la
    // luminance (l'œil voit du contraste), lissé 7×7 — rouge = grain de
    // la sortie AVEC ReSTIR, vert = SANS. Rouge vif = spécifique à
    // ReSTIR ; jaune = présent dans les deux modes (autre chantier).
    // C'est l'instrument anti-dilution : une moyenne globale à 103 %
    // peut cacher une plaque locale à 300 %.
    let grain_map = |v: &[f64]| -> Vec<f64> {
        let (w, h) = (PW as usize, PH as usize);
        let mut g = vec![0.0f64; w * h];
        for y in 1..h {
            for x in 1..w {
                let i = y * w + x;
                let d = (v[i] - v[i - 1]).abs() + (v[i] - v[i - w]).abs();
                g[i] = d / (v[i] + 1e-3);
            }
        }
        let mut out = vec![0.0f64; w * h];
        for y in 3..h - 3 {
            for x in 3..w - 3 {
                let mut s = 0.0;
                for dy in 0..7 {
                    for dx in 0..7 {
                        s += g[(y + dy - 3) * w + (x + dx - 3)];
                    }
                }
                out[y * w + x] = s / 49.0;
            }
        }
        out
    };
    let g_on = grain_map(&on_a);
    let g_off = grain_map(&off_a);
    let mut heat = image::RgbaImage::new(PW, PH);
    for (i, px) in heat.pixels_mut().enumerate() {
        let scale = 255.0 / 0.4; // 0,4 de gradient relatif lissé = saturé
        *px = image::Rgba([
            (g_on[i] * scale).min(255.0) as u8,
            (g_off[i] * scale).min(255.0) as u8,
            0,
            255,
        ]);
    }
    heat.save(dir.join("noir-dlss-heat.png")).unwrap();
    // La même carte, étage spatial CONTRE temporel seul : rouge = le
    // spatial fait pire, vert = il améliore, jaune = égalité.
    let g_spa = grain_map(&spa_a);
    let mut heat2 = image::RgbaImage::new(PW, PH);
    for (i, px) in heat2.pixels_mut().enumerate() {
        let scale = 255.0 / 0.4;
        *px = image::Rgba([
            (g_spa[i] * scale).min(255.0) as u8,
            (g_on[i] * scale).min(255.0) as u8,
            0,
            255,
        ]);
    }
    heat2.save(dir.join("noir-dlss-heat-spa.png")).unwrap();
}

#[test]
#[ignore]
fn dump_restir_lamp_dlss() {
    // Le MUR AU RAS DE LA LAMPE, à travers DLSS-RR : la zone résiduelle
    // des captures d'Anthony après le kill-naissance — la face du pylône
    // au-dessus/dessous de sa plaque lumineuse, vue de près. A/B
    // ReSTIR + carte de chaleur, comme la sonde du spawn.
    // `cargo test -p engine --test golden -- --ignored dump_restir_lamp_dlss --nocapture`
    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU DLSS");
    let world = engine::world::World::new(
        engine::raytracer::BrickMaps::default(),
        &engine::displace::HeightMap::flat(),
    );
    let mut lamp = glam::Vec3::new(6.0, 0.5, 6.0);
    'chunks: for cz in 0..4 {
        for cx in 0..4 {
            let c = world.generate(cx, cz);
            if let Some(l) = c.lights.first() {
                lamp = glam::Vec3::from(l.corner)
                    + 0.5 * (glam::Vec3::from(l.edge1) + glam::Vec3::from(l.edge2));
                break 'chunks;
            }
        }
    }
    // De biais, à deux mètres, cadrant la face du pylône autour de la
    // plaque — le champ proche où d² et le cosinus varient d'un ordre
    // de grandeur à travers la surface de la lampe.
    let camera = Camera {
        eye: lamp + glam::Vec3::new(2.2, -0.1, 1.2),
        target: lamp + glam::Vec3::new(0.0, -0.4, 0.0),
        ..Camera::default_orbit()
    };
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    const PW: u32 = 1280;
    const PH: u32 = 720;
    let lin = |b: u8| -> f64 {
        let v = b as f64 / 255.0;
        if v <= 0.04045 {
            v / 12.92
        } else {
            ((v + 0.055) / 1.055).powf(2.4)
        }
    };
    let mut render = |name: &str, restir: u32, warmup: u32| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                restir_frames: restir,
                warmup_frames: warmup,
                dlss: true,
                ..Default::default()
            },
        )
        .expect("rendu DLSS hors écran");
        image::RgbaImage::from_raw(PW, PH, pixels.clone())
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        pixels
            .chunks_exact(4)
            .map(|p| (lin(p[0]) + lin(p[1]) + lin(p[2])) / 3.0)
            .collect()
    };
    let off_a = render("lamp-dlss-off", 0, 60);
    let on_a = render("lamp-dlss-on", 60, 0);
    let mask: Vec<bool> = off_a.iter().map(|&l| l > 0.01).collect();
    let hf = |v: &[f64]| {
        let mut sum = 0.0;
        let mut rel = 0.0;
        let mut count = 0usize;
        for y in 0..PH as usize {
            for x in 1..PW as usize {
                let i = y * PW as usize + x;
                if mask[i] && mask[i - 1] {
                    let d = (v[i] - v[i - 1]).abs();
                    sum += d;
                    rel += d / (0.5 * (v[i] + v[i - 1]) + 1e-3);
                    count += 1;
                }
            }
        }
        (sum / count.max(1) as f64, rel / count.max(1) as f64)
    };
    let (off_abs, off_rel) = hf(&off_a);
    let (on_abs, on_rel) = hf(&on_a);
    eprintln!(
        "MUR AU RAS DE LA LAMPE via DLSS-RR — GRAIN : absolu sans {:.5} avec {:.5} \
         ({:.0} %) — RELATIF sans {:.4} avec {:.4} ({:.0} %)",
        off_abs,
        on_abs,
        100.0 * on_abs / off_abs.max(1e-12),
        off_rel,
        on_rel,
        100.0 * on_rel / off_rel.max(1e-12)
    );
}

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
            &gpu, mode, 320, 180, &camera, TIME, 256,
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
