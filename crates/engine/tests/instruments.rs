//! Les INSTRUMENTS : des rendus hors écran qu'on lance à la main pour
//! MESURER (biais ReSTIR, autocorrélation, chronos par passe) ou pour
//! VOIR (captures de la démo, sondes DLSS). Tous #[ignore] : ils ne
//! gardent aucune référence et ne cassent jamais la suite.
//!
//!     cargo test -p engine --test instruments -- --ignored dump_bac
//!
//! Les tests de non-régression, eux, vivent dans golden.rs.

use std::path::PathBuf;

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::OffscreenMode;

// Le même cadre que les goldens : comparables d'un instrument à l'autre.
const WIDTH: u32 = 640;
const HEIGHT: u32 = 360;
const TIME: f32 = 0.8;
/// Écart par canal toléré avant de compter un pixel comme différent
/// (dump_hw_sw_pair compte comme les goldens).
const CHANNEL_TOLERANCE: u8 = 3;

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
    let render = |name: &str, restir: u32, warmup: u32, avg: u32, spatial: u32| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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
    let render = |name: &str, restir: u32, warmup: u32, drift: [f32; 3]| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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
    let shoot = |name: &str, cam: &Camera| {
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
    let shoot = |name: &str, cam: &Camera| {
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
    let shoot = |name: &str, cam: &Camera| {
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
                night: true,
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
                night: true,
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

/// Le TEST DE CHARGE de la forêt : les comptes (arbres semés, niveaux
/// de l'arbre — via les logs engine), la géométrie en vue ALBÉDO (la
/// nuit ne cache rien) depuis le sommet et depuis les plaines, et les
/// CHRONOS GPU par passe sur la vue qui embrasse tout.
/// `cargo test -p engine --test instruments -- --ignored dump_foret --nocapture`
#[test]
#[ignore]
fn dump_foret() {
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("engine=info"),
    )
    .try_init()
    .ok();
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let shoot = |name: &str,
                 cam: &Camera,
                 view: Option<engine::raytracer::DebugView>,
                 print_ms: bool| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            cam,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                debug_view: view,
                average_frames: if view.is_some() { 1 } else { 48 },
                print_pass_ms: print_ms,
                ..Default::default()
            },
        )
        .expect("rendu forêt");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    // Depuis le bord du plateau, plein cadre sur les plaines : la
    // forêt lointaine entière — presque tout en niveau 2.
    let sommet = Camera {
        eye: glam::Vec3::new(2.0, 4.0, 20.0),
        target: glam::Vec3::new(60.0, -22.0, 420.0),
        ..Camera::default_orbit()
    };
    // Au milieu des plaines : les arbres proches en plein, les autres
    // décimés — la mixité des niveaux dans une même vue.
    let plaines = Camera {
        eye: glam::Vec3::new(30.0, -23.0, 230.0),
        target: glam::Vec3::new(160.0, -26.0, 420.0),
        ..Camera::default_orbit()
    };
    shoot(
        "foret-sommet-albedo",
        &sommet,
        Some(engine::raytracer::DebugView::Albedo),
        false,
    );
    shoot(
        "foret-plaines-albedo",
        &plaines,
        Some(engine::raytracer::DebugView::Albedo),
        false,
    );
    // Le rendu éclairé + les chronos par passe : LA mesure de charge.
    shoot("foret-sommet", &sommet, None, true);
    // Les CHAÎNES lointaines de près : le patchwork clair/sombre des
    // grandes cellules de l'horizon (constat d'Anthony, 2026-08-23 —
    // « carrés blancs ») se juge ici, en éclairé ET en albédo.
    let chaines = Camera {
        eye: glam::Vec3::new(0.0, -10.0, 480.0),
        target: glam::Vec3::new(120.0, 30.0, 1100.0),
        ..Camera::default_orbit()
    };
    shoot(
        "chaines-albedo",
        &chaines,
        Some(engine::raytracer::DebugView::Albedo),
        false,
    );
    shoot("chaines", &chaines, None, true);
    // Le CONTRE-JOUR : caméra basse dans l'herbe du spawn, regard vers
    // le soleil (il vient de (0.45, 1, 0.25) — light_dir inversée). Les
    // brins et feuilles traversés doivent s'allumer en vert lumineux,
    // pas rester noirs — la translucidité de la lame mince.
    let contrejour = Camera {
        eye: glam::Vec3::new(2.0, -0.4, 2.0),
        target: glam::Vec3::new(2.0 + 9.0, -0.4 + 5.0, 2.0 + 5.0),
        ..Camera::default_orbit()
    };
    shoot("contrejour-herbe", &contrejour, None, false);
    // La DESCENTE du plateau : là où les niveaux L1/L2 montraient leurs
    // faces roche en carrés blancs (capture d'Anthony) — la roche par
    // pixel doit y faire un dégradé, et les jupes boucher les trous.
    let descente = Camera {
        eye: glam::Vec3::new(2.0, 1.0, 26.0),
        target: glam::Vec3::new(10.0, -12.0, 80.0),
        ..Camera::default_orbit()
    };
    shoot("descente", &descente, None, true);
    // Les FLAQUES : caméra au ras du plateau, regard rasant — les
    // miroirs d'eau doivent refléter le ciel.
    let flaques = Camera {
        eye: glam::Vec3::new(3.0, -0.2, 3.0),
        target: glam::Vec3::new(14.0, -1.8, 20.0),
        ..Camera::default_orbit()
    };
    shoot("flaques", &flaques, None, false);
    // Les FENTES aux jonctions (capture d'Anthony, 2026-08-23) : pente
    // raide de la descente vue de haut, à cheval sur les anneaux de LOD
    // (30/60 m de l'œil) et la couture chunks↔coquille (~48-60 m de
    // l'origine) — les jupes s'y montrent en traits noirs.
    let fentes = Camera {
        eye: glam::Vec3::new(-90.0, 25.0, 690.0),
        target: glam::Vec3::new(-125.0, 8.0, 720.0),
        ..Camera::default_orbit()
    };
    shoot("fentes", &fentes, None, false);
    // Le RELIEF CUIT du sol (displacement L0) : caméra au ras, lumière
    // rasante — les bosses de ±8 cm doivent se voir en silhouette et en
    // ombres, plus seulement en normal map.
    let relief_sol = Camera {
        eye: glam::Vec3::new(16.0, 0.2, 13.5),
        target: glam::Vec3::new(30.0, -1.6, 22.0),
        ..Camera::default_orbit()
    };
    shoot("relief-sol", &relief_sol, None, false);
    // La GRANDE PRAIRIE (anneaux 3-8) : l'œil au ras de la descente,
    // le tapis dense devant — ET son chrono (banc de charge d'Anthony).
    let prairie = Camera {
        eye: glam::Vec3::new(0.0, -1.0, 38.0),
        target: glam::Vec3::new(16.0, -10.0, 85.0),
        ..Camera::default_orbit()
    };
    shoot("prairie", &prairie, None, true);
    // Les PLAINES ouvertes (au-delà de la forêt) : le tapis d'herbe à
    // perte de vue, œil au ras.
    let prairie2 = Camera {
        eye: glam::Vec3::new(0.0, -24.0, 214.0),
        target: glam::Vec3::new(14.0, -26.5, 262.0),
        ..Camera::default_orbit()
    };
    shoot("prairie2", &prairie2, None, true);
    // La BANDE DE CHEVAUCHEMENT chunks/coquille (x ou z ∈ [48, 60]) :
    // en fil de fer, une seule densité de maillage doit couvrir chaque
    // zone — le patchwork gros/petits triangles (capture d'Anthony,
    // 2026-08-23) venait du double sol.
    let chevauche = Camera {
        eye: glam::Vec3::new(30.0, 30.0, 6.0),
        target: glam::Vec3::new(58.0, -12.0, 22.0),
        ..Camera::default_orbit()
    };
    shoot("chevauche", &chevauche, Some(engine::raytracer::DebugView::Wireframe), false);
    // VUE AÉRIENNE sur les anneaux de LOD : caméra à ~20 m au-dessus
    // des plaines, regard rasant — l'œil traverse les frontières
    // L0→L1 (30 m) et L1→L2 (60 m). C'est la géométrie exacte de la
    // capture d'Anthony (2026-08-24) : les FENTES RECTILIGNES des
    // coutures s'y voyaient en traits sombres. Après la couture par
    // langue commune : aucune ligne.
    let ringlod = Camera {
        eye: glam::Vec3::new(0.0, -4.0, 170.0),
        target: glam::Vec3::new(40.0, -29.0, 250.0),
        ..Camera::default_orbit()
    };
    shoot("ring-lod", &ringlod, None, false);
}

/// Sonde CPU : les pentes les plus raides du terrain dans une fenêtre
/// donnée, et l'effet du mipmap de relief (terrain_height_cell) sur
/// quelques points — pour pointer une caméra ou juger un lissage.
/// `cargo test -p engine --test instruments -- --ignored probe_plis --nocapture`
#[test]
#[ignore]
fn probe_plis() {
    use engine::world::terrain_height;
    let normal = |x: f32, z: f32| -> glam::Vec3 {
        let e = 1.0;
        let dx = terrain_height(x + e, z) - terrain_height(x - e, z);
        let dz = terrain_height(x, z + e) - terrain_height(x, z - e);
        glam::Vec3::new(-dx, 2.0 * e, -dz).normalize()
    };
    let mut folds: Vec<(f32, f32, f32, f32)> = Vec::new();
    let mut x = -400.0f32;
    while x < 400.0 {
        let mut z = 420.0f32;
        while z < 900.0 {
            let ny = normal(x, z).y;
            folds.push((ny, x, z, terrain_height(x, z)));
            z += 8.0;
        }
        x += 8.0;
    }
    folds.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    for (ny, x, z, h) in folds.iter().take(16) {
        println!("pente ny={ny:.3} à ({x:.0}, {:.1}, {z:.0})", h - 1.0);
    }
    for (x, z) in [(0.0f32, 900.0f32), (120.0, 1000.0), (-120.0, 716.0), (350.0, 880.0)] {
        println!(
            "h({x},{z}) plein={:.2} cell2={:.2} cell8={:.2} cell48={:.2}",
            engine::world::terrain_height_cell(x, z, 0.0),
            engine::world::terrain_height_cell(x, z, 2.0),
            engine::world::terrain_height_cell(x, z, 8.0),
            engine::world::terrain_height_cell(x, z, 48.0),
        );
    }
}

/// LA SCÈNE INVITÉE : le Bistro posé dans sa clairière — une vue
/// d'ensemble, une vue de rue, et les chronos GPU. Charge ~2 min
/// (1,75 M de triangles + 140 images), résidence pleine.
/// `cargo test -p engine --test instruments -- --ignored dump_bistro --nocapture`
#[test]
#[ignore]
fn dump_bistro() {
    std::env::set_var("RAYON_SCENE", "bistro");
    env_logger::Builder::from_env(
        env_logger::Env::default().default_filter_or("engine=info"),
    )
    .try_init()
    .ok();
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let sp = engine::world::SCENE_POS;
    let shoot = |name: &str, eye: [f32; 3], target: [f32; 3], print_ms: bool| {
        let view = name
            .ends_with("albedo")
            .then_some(engine::raytracer::DebugView::Albedo)
            .or_else(|| {
                name.ends_with("normales")
                    .then_some(engine::raytracer::DebugView::Normals)
            });
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &Camera {
                eye: glam::Vec3::from(eye),
                target: glam::Vec3::from(target),
                ..Camera::default_orbit()
            },
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                average_frames: if view.is_some() { 1 } else { 48 },
                debug_view: view,
                print_pass_ms: print_ms,
                ..Default::default()
            },
        )
        .expect("rendu bistro");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    // Vue d'ensemble depuis le sud, en surplomb léger.
    shoot(
        "bistro-vue",
        [sp[0], sp[1] + 18.0, sp[2] - 90.0],
        [sp[0], sp[1] + 2.0, sp[2]],
        false,
    );
    // L'origine LOCALE du Bistro est sur la rue : quatre azimuts à
    // hauteur d'homme pour trouver l'enfilade (et les chronos sur le
    // dernier).
    // Le PLAN : vue aérienne en albédo — on y lit la rue.
    shoot(
        "bistro-plan-albedo",
        [sp[0] + 3.0, sp[1] + 95.0, sp[2] + 13.0],
        [sp[0] + 3.0, sp[1], sp[2] + 12.9],
        false,
    );
    // L'ENFILADE de la rue, depuis la place vers le café — et les
    // chronos : LA vue Bistro.
    shoot(
        "bistro-rue",
        [sp[0] + 25.0, sp[1] + 2.0, sp[2] + 25.0],
        [sp[0] - 20.0, sp[1] + 4.0, sp[2] - 10.0],
        true,
    );
    // La PLACE aux tables, à hauteur d'homme.
    shoot(
        "bistro-place",
        [sp[0] + 48.0, sp[1] + 2.0, sp[2] + 34.0],
        [sp[0] + 5.0, sp[1] + 5.0, sp[2] + 5.0],
        false,
    );
    // L'INTÉRIEUR du café : la salle se lit dans le glTF à l'amas de
    // plafonniers bas (y≈2,5, intensité 164) — x∈[−13,−4], z∈[4,16] en
    // local. C'est la vue des LAMPES : sans elles, il y fait nuit noire
    // en plein jour (constat d'Anthony, 2026-08-23).
    shoot(
        "bistro-cafe",
        [sp[0] - 5.0, sp[1] + 1.6, sp[2] + 14.5],
        [sp[0] - 11.5, sp[1] + 2.2, sp[2] + 6.5],
        true,
    );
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
    let shoot = |name: &str, cam: &Camera| {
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
fn dump_nanite() {
    // La HIÉRARCHIE D'AMAS de la ruine, en situation : la rangée de
    // murs vue de sorte que chaque instance élise un barreau différent
    // (~23 à ~79 m → barreaux 2 à 5). Le rendu éclairé juge la
    // silhouette ; la vue AMAS (une couleur par tranche de 128) montre
    // la mixité des coupes — et, de près, les amas fins du barreau 0.
    // `cargo test -p engine --test instruments --release -- dump_nanite --ignored --nocapture --test-threads=1`
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    let shoot = |name: &str, cam: &Camera, view: Option<engine::raytracer::DebugView>| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            cam,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                debug_view: view,
                average_frames: if view.is_some() { 1 } else { 48 },
                ..Default::default()
            },
        )
        .expect("rendu nanite");
        image::RgbaImage::from_raw(WIDTH, HEIGHT, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
    };
    let rangee = Camera {
        eye: glam::Vec3::new(0.0, 4.0, 25.0),
        target: glam::Vec3::new(5.0, -1.0, -15.0),
        ..Camera::default_orbit()
    };
    shoot("nanite-rangee", &rangee, None);
    shoot(
        "nanite-rangee-amas",
        &rangee,
        Some(engine::raytracer::DebugView::Clusters),
    );
    // Le MÊME mur (l'historique, pied vers (3, -6,5)) à quatre reculs :
    // chaque cliché élit un barreau plus grossier — le juge, c'est que
    // la ruine reste une ruine à sa taille d'écran naturelle.
    for d in [15.0f32, 30.0, 60.0, 100.0] {
        let cam = Camera {
            eye: glam::Vec3::new(3.0, 3.0, -6.5 + d),
            target: glam::Vec3::new(3.0, 1.5, -6.5),
            ..Camera::default_orbit()
        };
        shoot(&format!("nanite-{}m", d as i32), &cam, None);
        shoot(
            &format!("nanite-{}m-amas", d as i32),
            &cam,
            Some(engine::raytracer::DebugView::Clusters),
        );
    }
    // Le mur historique de près : le barreau 0, ses amas de 128.
    shoot(
        "nanite-pres-amas",
        &Camera {
            eye: glam::Vec3::new(0.6, 1.2, 2.5),
            target: glam::Vec3::new(3.0, 1.0, -6.5),
            ..Camera::default_orbit()
        },
        Some(engine::raytracer::DebugView::Clusters),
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
    let render = |name: &str, warmup: u32, avg: u32, cache: bool| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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
    let clock = |cache: bool| -> f64 {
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
    let shoot = |cache: bool| -> Vec<u8> {
        engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH,
            HEIGHT,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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
                night: true,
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
    let render = |name: &str, restir: u32, warmup: u32, avg: u32| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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
    let render = |name: &str, restir: u32, warmup: u32, spatial: bool| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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
    let render = |name: &str, restir: u32, warmup: u32| -> Vec<f64> {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            PW,
            PH,
            &camera,
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                night: true,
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


/// SONDE CPU : la carte d'identité UV des variantes d'herbe. Les
/// variantes « nappe dense » (îlots à droite de l'atlas, u > ~0,7)
/// s'auto-ombrent en noir (cartons opaques aux rayons d'ombre qui se
/// croisent) — la prairie doit les écarter. Impression des bornes UV
/// et de l'aire moyenne des cartons par variante.
#[test]
#[ignore]
fn probe_herbe_variantes() {
    let vars = engine::mesh::load_gltf_variants(
        concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../assets/nature/grass/vlkhcbxia_tier_1.gltf"
        ),
        "_LOD2",
        1.0,
        0.0,
        0.0,
    )
    .expect("herbe");
    for (i, v) in vars.iter().enumerate() {
        let (mut u0, mut u1) = (f32::INFINITY, f32::NEG_INFINITY);
        let mut area = 0.0f64;
        for t in v {
            for uv in [t.uv0, t.uv1, t.uv2] {
                u0 = u0.min(uv[0]);
                u1 = u1.max(uv[0]);
            }
            let e1 = [t.v1[0] - t.v0[0], t.v1[1] - t.v0[1], t.v1[2] - t.v0[2]];
            let e2 = [t.v2[0] - t.v0[0], t.v2[1] - t.v0[1], t.v2[2] - t.v0[2]];
            let cx = e1[1] * e2[2] - e1[2] * e2[1];
            let cy = e1[2] * e2[0] - e1[0] * e2[2];
            let cz = e1[0] * e2[1] - e1[1] * e2[0];
            area += 0.5 * ((cx * cx + cy * cy + cz * cz) as f64).sqrt();
        }
        println!(
            "variante {i} : {} tris, u [{u0:.2}..{u1:.2}], aire {area:.2}",
            v.len()
        );
    }
}

/// SONDE CPU des COUTURES DE LOD : pour chaque paire de niveaux qui
/// peut se toucher, deux chunks voisins sont cuits et l'écart VERTICAL
/// entre leurs surfaces est mesuré le long de la frontière commune
/// (hauteur par triangle en projection XZ, jupes écartées par leur
/// normale couchée). C'est l'instrument des « fentes rectilignes » des
/// captures d'Anthony (2026-08-24) — et le verdict du remède : après
/// la couture par langue commune, tout doit tomber à ~0.
#[test]
#[ignore]
fn probe_coutures_lod() {
    use engine::world::{terrain_patch, CHUNK_SIZE};
    let ground = Default::default();
    let cells_of = |lod: usize| [48usize, 12, 6][lod];
    // Des paires loin du spawn : le relief y travaille vraiment.
    let keys: [((i32, i32), (i32, i32)); 3] =
        [((10, 7), (11, 7)), ((-6, 14), (-5, 14)), ((3, 18), (4, 18))];
    // La hauteur de la surface en (x, z) : le triangle du dessus dont
    // la projection XZ contient le point (les jupes, verticales, ont
    // une normale de face couchée — écartées).
    let height_at = |tris: &[engine::raytracer::Triangle], x: f32, z: f32| -> Option<f32> {
        let mut best: Option<f32> = None;
        for t in tris {
            let (ax, az) = (t.v0[0], t.v0[2]);
            let (bx, bz) = (t.v1[0], t.v1[2]);
            let (cx, cz) = (t.v2[0], t.v2[2]);
            let den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
            if den.abs() < 1e-9 {
                continue; // jupe : projection dégénérée
            }
            let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / den;
            let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / den;
            let wc = 1.0 - wa - wb;
            let eps = -1e-5;
            if wa < eps || wb < eps || wc < eps {
                continue;
            }
            let y = wa * t.v0[1] + wb * t.v1[1] + wc * t.v2[1];
            best = Some(best.map_or(y, |b: f32| b.max(y)));
        }
        best
    };
    for (la, lb) in [(0usize, 0usize), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)] {
        let mut worst = 0.0f32;
        let mut sum = 0.0f64;
        let mut n = 0u32;
        for (ka, kb) in keys {
            let oa = glam::Vec3::new(
                ka.0 as f32 * CHUNK_SIZE,
                -1.0,
                ka.1 as f32 * CHUNK_SIZE,
            );
            let ob = glam::Vec3::new(
                kb.0 as f32 * CHUNK_SIZE,
                -1.0,
                kb.1 as f32 * CHUNK_SIZE,
            );
            let ta = terrain_patch(oa, CHUNK_SIZE, cells_of(la), ground, None);
            let tb = terrain_patch(ob, CHUNK_SIZE, cells_of(lb), ground, None);
            let xb = ob.x; // la frontière commune x = const
            for s in 0..=1200 {
                let z = oa.z + s as f32 * (CHUNK_SIZE / 1200.0);
                let (ha, hb) = (
                    height_at(&ta, xb - 1e-3, z),
                    height_at(&tb, xb + 1e-3, z),
                );
                if let (Some(ha), Some(hb)) = (ha, hb) {
                    let gap = (ha - hb).abs();
                    worst = worst.max(gap);
                    sum += gap as f64;
                    n += 1;
                }
            }
        }
        println!(
            "couture L{la}|L{lb} : max {:.4} m, moyen {:.4} m ({n} points)",
            worst,
            sum / n.max(1) as f64
        );
    }
}

/// La SONDE BISTRO (CPU pur, aucun GPU — le viewer peut tourner) :
/// cuit le DAG d'amas du Bistro et chiffre ce qui décide l'architecture
/// Nanite v3. Les deux plafonds durs : le custom index du TLAS encode
/// (base << 1) | 1 sur 24 bits — la somme des triangles de TOUS les
/// amas doit tenir sous 2^23 ; et les instances TLAS plafonnent à
/// 16384, prairie comprise (~9 000) — la coupe par œil ne doit pas en
/// réclamer des milliers. La taille d'amas est le levier : deux fois
/// plus gros = deux fois moins d'instances, même cumul de triangles.
#[test]
#[ignore]
fn dump_bistro_dag() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
    let path = format!("{root}bistro/bistro.gltf");
    if !std::path::Path::new(&path).exists() {
        eprintln!("bistro absent : {path}");
        return;
    }
    // La géométrie seule : les images sont comptées puis jetées (les
    // couches valent 0 → la soupe diffère de celle du viewer, ce cache
    // ne lui servira PAS — c'est une mesure, pas une cuisson de prod).
    let mut n_layers = 0u32;
    let mut add = |_img: image::RgbaImage| -> f32 {
        n_layers += 1;
        0.0
    };
    let t0 = std::time::Instant::now();
    let (tris, lights) =
        engine::mesh::load_gltf_scene(&path, &mut add).expect("scène illisible");
    println!(
        "chargement : {} triangles ({} o pièce), {} lampes, {} images, {:.1} s",
        tris.len(),
        std::mem::size_of::<engine::raytracer::Triangle>(),
        lights.len(),
        n_layers,
        t0.elapsed().as_secs_f32()
    );
    let mut lo = [f32::INFINITY; 3];
    let mut hi = [f32::NEG_INFINITY; 3];
    for t in &tris {
        for v in [t.v0, t.v1, t.v2] {
            for k in 0..3 {
                lo[k] = lo[k].min(v[k]);
                hi[k] = hi[k].max(v[k]);
            }
        }
    }
    println!(
        "boîte locale : [{:.1} {:.1} {:.1}] → [{:.1} {:.1} {:.1}]",
        lo[0], lo[1], lo[2], hi[0], hi[1], hi[2]
    );

    let size = 512usize;
    let cache = format!("{root}../target/dag-cache/bistro-{size}.dag");
    let t1 = std::time::Instant::now();
    let dag = engine::mesh::cluster_dag_cached(&tris, size, &cache);
    let cook = t1.elapsed().as_secs_f32();
    let total: usize = dag.clusters.iter().map(|c| c.tris.len()).sum();
    let leaves: usize = dag
        .clusters
        .iter()
        .filter(|c| c.info.own_error == 0.0)
        .map(|c| c.tris.len())
        .sum();
    let roots = dag
        .clusters
        .iter()
        .filter(|c| c.info.parent_error.is_infinite())
        .count();
    let err_max = dag
        .clusters
        .iter()
        .map(|c| c.info.own_error)
        .fold(0.0f32, f32::max);
    let cache_mo = std::fs::metadata(&cache).map(|m| m.len() >> 20).unwrap_or(0);
    println!(
        "DAG {size} : {} amas ({roots} racines), {total} tris cumulés \
         ({leaves} aux feuilles), err ≤ {err_max:.3} m, {cook:.0} s, cache {cache_mo} Mo",
        dag.clusters.len()
    );
    println!(
        "plafond custom index (2^23) : {total} / {} — {}",
        1usize << 23,
        if total < 1 << 23 { "ça tient" } else { "DÉPASSÉ" }
    );

    // La coupe par œil depuis des postes représentatifs, aux budgets
    // d'écran candidats. « dedans » = le pire cas instances.
    let cx = (lo[0] + hi[0]) * 0.5;
    let cz = (lo[2] + hi[2]) * 0.5;
    let ground = lo[1];
    let half = ((hi[0] - lo[0]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt() * 0.5;
    let eyes: [(&str, [f32; 3]); 4] = [
        ("dedans      ", [cx, ground + 1.7, cz]),
        ("au bord     ", [hi[0], ground + 1.7, hi[2]]),
        ("à 50 m      ", [cx + half + 50.0, ground + 8.0, cz]),
        ("à 150 m     ", [cx + half + 150.0, ground + 15.0, cz]),
    ];
    for (name, eye) in eyes {
        for budget in [0.002f32, 0.004] {
            let (mut n, mut nt) = (0usize, 0usize);
            for c in &dag.clusters {
                if engine::mesh::cluster_selected(&c.info, eye, budget) {
                    n += 1;
                    nt += c.tris.len();
                }
            }
            println!("œil {name} budget {budget:.3} : {n:6} amas, {nt:8} triangles");
        }
    }
}

/// La SONDE DU PACK D'ARBRES (CPU pur) : ce pack Sketchfab est un
/// « materialmerger » — 14 maillages qui sont des TRANCHES par
/// matériau, pas des arbres. mesh::split_tree_pack les retrouve par
/// composantes connexes (squelettes + feuilles rattachées au pied le
/// plus proche) ; la sonde vérifie le compte et mesure ce que chaque
/// arbre coûtera, avant qu'une ligne du monde n'en dépende.
#[test]
#[ignore]
fn dump_tree_pack() {
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
    let path = format!("{root}nature/tree_pack_v1_gltf/scene.gltf");
    if !std::path::Path::new(&path).exists() {
        eprintln!("pack absent : {path}");
        return;
    }
    let mut n_layers = 0u32;
    let mut add = |_img: image::RgbaImage| -> f32 {
        n_layers += 1;
        0.0
    };
    let t0 = std::time::Instant::now();
    let (tris, _lights) =
        engine::mesh::load_gltf_scene(&path, &mut add).expect("pack illisible");
    println!(
        "pack : {} triangles, {} images, {:.1} s",
        tris.len(),
        n_layers,
        t0.elapsed().as_secs_f32()
    );
    let t1 = std::time::Instant::now();
    let trees = engine::mesh::split_tree_pack(&tris, 300);
    println!(
        "{} arbres séparés en {:.1} s",
        trees.len(),
        t1.elapsed().as_secs_f32()
    );
    let mut total = 0usize;
    for (i, (tree, wood)) in trees.iter().enumerate() {
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for t in tree {
            for v in [t.v0, t.v1, t.v2] {
                for k in 0..3 {
                    lo[k] = lo[k].min(v[k]);
                    hi[k] = hi[k].max(v[k]);
                }
            }
        }
        total += tree.len();
        // Les niveaux qu'on servira : feuilles éclaircies par îlots
        // entiers, le bois intact (il porte la silhouette).
        let l1 = engine::mesh::thin_foliage(&tree[*wood..], 1, 2).len() + wood;
        let l2 = engine::mesh::thin_foliage(&tree[*wood..], 1, 4).len() + wood;
        println!(
            "  arbre {i:2} : {:6} tris ({:5} de bois), {:5.1} m de haut,              couronne {:4.1} × {:4.1} m, pied à y={:5.2} — niveaux {:6} / {:6} / {:6}",
            tree.len(),
            wood,
            hi[1] - lo[1],
            hi[0] - lo[0],
            hi[2] - lo[2],
            lo[1],
            tree.len(),
            l1,
            l2,
        );
    }
    println!("total {total} triangles (le pack en avait {})", tris.len());
}

/// LE BANC DE DISPLACEMENT : le cube de briques cuit par notre
/// algorithme actuel, vu de trois façons qui répondent chacune à une
/// question. De face : le relief se lit-il ? En RASANTE : la
/// silhouette est-elle dentelée (la preuve que le relief est
/// GÉOMÉTRIQUE et pas peint par la normal map) ? Sur l'arête : les
/// deux faces se raccordent-elles ?
/// Les chronos de la dernière vue disent ce que coûte le cube.
///
/// `cargo test -p engine --test instruments --release -- dump_displace
///  --ignored --nocapture --test-threads=1`
/// RAYON_DISPLACE_VPM / RAYON_DISPLACE_AMP règlent finesse et creux.
#[test]
#[ignore]
fn dump_displace() {
    std::env::set_var("RAYON_WORLD", "displace");
    std::env::set_var("RAYON_SCENE", "displace");
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("engine=info"))
        .try_init()
        .ok();
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    // Le village : posé à (0, −1, −14) — voir scene_instance. Sa place
    // est à l'origine locale, la rue court le long de X.
    let c = glam::Vec3::new(0.0, -1.0, -14.0);
    let shoot = |name: &str, eye: glam::Vec3, target: glam::Vec3, ms: bool| {
        let pixels = engine::offscreen::render_to_rgba_configured(
            &gpu,
            OffscreenMode::RayTraced,
            WIDTH * 2,
            HEIGHT * 2,
            &Camera {
                eye,
                target,
                ..Camera::default_orbit()
            },
            TIME,
            1,
            engine::offscreen::OffscreenConfig {
                average_frames: 48,
                print_pass_ms: ms,
                ..Default::default()
            },
        )
        .expect("rendu du banc");
        image::RgbaImage::from_raw(WIDTH * 2, HEIGHT * 2, pixels)
            .unwrap()
            .save(dir.join(format!("{name}.png")))
            .unwrap();
        println!("  {name}.png");
    };
    // 1. LA RUE, à hauteur d'homme : la charge telle qu'on la traverse.
    shoot(
        "displace-rue",
        c + glam::Vec3::new(0.0, 1.7, 16.0),
        c + glam::Vec3::new(0.0, 1.7, 0.0),
        true,
    );
    // 2. UN MUR de près : le relief doit se creuser franchement.
    shoot(
        "displace-face",
        c + glam::Vec3::new(-6.0, 1.5, -2.0),
        c + glam::Vec3::new(-6.0, 1.5, -4.0),
        false,
    );
    // 3. EN RASANTE le long d'une façade : la silhouette doit être
    // DENTELÉE. Une normal map laisse un bord droit — le juge de paix.
    shoot(
        "displace-rasante",
        c + glam::Vec3::new(-1.0, 1.5, -3.9),
        c + glam::Vec3::new(-12.0, 1.5, -3.9),
        false,
    );
    // 4. LE PIED d'un mur : il doit MORDRE dans le sol, pas se poser
    // dessus en montrant sa tranche.
    shoot(
        "displace-pied",
        c + glam::Vec3::new(-6.0, 0.6, -1.4),
        c + glam::Vec3::new(-6.0, 0.0, -4.0),
        false,
    );
    // 5. VUE D'ENSEMBLE en surplomb : le village entier.
    shoot(
        "displace-village",
        c + glam::Vec3::new(-16.0, 12.0, 20.0),
        c + glam::Vec3::new(0.0, 1.0, 0.0),
        true,
    );
}
