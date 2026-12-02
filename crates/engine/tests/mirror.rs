//! Le MIROIR, jugé comme DLSS le juge : par reprojection.
//!
//! Le débruiteur (DLSS Ray Reconstruction) recolle chaque pixel de reflet
//! sur son historique grâce au guide « mouvement du reflet ». Si ce guide
//! ment, il mélange le reflet avec un AUTRE endroit de l'image d'avant :
//! le reflet nage dès que la caméra bouge. Aucun test d'image fixe ne le
//! voit — il faut deux images et le guide entre les deux.
//!
//! Le test : deux caméras voisines A et B devant le grand miroir de la
//! vitrine, scène figée. Pour chaque pixel de reflet net de B, le guide
//! dit où ce contenu était dans A ; on va l'y chercher et on compare à B.
//! Un guide juste retrouve la même chose ; un guide faux tombe à côté,
//! sur un autre arbre ou un autre pylône.
//!
//! Les images comparées sont la vue de diagnostic « reflets-damier » :
//! ce que le miroir montre, peint d'un damier 3D (une couleur par cube de
//! 50 cm du monde). Déterministe, sans bruit de Monte-Carlo, contrastée
//! même sur le sable — l'écart mesuré vient du guide, plus un fond
//! incompressible : le feuillage (des feuilles plus fines qu'un pixel) et
//! les bords des objets reflétés, qui se masquent l'un l'autre d'une
//! image à la suivante. Le guide se lit dans la vue « reflets-brut ».
//!
//! Ce fichier est un binaire de test À PART parce qu'il pose RAYON_WORLD :
//! le miroir vit dans le terrain nu, les autres tests dans la démo.

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba_configured, OffscreenConfig, OffscreenMode};
use engine::raytracer::DebugView;
use glam::Vec3;

const W: u32 = 640;
const H: u32 = 360;
const TIME: f32 = 0.8;
/// Les blocs de comparaison : 4×4 pixels moyennés, pour que le crénelage
/// des textures (une image sans anti-crénelage) ne compte pas.
const BLOCK: u32 = 4;
/// La marge autour d'un bloc qui doit être ENTIÈREMENT du reflet net : au
/// bord du miroir et autour d'un objet qui passe devant, le contenu est
/// réellement masqué d'une image à l'autre — aucun guide n'y peut rien.
const MARGIN: i32 = 24;

fn lin(b: u8) -> f32 {
    let v = b as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// La couleur (octets sRGB) de `img` au point flottant (x, y), en
/// bilinéaire ; None hors de l'image.
fn sample(img: &[u8], x: f32, y: f32) -> Option<[f32; 3]> {
    // Les centres de pixel sont à +0,5.
    let (fx, fy) = (x - 0.5, y - 0.5);
    if fx < 0.0 || fy < 0.0 || fx > (W - 1) as f32 || fy > (H - 1) as f32 {
        return None;
    }
    let (x0, y0) = (fx.floor() as u32, fy.floor() as u32);
    let (x1, y1) = ((x0 + 1).min(W - 1), (y0 + 1).min(H - 1));
    let (tx, ty) = (fx - x0 as f32, fy - y0 as f32);
    let px = |x: u32, y: u32, c: usize| img[((y * W + x) * 4) as usize + c] as f32;
    let mut out = [0.0; 3];
    for (c, o) in out.iter_mut().enumerate() {
        let top = px(x0, y0, c) * (1.0 - tx) + px(x1, y0, c) * tx;
        let bot = px(x0, y1, c) * (1.0 - tx) + px(x1, y1, c) * tx;
        *o = top * (1.0 - ty) + bot * ty;
    }
    Some(out)
}

/// Une vue de diagnostic depuis `cam`. Avec `drift`, une frame de chauffe
/// est rendue en `cam` puis la frame mesurée en `cam + drift` : la « frame
/// précédente » du moteur est alors `cam`.
fn view(gpu: &GpuContext, cam: &Camera, view: DebugView, drift: Option<Vec3>) -> Vec<u8> {
    render_to_rgba_configured(
        gpu,
        OffscreenMode::RayTraced,
        W,
        H,
        cam,
        TIME,
        1,
        OffscreenConfig {
            debug_view: Some(view),
            warmup_frames: if drift.is_some() { 2 } else { 0 },
            drift: drift.unwrap_or(Vec3::ZERO).to_array(),
            ..Default::default()
        },
    )
    .expect("rendu de la vue de diagnostic")
}

struct Mesure {
    /// Écart moyen (niveaux sur 255) en allant chercher A là où le guide
    /// le dit.
    avec: f32,
    /// Écart moyen en restant sur place (pas de guide).
    sans: f32,
    /// Écart moyen avec le guide retourné, puis doublé : un guide juste
    /// doit battre les deux.
    inverse: f32,
    double: f32,
    /// Pixels de reflet net, et blocs réellement comparés.
    pixels: usize,
    blocs: usize,
}

fn reprojection(gpu: &GpuContext, cam_a: &Camera, a: &[u8], drift: Vec3, name: &str) -> Mesure {
    let mut cam_b = *cam_a;
    cam_b.eye += drift;
    cam_b.target += drift;
    let b = view(gpu, &cam_b, DebugView::SpecularContent, None);
    let guide = view(gpu, cam_a, DebugView::SpecularMotionRaw, Some(drift));

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    for (img, tag) in [(a, "a"), (&b[..], "b"), (&guide[..], "guide")] {
        image::RgbaImage::from_raw(W, H, img.to_vec())
            .unwrap()
            .save(dir.join(format!("miroir-{name}-{tag}.png")))
            .unwrap();
    }

    // Le masque du reflet net (bleu du guide) et sa table de sommes, pour
    // demander « tout le voisinage est-il du reflet ? » en temps constant.
    let net = |x: u32, y: u32| guide[((y * W + x) * 4) as usize + 2] >= 128;
    let stride = (W + 1) as usize;
    let mut table = vec![0u32; stride * (H + 1) as usize];
    let mut pixels = 0usize;
    for y in 0..H {
        for x in 0..W {
            let v = net(x, y) as u32;
            pixels += v as usize;
            let i = (y as usize + 1) * stride + x as usize + 1;
            table[i] = v + table[i - 1] + table[i - stride] - table[i - stride - 1];
        }
    }
    let all_net = |x0: i32, y0: i32, x1: i32, y1: i32| -> bool {
        if x0 < 0 || y0 < 0 || x1 > W as i32 || y1 > H as i32 {
            return false;
        }
        let at = |x: i32, y: i32| table[y as usize * stride + x as usize];
        at(x1, y1) + at(x0, y0) - at(x1, y0) - at(x0, y1) == ((x1 - x0) * (y1 - y0)) as u32
    };

    // Quatre hypothèses de guide : le vrai (×1), aucun (×0), retourné
    // (×−1), doublé (×2).
    const SCALES: [f32; 4] = [1.0, 0.0, -1.0, 2.0];
    let mut err = [0.0f64; 4];
    let mut blocs = 0usize;
    let mut saturated = 0usize;
    for by in 0..H / BLOCK {
        'bloc: for bx in 0..W / BLOCK {
            let (x0, y0) = ((bx * BLOCK) as i32, (by * BLOCK) as i32);
            let b_end = BLOCK as i32;
            if !all_net(x0 - MARGIN, y0 - MARGIN, x0 + b_end + MARGIN, y0 + b_end + MARGIN) {
                continue;
            }
            let mut target = [0.0f64; 3];
            let mut found = [[0.0f64; 3]; 4];
            for y in by * BLOCK..(by + 1) * BLOCK {
                for x in bx * BLOCK..(bx + 1) * BLOCK {
                    let i = ((y * W + x) * 4) as usize;
                    // Le guide : (valeur linéaire − 0,5) × 64 pixels.
                    let mx = (lin(guide[i]) - 0.5) * 64.0;
                    let my = (lin(guide[i + 1]) - 0.5) * 64.0;
                    // Un guide en butée d'encodage (±32 pixels) ne dit
                    // plus rien ; les dérives sont choisies pour que ça
                    // n'arrive pas.
                    if mx.abs() > 31.0 || my.abs() > 31.0 {
                        saturated += 1;
                        continue 'bloc;
                    }
                    let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
                    for (k, s) in SCALES.iter().enumerate() {
                        let Some(p) = sample(a, cx + mx * s, cy + my * s) else {
                            continue 'bloc;
                        };
                        for c in 0..3 {
                            found[k][c] += p[c] as f64;
                        }
                    }
                    for c in 0..3 {
                        target[c] += b[i + c] as f64;
                    }
                }
            }
            let count = (BLOCK * BLOCK) as f64;
            for k in 0..4 {
                err[k] += (0..3).map(|c| (found[k][c] - target[c]).abs()).sum::<f64>()
                    / (3.0 * count);
            }
            blocs += 1;
        }
    }
    assert!(
        saturated == 0,
        "{name} : {saturated} blocs où le guide dépasse 31 pixels — pour 10 cm de caméra,          c'est un guide aberrant (ou une dérive de test trop grande)"
    );
    let d = blocs.max(1) as f64;
    Mesure {
        avec: (err[0] / d) as f32,
        sans: (err[1] / d) as f32,
        inverse: (err[2] / d) as f32,
        double: (err[3] / d) as f32,
        pixels,
        blocs,
    }
}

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
        let m = reprojection(&gpu, &camera, &image_a, drift, name);
        eprintln!(
            "MIROIR {name} : {} pixels de reflet net, {} blocs — écart avec le guide {:.2}/255, \
             sans {:.2}, guide retourné {:.2}, guide doublé {:.2}",
            m.pixels, m.blocs, m.avec, m.sans, m.inverse, m.double
        );
        // Le miroir doit couvrir une vraie part de l'image.
        assert!(
            m.blocs > 1000,
            "{name} : le miroir n'est pas assez dans le cadre ({} blocs comparés)",
            m.blocs
        );
        // Le mouvement doit se voir sans guide, sinon le test ne juge rien.
        assert!(
            m.sans > 1.0,
            "{name} : le reflet bouge trop peu pour juger ({:.2}/255 sans guide)",
            m.sans
        );
        // Avec le guide, on doit retomber sur la même image — au fond
        // incompressible près (feuillage, bords masqués : ~3/255 ici).
        // Un guide juste bat nettement « pas de guide » et « guide
        // doublé », et de loin le guide retourné. L'ancien calcul, qui
        // suivait l'objet au lieu de son image, faisait PIRE que pas de
        // guide du tout.
        if m.avec > m.sans * 0.7 || m.avec > m.double * 0.7 || m.avec > m.inverse * 0.5 {
            failures.push(format!(
                "{name} : le guide ne recolle pas le reflet ({:.2}/255 avec, {:.2} sans, \
                 {:.2} retourné, {:.2} doublé)",
                m.avec, m.sans, m.inverse, m.double
            ));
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
