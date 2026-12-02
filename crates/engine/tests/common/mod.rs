//! L'outillage commun des tests de REPROJECTION (miroir, verre).
//!
//! Le débruiteur (DLSS Ray Reconstruction) recolle chaque pixel sur son
//! historique grâce à un guide de mouvement. Pour un reflet ou pour ce
//! qu'on voit à travers un verre, ce guide n'est pas le mouvement de la
//! surface : s'il ment, l'image nage dès que la caméra bouge. On le juge
//! comme DLSS s'en sert — deux caméras voisines A et B, scène figée ;
//! pour chaque pixel de B, le guide dit où ce contenu était dans A ; on
//! va l'y chercher et on compare.
//!
//! Les images comparées sont la vue de diagnostic « reflets-damier » (ce
//! que le pixel montre, peint d'un damier 3D : une couleur par cube de
//! 50 cm du monde) : déterministe, sans bruit, contrastée même sur le
//! sable. Le guide se lit dans la vue « reflets-brut ».

#![allow(dead_code)]

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba_configured, OffscreenConfig, OffscreenMode};
use engine::raytracer::DebugView;
use glam::Vec3;

pub const W: u32 = 640;
pub const H: u32 = 360;
pub const TIME: f32 = 0.8;
/// Les blocs de comparaison : 4×4 pixels moyennés, pour que le crénelage
/// des textures (une image sans anti-crénelage) ne compte pas.
const BLOCK: u32 = 4;
/// La marge autour d'un bloc qui doit être ENTIÈREMENT du reflet net : au
/// bord du miroir et autour d'un objet qui passe devant, le contenu est
/// réellement masqué d'une image à l'autre — aucun guide n'y peut rien.
const MARGIN: i32 = 24;

pub fn lin(b: u8) -> f32 {
    let v = b as f32 / 255.0;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// La couleur (octets sRGB) de `img` au point flottant (x, y), en
/// bilinéaire ; None hors de l'image.
pub fn sample(img: &[u8], x: f32, y: f32) -> Option<[f32; 3]> {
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
pub fn view(gpu: &GpuContext, cam: &Camera, view: DebugView, drift: Option<Vec3>) -> Vec<u8> {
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

pub struct Mesure {
    /// Écart moyen (niveaux sur 255) en allant chercher A là où le guide
    /// le dit.
    pub avec: f32,
    /// Écart moyen en restant sur place (pas de guide).
    pub sans: f32,
    /// Écart moyen avec le guide retourné, puis doublé : un guide juste
    /// doit battre les deux.
    pub inverse: f32,
    pub double: f32,
    /// Pixels de reflet net, et blocs réellement comparés.
    pub pixels: usize,
    pub blocs: usize,
}

pub fn reprojection(gpu: &GpuContext, cam_a: &Camera, a: &[u8], drift: Vec3, name: &str) -> Mesure {
    let mut cam_b = *cam_a;
    cam_b.eye += drift;
    cam_b.target += drift;
    let b = view(gpu, &cam_b, DebugView::SpecularContent, None);
    // (`a` : la même vue depuis cam_a, rendue une fois par l'appelant.)
    let guide = view(gpu, cam_a, DebugView::SpecularMotionRaw, Some(drift));

    let dir = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../target/golden-failures");
    std::fs::create_dir_all(&dir).unwrap();
    for (img, tag) in [(a, "a"), (&b[..], "b"), (&guide[..], "guide")] {
        image::RgbaImage::from_raw(W, H, img.to_vec())
            .unwrap()
            .save(dir.join(format!("{name}-{tag}.png")))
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


/// Imprime la mesure et rend le reproche s'il y en a un. `min_blocs` : la
/// part de l'image que la surface jugée doit couvrir.
pub fn verdict(what: &str, name: &str, m: &Mesure, min_blocs: usize) -> Option<String> {
    eprintln!(
        "{what} {name} : {} pixels suivis, {} blocs — écart avec le guide {:.2}/255,          sans {:.2}, guide retourné {:.2}, guide doublé {:.2}",
        m.pixels, m.blocs, m.avec, m.sans, m.inverse, m.double
    );
    assert!(
        m.blocs > min_blocs,
        "{what} {name} : pas assez dans le cadre ({} blocs comparés)",
        m.blocs
    );
    // Le mouvement doit se voir sans guide, sinon le test ne juge rien.
    assert!(
        m.sans > 1.0,
        "{what} {name} : l'image bouge trop peu pour juger ({:.2}/255 sans guide)",
        m.sans
    );
    // Avec le guide, on doit retomber sur la même image — au fond
    // incompressible près (feuillage, bords masqués : ~3/255). Un guide
    // juste bat nettement « pas de guide » et « guide doublé », et de loin
    // le guide retourné.
    if m.avec > m.sans * 0.7 || m.avec > m.double * 0.7 || m.avec > m.inverse * 0.5 {
        return Some(format!(
            "{what} {name} : le guide ne recolle pas l'image ({:.2}/255 avec, {:.2} sans,              {:.2} retourné, {:.2} doublé)",
            m.avec, m.sans, m.inverse, m.double
        ));
    }
    None
}
