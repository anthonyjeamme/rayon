//! Les ARBRES CALCULÉS : le générateur de pz2 (crate `flora`) fait pousser
//! un squelette depuis une poignée de nombres et l'habille — tubes d'écorce,
//! feuilles en cartons découpés. Plus aucun modèle d'arbre sur le disque :
//! un réglage `.ron` et deux images par espèce, dans `assets/flora`.
//!
//! Chaque réglage donne plusieurs ESPÈCES (une graine chacune : même
//! silhouette, autre ramure), et chaque espèce ses trois niveaux de détail —
//! le contrat de `Assets::tree_lods` (bois d'abord, puis le feuillage
//! éclairci par îlots entiers).

use super::scene::{Triangle, TREE_LODS};
use glam::Vec3;
use std::sync::Arc;

/// Les réglages plantés, avec le nombre de graines tirées pour chacun.
const PRESETS: [(&str, u32); 2] = [("chene.ron", 3), ("bouleau.ron", 3)];
/// Hors démo : UNE seule variété — le chêne, une graine — le temps de
/// travailler ses niveaux de détail (Anthony, 2026-12-02). La démo garde
/// ses six espèces : les références des tests les voient.
const WORK_PRESETS: [(&str, u32); 1] = [("chene.ron", 1)];

/// Une image du disque, décodée pour le générateur.
fn picture(path: &str) -> Option<flora::Picture> {
    match image::open(path) {
        Ok(img) => {
            let rgba = img.to_rgba8();
            let (width, height) = rgba.dimensions();
            Some(flora::Picture { rgba: rgba.into_raw(), width, height })
        }
        Err(err) => {
            log::warn!("arbres : {path} illisible ({err})");
            None
        }
    }
}

/// Pousse une image dans le tableau de textures commun ; rend sa couche + 1.
fn push_layer(layers: &mut Vec<Vec<u8>>, dim: u32, pic: &flora::Picture) -> f32 {
    let img = image::RgbaImage::from_raw(pic.width, pic.height, pic.rgba.clone())
        .expect("image RGBA cohérente");
    let resized = if img.dimensions() == (dim, dim) {
        img
    } else {
        image::imageops::resize(&img, dim, dim, image::imageops::FilterType::Triangle)
    };
    layers.push(resized.into_raw());
    layers.len() as f32
}

/// Les COURONNES PLEINES d'une espèce, pour la forêt lointaine (voir
/// raytracer::forest) : `[3 volumes + tronc, 1 volume]`, en espace
/// local (pied à l'origine, Y en haut).
pub(crate) type Crowns = [Vec<Triangle>; 2];

/// Les espèces calculées, `species × TREE_LODS` maillages — vide si les
/// réglages manquent — et leurs couronnes pleines (une par espèce).
pub(crate) fn procedural_trees(
    root: &str,
    texture_dim: u32,
    layers: &mut Vec<Vec<u8>>,
) -> (Vec<Vec<Triangle>>, Vec<Crowns>) {
    let dir = format!("{root}flora");
    // Les images se découpent UNE fois par fichier (le détourage du fond
    // magenta est la partie lente : ~1 s par feuille) et se partagent
    // entre les graines.
    let mut cache: Vec<(String, Arc<flora::Picture>, f32)> = Vec::new();
    let mut image_of = |file: &str, leaf: bool, layers: &mut Vec<Vec<u8>>| {
        if let Some((_, pic, layer)) = cache.iter().find(|(f, ..)| f == file) {
            return Some((pic.clone(), *layer));
        }
        let raw = picture(&format!("{dir}/{file}"))?;
        let pic = Arc::new(if leaf { flora::art::cut(&raw) } else { flora::art::tile(raw) });
        let layer = push_layer(layers, texture_dim, &pic);
        cache.push((file.to_string(), pic.clone(), layer));
        Some((pic, layer))
    };

    let started = std::time::Instant::now();
    let mut out = Vec::new();
    let mut crowns = Vec::new();
    let mut totals = [0usize; TREE_LODS];
    let presets: &[(&str, u32)] = if crate::world::world_kind() == crate::world::WorldKind::Demo {
        &PRESETS
    } else {
        &WORK_PRESETS
    };
    for &(file, seeds) in presets {
        let path = format!("{dir}/{file}");
        let tree = match std::fs::read_to_string(&path)
            .map_err(|e| e.to_string())
            .and_then(|text| flora::read_tree(&text).map_err(|e| e.to_string()))
        {
            Ok(tree) => tree,
            Err(err) => {
                log::warn!("arbres : {path} non lu ({err})");
                continue;
            }
        };
        let leaf = image_of(&tree.leaf_image, true, layers);
        let bark = image_of(&tree.bark_image, false, layers);
        let art = flora::Art {
            leaf: leaf.as_ref().map(|(p, _)| p.clone()),
            bark: bark.as_ref().map(|(p, _)| p.clone()),
            core: None,
        };
        let (leaf_layer, bark_layer) =
            (leaf.map_or(0.0, |(_, l)| l), bark.map_or(0.0, |(_, l)| l));
        for k in 0..seeds {
            let mut tree = tree.clone();
            tree.seed = tree.seed.wrapping_add(k * 7919);
            let (_, piece) = flora::build(&tree, flora::Show::default(), &art);
            let (wood, leaves) = triangles(&piece, bark_layer, leaf_layer);
            crowns.push(crown_meshes(
                &wood,
                &leaves,
                average_colour(art.leaf.as_deref(), true),
                average_colour(art.bark.as_deref(), false),
            ));
            // Les niveaux : le BOIS reste entier (il porte la silhouette et
            // la collision mesure le tronc sur le plus grossier), les
            // FEUILLES s'éclaircissent par îlots entiers.
            let mut lods = Vec::with_capacity(TREE_LODS);
            for (num, den) in [(1u32, 1u32), (1, 2), (1, 4)] {
                let mut l = wood.clone();
                if num == den {
                    l.extend_from_slice(&leaves);
                } else {
                    l.extend(crate::mesh::thin_foliage(&leaves, num, den));
                }
                lods.push(l);
            }
            for (i, mut l) in lods.into_iter().enumerate() {
                crate::mesh::cluster_reorder(&mut l);
                totals[i] += l.len();
                out.push(l);
            }
        }
    }
    log::info!(
        "arbres calculés : {} espèces × {TREE_LODS} niveaux, {} / {} / {} triangles, {:.0} ms",
        out.len() / TREE_LODS,
        totals[0],
        totals[1],
        totals[2],
        started.elapsed().as_secs_f64() * 1e3
    );
    (out, crowns)
}

/// La couleur MOYENNE d'une image (les pixels visibles seulement pour
/// une feuille détourée) — ce que la texture apporte, en moyenne, à la
/// teinte du triangle. Linéarisée : le shader travaille en linéaire.
fn average_colour(pic: Option<&flora::Picture>, cut: bool) -> [f32; 3] {
    let Some(pic) = pic else {
        return [1.0; 3];
    };
    let mut sum = [0.0f64; 3];
    let mut n = 0.0f64;
    for px in pic.rgba.chunks_exact(4) {
        if cut && px[3] < 128 {
            continue;
        }
        for c in 0..3 {
            sum[c] += (px[c] as f64 / 255.0).powf(2.2);
        }
        n += 1.0;
    }
    if n == 0.0 {
        return [1.0; 3];
    }
    sum.map(|v| (v / n) as f32)
}

/// Les couronnes pleines, tirées du feuillage de l'arbre : les feuilles
/// regroupées en BOUQUETS (k-moyennes sur leurs centres), chaque bouquet
/// remplacé par un volume opaque (octaèdre lissé, à l'étendue du
/// bouquet), teinté de la couleur moyenne des feuilles. Aucune découpe :
/// un rayon s'arrête au premier volume touché, et rien ne scintille.
/// Le tronc (une poutre à quatre faces) n'est gardé que pour la version
/// à trois volumes — au-delà de 1,5 km il ne fait plus un pixel.
fn crown_meshes(wood: &[Triangle], leaves: &[Triangle], leaf_tex: [f32; 3], bark_tex: [f32; 3]) -> Crowns {
    let centre = |t: &Triangle| (Vec3::from(t.v0) + Vec3::from(t.v1) + Vec3::from(t.v2)) / 3.0;
    let pts: Vec<Vec3> = leaves.iter().map(centre).collect();
    let mean_albedo = |tris: &[Triangle]| {
        let mut a = Vec3::ZERO;
        for t in tris {
            a += Vec3::from(t.albedo);
        }
        a / tris.len().max(1) as f32
    };
    let a = mean_albedo(leaves);
    // ×0,5 : une vraie couronne s'ombre elle-même (feuilles sur
    // feuilles) — le volume plein, éclairé comme une boule, sortait d'un
    // vert vif bien plus clair que les arbres détaillés (capture
    // 2026-12-02).
    let tint = [a.x * leaf_tex[0] * 0.5, a.y * leaf_tex[1] * 0.5, a.z * leaf_tex[2] * 0.5];
    let blobs = |k: usize| -> Vec<Triangle> {
        if pts.is_empty() {
            return Vec::new();
        }
        // k-moyennes, départ déterministe : des points étalés en hauteur.
        let mut sorted = pts.clone();
        sorted.sort_by(|a, b| a.y.total_cmp(&b.y));
        let mut c: Vec<Vec3> =
            (0..k).map(|i| sorted[(2 * i + 1) * sorted.len() / (2 * k)]).collect();
        let mut owner = vec![0usize; pts.len()];
        for _ in 0..12 {
            for (o, p) in owner.iter_mut().zip(&pts) {
                *o = (0..k)
                    .min_by(|&a, &b| p.distance_squared(c[a]).total_cmp(&p.distance_squared(c[b])))
                    .unwrap();
            }
            for (j, cj) in c.iter_mut().enumerate() {
                let (mut s, mut n) = (Vec3::ZERO, 0.0);
                for (o, p) in owner.iter().zip(&pts) {
                    if *o == j {
                        s += *p;
                        n += 1.0;
                    }
                }
                if n > 0.0 {
                    *cj = s / n;
                }
            }
        }
        let mut out = Vec::new();
        for (j, cj) in c.iter().enumerate() {
            // L'étendue du bouquet : l'écart-type par axe, ×1,7 — un
            // volume qui couvre l'essentiel des feuilles sans les déborder.
            let (mut var, mut n) = (Vec3::ZERO, 0.0);
            for (o, p) in owner.iter().zip(&pts) {
                if *o == j {
                    let d = *p - *cj;
                    var += d * d;
                    n += 1.0;
                }
            }
            if n < 1.0 {
                continue;
            }
            let v = (var / n).max(Vec3::splat(0.01));
            let half = Vec3::new(v.x.sqrt(), v.y.sqrt(), v.z.sqrt()) * 1.7;
            octahedron(*cj, half, tint, &mut out);
        }
        out
    };
    let mut near = blobs(3);
    // Le tronc : la poutre sous la couronne.
    if !wood.is_empty() && !pts.is_empty() {
        let top = pts.iter().map(|p| p.y).fold(f32::MAX, f32::min).max(1.0);
        let b = mean_albedo(wood);
        let bark = [b.x * bark_tex[0], b.y * bark_tex[1], b.z * bark_tex[2]];
        beam(-0.5, top, 0.25, bark, &mut near);
    }
    [near, blobs(1)]
}

/// Un octaèdre lissé (normales radiales : il s'éclaire comme une boule).
fn octahedron(c: Vec3, half: Vec3, albedo: [f32; 3], out: &mut Vec<Triangle>) {
    let p = |a: Vec3| c + a * half;
    let n = |a: Vec3| (a / half.max(Vec3::splat(1e-3))).normalize();
    for sx in [Vec3::X, Vec3::NEG_X] {
        for sy in [Vec3::Y, Vec3::NEG_Y] {
            for sz in [Vec3::Z, Vec3::NEG_Z] {
                // Sens direct vu de l'extérieur.
                let (a, b) = if sx.x * sy.y * sz.z > 0.0 { (sx, sy) } else { (sy, sx) };
                out.push(
                    Triangle::smooth(p(a), p(b), p(sz), n(a), n(b), n(sz), albedo, 0.03)
                        .with_roughness(0.9),
                );
            }
        }
    }
}

/// Une poutre verticale à quatre faces, de `y0` à `y1`, de demi-côté `r`.
fn beam(y0: f32, y1: f32, r: f32, albedo: [f32; 3], out: &mut Vec<Triangle>) {
    let c = [(-r, -r), (r, -r), (r, r), (-r, r)];
    for i in 0..4 {
        let (ax, az) = c[i];
        let (bx, bz) = c[(i + 1) % 4];
        let a0 = Vec3::new(ax, y0, az);
        let b0 = Vec3::new(bx, y0, bz);
        let a1 = Vec3::new(ax, y1, az);
        let b1 = Vec3::new(bx, y1, bz);
        let n = Vec3::new(ax + bx, 0.0, az + bz).normalize();
        out.push(Triangle::smooth(a0, b1, b0, n, n, n, albedo, 0.03).with_roughness(0.9));
        out.push(Triangle::smooth(a0, a1, b1, n, n, n, albedo, 0.03).with_roughness(0.9));
    }
}


/// Le maillage du générateur en triangles du raytracer : redressé de Z-up
/// en Y-up, l'écorce d'un côté, le feuillage (en été : sur l'arbre et au
/// pied) de l'autre. Les feuilles qui tombent et les épingles de
/// diagnostic sont laissées.
fn triangles(piece: &flora::Piece, bark_layer: f32, leaf_layer: f32) -> (Vec<Triangle>, Vec<Triangle>) {
    let up = |p: [f32; 3]| Vec3::new(p[0], p[2], -p[1]);
    let mut wood = Vec::new();
    let mut leaves = Vec::new();
    for (k, part) in piece.parts.iter().enumerate() {
        let is_leaf = matches!(k, flora::mesh::GREEN | flora::mesh::SERE | flora::mesh::CARPET);
        if k != flora::mesh::BARK && !is_leaf {
            continue;
        }
        let albedo = [part.colour[0], part.colour[1], part.colour[2]];
        for tri in part.indices.chunks_exact(3) {
            let [a, b, c] = [0, 1, 2].map(|i| piece.vertices[tri[i] as usize]);
            let mut t = Triangle::smooth(
                up(a.position),
                up(b.position),
                up(c.position),
                up(a.normal).normalize_or_zero(),
                up(b.normal).normalize_or_zero(),
                up(c.normal).normalize_or_zero(),
                albedo,
                0.03,
            )
            .with_uvs(a.uv, b.uv, c.uv)
            .with_roughness(part.rough);
            if is_leaf {
                t.textured = leaf_layer;
                // 2.0 = FEUILLAGE : découpé pour les rayons qui regardent,
                // opaque aux rayons d'ombre, translucide à contre-jour.
                t.alpha_mask = 2.0;
                leaves.push(t);
            } else {
                t.textured = bark_layer;
                wood.push(t);
            }
        }
    }
    (wood, leaves)
}
