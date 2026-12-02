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

/// Les espèces calculées, `species × TREE_LODS` maillages — vide si les
/// réglages manquent.
pub(crate) fn procedural_trees(
    root: &str,
    texture_dim: u32,
    layers: &mut Vec<Vec<u8>>,
) -> Vec<Vec<Triangle>> {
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
    let mut totals = [0usize; TREE_LODS];
    for (file, seeds) in PRESETS {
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
    out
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
