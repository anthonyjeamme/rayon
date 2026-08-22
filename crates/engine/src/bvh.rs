//! Le BVH (Bounding Volume Hierarchy) — l'accélérateur du raytracer.
//!
//! L'idée : ranger les triangles dans un arbre de boîtes emboîtées
//! (des AABB : boîtes alignées sur les axes, donc très rapides à tester).
//! Un rayon teste la boîte racine ; s'il la rate, TOUT son contenu est
//! éliminé d'un coup. S'il la touche, il descend dans les deux boîtes
//! filles, et ainsi de suite jusqu'aux feuilles, qui contiennent une
//! poignée de triangles chacune. Coût par rayon : O(log n) au lieu de O(n).
//!
//! Construction (ici, la version simple et robuste) :
//! - boîte du nœud = union des triangles qu'il couvre ;
//! - découpe : on trie les triangles selon l'axe le plus étalé et on
//!   coupe à la médiane — moitié à gauche, moitié à droite ;
//! - ≤ 4 triangles → feuille.
//! (La découpe « SAH », plus maligne, viendra si les mesures le réclament.)
//!
//! L'arbre est stocké À PLAT dans un tableau, prêt pour le GPU :
//! l'enfant gauche d'un nœud est TOUJOURS le nœud suivant (ordre de
//! parcours en profondeur), seul l'enfant droit a besoin d'un index.
//! Les triangles sont réordonnés pendant la construction pour que chaque
//! feuille pointe vers une plage contiguë.
//!
//! ── Pense-bête pour le futur BVH à deux étages (TLAS/BLAS) ──────────────
//! Les deux étages introduisent une classe de bugs nouvelle : les erreurs
//! de repère (rayon mal transformé, normale non renormalisée après
//! transformation, distance mesurée dans le mauvais espace). Ils produisent
//! des images PRESQUE justes — que l'œil ne rattrape pas. Le test qui les
//! attrape, à écrire en même temps que le TLAS : la même scène rendue deux
//! fois, une fois avec les objets « cuits » aux bonnes coordonnées monde,
//! une fois via des instances transformées — images identiques au pixel.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::raytracer::Triangle;

/// Au-delà, on découpe ; en dessous, on fait une feuille.
const LEAF_MAX_TRIANGLES: usize = 4;

/// Un nœud, tel que le shader le lit (32 octets).
/// Miroir exact du `struct BvhNode` de raytrace.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct BvhNode {
    pub aabb_min: [f32; 3],
    /// Feuille : index du premier triangle de sa plage.
    /// Nœud interne : index de l'enfant DROIT (le gauche est ce nœud + 1).
    pub left_or_first: u32,
    pub aabb_max: [f32; 3],
    /// 0 = nœud interne ; sinon, nombre de triangles de la feuille.
    pub count: u32,
}

/// Construit l'arbre SANS toucher aux triangles : il retourne les nœuds
/// et une table d'indices (`order`). Une feuille couvre la plage
/// `order[first..first+count]`, dont chaque entrée est l'index du triangle
/// dans le tableau d'origine.
///
/// Pourquoi cette indirection ? L'ordre des triangles reste STABLE d'une
/// frame à l'autre — indispensable pour les motion vectors : « où était CE
/// triangle à la frame précédente » n'a de sens que si l'index ne change pas.
pub fn build(triangles: &[Triangle]) -> (Vec<BvhNode>, Vec<u32>) {
    assert!(!triangles.is_empty(), "BVH d'une scène vide");
    let mut nodes = Vec::with_capacity(triangles.len() * 2);
    let mut order: Vec<u32> = (0..triangles.len() as u32).collect();
    build_iterative(triangles, &mut order, &mut nodes);
    (nodes, order)
}

/// Le « refit » : la géométrie a bougé, mais l'arbre garde sa STRUCTURE —
/// on regonfle seulement les boîtes autour des nouvelles positions.
/// O(n), très rapide : c'est ce qui rend les maillages animés possibles.
/// (Si la déformation devient trop forte, les boîtes se recouvrent de plus
/// en plus et la traversée se dégrade — le remède est un rebuild complet,
/// périodique. Pas nécessaire pour une ondulation bornée.)
///
/// L'astuce de l'ordre : l'arbre est stocké en profondeur d'abord, donc
/// les enfants ont TOUJOURS un index plus grand que leur parent. Parcourir
/// le tableau À L'ENVERS garantit que les boîtes des enfants sont à jour
/// quand on traite le parent.
pub fn refit(nodes: &mut [BvhNode], triangles: &[Triangle], order: &[u32]) {
    for i in (0..nodes.len()).rev() {
        if nodes[i].count > 0 {
            // Feuille : l'union de ses triangles.
            let first = nodes[i].left_or_first as usize;
            let count = nodes[i].count as usize;
            let mut bmin = Vec3::splat(f32::INFINITY);
            let mut bmax = Vec3::splat(f32::NEG_INFINITY);
            for &t_index in &order[first..first + count] {
                let t = &triangles[t_index as usize];
                for v in [t.v0, t.v1, t.v2] {
                    bmin = bmin.min(Vec3::from(v));
                    bmax = bmax.max(Vec3::from(v));
                }
            }
            nodes[i].aabb_min = bmin.to_array();
            nodes[i].aabb_max = bmax.to_array();
        } else {
            // Nœud interne : l'union de ses deux enfants (déjà à jour).
            let left = &nodes[i + 1];
            let right = &nodes[nodes[i].left_or_first as usize];
            let bmin = Vec3::from(left.aabb_min).min(Vec3::from(right.aabb_min));
            let bmax = Vec3::from(left.aabb_max).max(Vec3::from(right.aabb_max));
            nodes[i].aabb_min = bmin.to_array();
            nodes[i].aabb_max = bmax.to_array();
        }
    }
}

fn centroid(t: &Triangle) -> Vec3 {
    (Vec3::from(t.v0) + Vec3::from(t.v1) + Vec3::from(t.v2)) / 3.0
}

// La construction, en PILE EXPLICITE sur le tas : insensible à la
// profondeur quelle que soit la taille de scène — la récursion allait
// bien (coupe médiane, profondeur log n) mais une pile explicite ne
// laisse aucune porte à un débordement futur. L'ordre d'émission
// reproduit EXACTEMENT la récursion : nœud, puis tout le sous-arbre
// gauche (index + 1, implicite), puis le droit (index rétro-écrit chez
// le parent).
fn build_iterative(triangles: &[Triangle], order: &mut Vec<u32>, nodes: &mut Vec<BvhNode>) {
    // (début, longueur dans `order`, index du parent à rétro-écrire —
    // u32::MAX = racine ou enfant gauche, rien à écrire)
    let mut stack: Vec<(usize, usize, u32)> = vec![(0, order.len(), u32::MAX)];
    while let Some((start, len, patch)) = stack.pop() {
        let span = &mut order[start..start + len];
        // La boîte du nœud : l'union de tous ses triangles.
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for &t_index in span.iter() {
            let t = &triangles[t_index as usize];
            for v in [t.v0, t.v1, t.v2] {
                bmin = bmin.min(Vec3::from(v));
                bmax = bmax.max(Vec3::from(v));
            }
        }
        let index = nodes.len();
        nodes.push(BvhNode {
            aabb_min: bmin.to_array(),
            left_or_first: 0, // rempli plus bas (feuille) ou par l'enfant droit
            aabb_max: bmax.to_array(),
            count: 0,
        });
        if patch != u32::MAX {
            nodes[patch as usize].left_or_first = index as u32;
        }

        if len <= LEAF_MAX_TRIANGLES {
            nodes[index].left_or_first = start as u32;
            nodes[index].count = len as u32;
            continue;
        }

        // L'axe le plus étalé (mesuré sur les centres des triangles) :
        // couper là où la scène s'étend le plus sépare le mieux.
        let mut cmin = Vec3::splat(f32::INFINITY);
        let mut cmax = Vec3::splat(f32::NEG_INFINITY);
        for &t_index in span.iter() {
            let c = centroid(&triangles[t_index as usize]);
            cmin = cmin.min(c);
            cmax = cmax.max(c);
        }
        let extent = cmax - cmin;
        let axis = if extent.x >= extent.y && extent.x >= extent.z {
            0
        } else if extent.y >= extent.z {
            1
        } else {
            2
        };

        // Coupe à la médiane : `select_nth_unstable` partitionne sans
        // trier entièrement (O(n) au lieu de O(n log n)).
        let mid = len / 2;
        span.select_nth_unstable_by(mid, |&a, &b| {
            centroid(&triangles[a as usize])[axis]
                .total_cmp(&centroid(&triangles[b as usize])[axis])
        });
        // LIFO : le droit d'abord dans la pile, pour que le GAUCHE soit
        // dépilé — donc émis — en premier, juste après ce nœud.
        stack.push((start + mid, len - mid, index as u32));
        stack.push((start, mid, u32::MAX));
    }
}
