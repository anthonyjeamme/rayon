//! La FORÊT de Gap : un semis à part, indépendant des chunks, qui couvre
//! toute la carte.
//!
//! Chaque case de 9 m porte au plus un arbre, déduit de ses seules
//! coordonnées (même case, même arbre — au bit près, comme le monde) :
//! il pousse si le MASQUE DE FORÊT de la carte (assets/gap, tiré
//! d'OpenStreetMap) le dit — avec une lisière tirée au sort là où le
//! masque est flou — et si la pente le permet.
//!
//! Trois distances, calées sur les coquilles de l'horizon (module
//! horizon) :
//! - dans la PREMIÈRE coquille (le carré de ±384 m autour du joueur),
//!   chaque arbre est une instance, avec ses niveaux habituels (complet,
//!   feuillage éclairci) ;
//! - dans la DEUXIÈME (jusqu'à ~1,5 km), un arbre sur deux, en COURONNE
//!   PLEINE (trois volumes opaques + tronc, voir trees::Crowns), fondu
//!   dans le maillage de la tuile d'horizon qui le porte ;
//! - dans la TROISIÈME (jusqu'à ~3 km), un sur huit, en un seul volume,
//!   plus grand pour garder la couverture.
//! Au-delà, le relief est nu.

use std::sync::OnceLock;

use glam::{Mat3, Mat4, Vec3};

use super::trees::Crowns;
use super::Triangle;
use crate::world::{hash, hashf, terrain_height, terrain_height_cell};

/// Côté de la case de semis : au plus un arbre par case.
const CELL: f32 = 9.0;

/// Ce que la forêt sait de ses arbres : le nombre d'espèces (pour les
/// instances proches) et leurs couronnes pleines (pour les lointains).
pub(crate) struct Forest {
    pub(crate) species: usize,
    pub(crate) crowns: Vec<Crowns>,
}

/// Le masque de forêt de Gap (0..1 par pixel), chargé une fois. Absent :
/// pas de forêt, et on le dit.
fn mask() -> Option<&'static [u8]> {
    static MASK: OnceLock<Option<Vec<u8>>> = OnceLock::new();
    MASK.get_or_init(|| {
        let path = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/gap/mask_forest.png");
        match image::open(path) {
            Ok(img) => {
                let l = img.to_luma8();
                let n = crate::world::GAP_MAP_SIZE as u32;
                if l.dimensions() != (n, n) {
                    log::warn!("forêt : {path} n'a pas la taille de la carte");
                    return None;
                }
                Some(l.into_raw())
            }
            Err(e) => {
                log::warn!("forêt : {path} illisible ({e}) — pas d'arbres");
                None
            }
        }
    })
    .as_deref()
}

/// La densité de forêt (0..1) sous ce point, interpolée entre pixels.
fn density(x: f32, z: f32) -> f32 {
    let Some(m) = mask() else { return 0.0 };
    let n = crate::world::GAP_MAP_SIZE as i32;
    let [px, py] = crate::world::gap_pixel(x, z);
    let (fx, fy) = (px.floor(), py.floor());
    let (i, j) = (fx as i32, fy as i32);
    if i < 0 || j < 0 || i + 1 >= n || j + 1 >= n {
        return 0.0; // hors carte : pas de forêt
    }
    let at = |i: i32, j: i32| m[j as usize * n as usize + i as usize] as f32 / 255.0;
    let (tx, ty) = (px - fx, py - fy);
    let top = at(i, j) + (at(i + 1, j) - at(i, j)) * tx;
    let bot = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * tx;
    top + (bot - top) * ty
}

/// L'arbre de la case (i, j), s'il y en a un : (pied x, pied z, cap,
/// échelle).
fn tree_at(i: i32, j: i32) -> Option<(f32, f32, f32, f32)> {
    let x = (i as f32 + 0.15 + 0.7 * hashf(i, j, 971)) * CELL;
    let z = (j as f32 + 0.15 + 0.7 * hashf(i, j, 972)) * CELL;
    // La lisière : là où le masque est entre deux, un arbre sur
    // « densité » — la forêt s'éclaircit au lieu de s'arrêter net.
    if hashf(i, j, 973) >= density(x, z) {
        return None;
    }
    // La vitrine du spawn reste dégagée.
    if x.abs().max(z.abs()) < 25.0 || crate::world::hall_clearing(x, z) {
        return None;
    }
    // Ni falaises ni éboulis : la pente au pied.
    let e = 1.5;
    let gx = (terrain_height(x + e, z) - terrain_height(x - e, z)) / (2.0 * e);
    let gz = (terrain_height(x, z + e) - terrain_height(x, z - e)) / (2.0 * e);
    if (gx * gx + gz * gz).sqrt() > 0.7 {
        return None;
    }
    let yaw = hashf(i, j, 975) * std::f32::consts::TAU;
    let scale = 0.85 + hashf(i, j, 974) * 0.3;
    Some((x, z, yaw, scale))
}

/// Les cases dont le pied peut tomber dans [x0, x1) × [z0, z1).
fn cells(rect: [f32; 4]) -> impl Iterator<Item = (i32, i32)> {
    let (i0, i1) = ((rect[0] / CELL).floor() as i32, (rect[2] / CELL).ceil() as i32);
    let (j0, j1) = ((rect[1] / CELL).floor() as i32, (rect[3] / CELL).ceil() as i32);
    (j0..j1).flat_map(move |j| (i0..i1).map(move |i| (i, j)))
}

fn inside(rect: [f32; 4], x: f32, z: f32) -> bool {
    x >= rect[0] && x < rect[2] && z >= rect[1] && z < rect[3]
}

impl Forest {
    /// Les arbres PROCHES (la première coquille) : une instance chacun,
    /// (espèce, pose) — comme ceux que plantaient les chunks.
    pub(crate) fn near_trees(&self, rect: [f32; 4]) -> Vec<(u32, Mat4)> {
        let mut out = Vec::new();
        if self.species == 0 {
            return out;
        }
        for (i, j) in cells(rect) {
            let Some((x, z, yaw, scale)) = tree_at(i, j) else { continue };
            if !inside(rect, x, z) {
                continue;
            }
            let sp = (hash(i, j, 976) as usize % self.species) as u32;
            // Enfoncé de 25 cm : sur une pente, le pied aval ne flotte pas.
            out.push((
                sp,
                Mat4::from_translation(Vec3::new(x, -1.25 + terrain_height(x, z), z))
                    * Mat4::from_rotation_y(yaw)
                    * Mat4::from_scale(Vec3::splat(scale)),
            ));
        }
        out
    }

    /// Les couronnes pleines d'une tuile d'horizon de la coquille
    /// `level` (1 : un arbre sur deux, trois volumes ; 2 : un sur huit,
    /// un volume), en espace monde, posées sur le relief de la tuile
    /// (bande-limité à son pas `step`).
    pub(crate) fn crowns_in_tile(&self, level: u8, rect: [f32; 4], step: f32) -> Vec<Triangle> {
        let mut out = Vec::new();
        if self.crowns.is_empty() || !(1..=2).contains(&level) {
            return out;
        }
        // (garde un sur `keep`, grossi de `grow` pour garder la
        // couverture, version de couronne, enfoncement)
        let (keep, grow, version, sink) = if level == 1 {
            (2u32, 1.25f32, 0usize, 0.5f32)
        } else {
            (8, 1.9, 1, 2.0)
        };
        for (i, j) in cells(rect) {
            if hash(i, j, 977) % keep != 0 {
                continue;
            }
            let Some((x, z, yaw, scale)) = tree_at(i, j) else { continue };
            if !inside(rect, x, z) {
                continue;
            }
            let sp = hash(i, j, 976) as usize % self.crowns.len();
            let s = scale * grow;
            let y = -1.0 + terrain_height_cell(x, z, step) - sink * s;
            let rot = Mat3::from_rotation_y(yaw);
            let pos = Vec3::new(x, y, z);
            for t in &self.crowns[sp][version] {
                let mut w = *t;
                let p = |v: [f32; 3]| (pos + rot * (Vec3::from(v) * s)).to_array();
                let n = |v: [f32; 3]| (rot * Vec3::from(v)).to_array();
                w.v0 = p(t.v0);
                w.v1 = p(t.v1);
                w.v2 = p(t.v2);
                w.n0 = n(t.n0);
                w.n1 = n(t.n1);
                w.n2 = n(t.n2);
                out.push(w);
            }
        }
        out
    }
}
