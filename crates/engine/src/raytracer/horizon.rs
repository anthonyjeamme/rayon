//! L'HORIZON : les coquilles de terrain lointain autour du carré de
//! chunks résident.
//!
//! Dans les mondes bornés (démo, terrain nu), c'est une clipmap
//! STATIQUE centrée sur l'origine, posée une fois. Dans GAP, la carte
//! fait 24 km et on la parcourt en entier : les coquilles SE
//! RECENTRENT sur le joueur. Chacune se cale sur la grille de tuiles de
//! la suivante (son bord extérieur tombe sur les sommets de la voisine,
//! voir terrain_patch_bordered), et sur le centre de la précédente :
//!
//! | coquille | tuile  | cellules | côté        | calée sur |
//! |----------|--------|----------|-------------|-----------|
//! | 1        | 48 m   | 2 m      | 16 tuiles   | 192 m     |
//! | 2        | 192 m  | 8 m      | 16 tuiles   | 768 m     |
//! | 3        | 768 m  | 48 m     | 8 tuiles    | 3072 m    |
//! | 4        | 3072 m | 192 m    | 8 tuiles    | 3072 m    |
//!
//! Le trou d'une coquille est le carré de la précédente — aligné sur
//! SES tuiles, puisque la précédente s'est calée dessus. Calage à
//! l'arrondi : le trou reste dedans tant que côté ≥ trou + pas de
//! calage (768 ≥ 144 + 192, 3072 ≥ 768 + 768, 6144 ≥ 3072 + 3072).
//! Au spawn, la disposition est exactement l'ancienne (±384, ±1536,
//! ±3072, ±12288).
//!
//! Une tuile se reconnaît à sa CLEF (coquille, position, bord extérieur
//! si elle le touche) : au recentrage, seules les tuiles nouvelles ou
//! dont le bord a bougé se recalculent — en arrière-plan.

use std::collections::HashSet;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

use glam::{Mat4, Vec3};

use super::forest::Forest;

use super::{BrickMaps, Triangle};

/// (coquille, tuile x, tuile z, bord extérieur en mètres si la tuile
/// le touche — son maillage en dépend).
pub(crate) type HorizonKey = (u8, i32, i32, Option<[i32; 4]>);

/// Une tuile à poser : de quoi la calculer, et sa clef.
#[derive(Clone)]
pub(crate) struct TileSpec {
    pub(crate) key: HorizonKey,
    pub(crate) origin: Vec3,
    pub(crate) size: f32,
    pub(crate) cells: usize,
    pub(crate) outer: Option<([f32; 4], f32)>,
}

/// Les coquilles de GAP : (taille de tuile, cellules, tuiles par côté).
const GAP_SHELLS: [(f32, usize, i32); 4] =
    [(48.0, 24, 16), (192.0, 24, 16), (768.0, 16, 8), (3072.0, 16, 8)];

/// L'horizon suit-il le joueur ? Gap seulement : la démo et ses tests
/// gardent leur clipmap fixe.
pub(crate) fn mobile() -> bool {
    crate::world::world_kind() == crate::world::WorldKind::Gap
}

/// La disposition de l'horizon pour un carré résident calé sur `tile`
/// (tuile de 48 m, voir world::shell_tile_of). Hors Gap, la tuile est
/// ignorée : la clipmap fixe d'origine.
pub(crate) fn layout(tile: (i32, i32)) -> Vec<TileSpec> {
    if !mobile() {
        return static_layout();
    }
    gap_layout(tile)
}

/// La disposition MOBILE, quel que soit le monde (les tests s'en
/// servent sur le relief de la démo : la géométrie ne dépend pas de la
/// carte).
fn gap_layout(tile: (i32, i32)) -> Vec<TileSpec> {
    let s = crate::world::SHELL_TILE;
    let mut center = ((tile.0 as f32 + 0.5) * s, (tile.1 as f32 + 0.5) * s);
    let mut hole: Option<[f32; 4]> = None;
    let mut out = Vec::new();
    for (k, &(t, cells, n)) in GAP_SHELLS.iter().enumerate() {
        let e = n as f32 * t;
        let next = GAP_SHELLS.get(k + 1);
        let snap = next.map_or(t, |s| s.0);
        let ox = ((center.0 - e / 2.0) / snap).round() * snap;
        let oz = ((center.1 - e / 2.0) / snap).round() * snap;
        let rect = [ox, oz, ox + e, oz + e];
        let outer = next.map(|&(ns, nc, _)| (rect, ns / nc as f32));
        for j in 0..n {
            for i in 0..n {
                let (x0, z0) = (ox + i as f32 * t, oz + j as f32 * t);
                if let Some(h) = hole {
                    if x0 >= h[0] - 0.1 && x0 + t <= h[2] + 0.1 && z0 >= h[1] - 0.1 && z0 + t <= h[3] + 0.1
                    {
                        continue; // la coquille plus fine est là
                    }
                }
                let touches = i == 0 || j == 0 || i == n - 1 || j == n - 1;
                let tile_outer = if touches { outer } else { None };
                out.push(TileSpec {
                    key: (
                        k as u8,
                        (x0 / t).round() as i32,
                        (z0 / t).round() as i32,
                        tile_outer.map(|(r, _)| r.map(|v| v as i32)),
                    ),
                    origin: Vec3::new(x0, -1.0, z0),
                    size: t,
                    cells,
                    outer: tile_outer,
                });
            }
        }
        hole = Some(rect);
        center = (ox + e / 2.0, oz + e / 2.0);
    }
    out
}

/// La clipmap FIXE des mondes bornés : trois coquilles centrées sur
/// l'origine (±384, ±1536, ±3072 m), la première sans trou — le carré
/// résident l'éclipse. Chaque bord extérieur se cale sur la suivante.
fn static_layout() -> Vec<TileSpec> {
    let shells: [(f32, usize, i32, i32); 3] = [
        (48.0, 24, 0, 8),  // ±384 m, cellules 2 m
        (192.0, 24, 2, 8), // 384→1536 m, cellules 8 m
        (768.0, 16, 2, 4), // 1536→3072 m, cellules 48 m
    ];
    let mut out = Vec::new();
    for (k, &(size, cells, hole, n)) in shells.iter().enumerate() {
        let r = n as f32 * size;
        let outer = shells.get(k + 1).map(|&(ns, nc, _, _)| ([-r, -r, r, r], ns / nc as f32));
        for tz in -n..n {
            for tx in -n..n {
                if hole > 0 && tx >= -hole && tx < hole && tz >= -hole && tz < hole {
                    continue;
                }
                let touches = tx == -n || tz == -n || tx == n - 1 || tz == n - 1;
                let tile_outer = if touches { outer } else { None };
                out.push(TileSpec {
                    key: (k as u8, tx, tz, tile_outer.map(|(r, _)| r.map(|v| v as i32))),
                    origin: Vec3::new(tx as f32 * size, -1.0, tz as f32 * size),
                    size,
                    cells,
                    outer: tile_outer,
                });
            }
        }
    }
    out
}

/// Le maillage d'une tuile : son relief, et — dans les deuxième et
/// troisième coquilles de Gap — les couronnes pleines de sa FORÊT
/// (voir forest), fondues dans le même maillage.
pub(crate) fn build_tile(spec: &TileSpec, ground: BrickMaps, forest: Option<&Forest>) -> Vec<Triangle> {
    let mut tris = crate::world::terrain_patch_bordered(
        spec.origin,
        spec.size,
        spec.cells,
        ground,
        None,
        spec.outer,
    );
    if let Some(f) = forest {
        let rect = tile_rect(spec);
        tris.extend(f.crowns_in_tile(spec.key.0, rect, spec.size / spec.cells as f32));
    }
    crate::mesh::cluster_reorder(&mut tris);
    tris
}

fn tile_rect(spec: &TileSpec) -> [f32; 4] {
    let (x, z) = (spec.origin.x, spec.origin.z);
    [x, z, x + spec.size, z + spec.size]
}

/// Le carré de la PREMIÈRE coquille de cette disposition : là où les
/// arbres sont des instances (forest::near_trees).
pub(crate) fn near_rect(specs: &[TileSpec]) -> [f32; 4] {
    let mut r = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for s in specs.iter().filter(|s| s.key.0 == 0) {
        let t = tile_rect(s);
        r = [r[0].min(t[0]), r[1].min(t[1]), r[2].max(t[2]), r[3].max(t[3])];
    }
    r
}

/// Calcule ces tuiles sur tous les cœurs.
pub(crate) fn build_many(
    specs: &[TileSpec],
    ground: BrickMaps,
    forest: Option<&Forest>,
) -> Vec<(HorizonKey, Vec<Triangle>)> {
    let next = AtomicUsize::new(0);
    let workers = std::thread::available_parallelism().map_or(4, |n| n.get()).max(1);
    let mut out: Vec<(HorizonKey, Vec<Triangle>)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let i = next.fetch_add(1, Ordering::Relaxed);
                        let Some(spec) = specs.get(i) else { break };
                        mine.push((i, spec.key, build_tile(spec, ground, forest)));
                    }
                    mine
                })
            })
            .collect();
        let mut all: Vec<(usize, HorizonKey, Vec<Triangle>)> =
            handles.into_iter().flat_map(|h| h.join().expect("tuile d'horizon")).collect();
        all.sort_by_key(|(i, _, _)| *i);
        all.into_iter().map(|(_, k, t)| (k, t)).collect()
    });
    out.shrink_to_fit();
    out
}

/// Ce qu'un recentrage a calculé : les tuiles qui manquaient, et les
/// arbres proches de la nouvelle première coquille.
pub(crate) struct HorizonBuilt {
    pub(crate) tiles: Vec<(HorizonKey, Vec<Triangle>)>,
    pub(crate) near_trees: Vec<(u32, Mat4)>,
}

/// Un recentrage en cours de calcul : la disposition visée et, une fois
/// fini, ce qu'il a produit.
pub(crate) struct HorizonJob {
    pub(crate) tile: (i32, i32),
    pub(crate) specs: Vec<TileSpec>,
    rx: mpsc::Receiver<HorizonBuilt>,
    pub(crate) built: Option<HorizonBuilt>,
}

impl HorizonJob {
    /// Lance le calcul des tuiles de `layout(tile)` absentes de `have`.
    pub(crate) fn spawn(
        tile: (i32, i32),
        have: &[HorizonKey],
        ground: BrickMaps,
        forest: Option<Arc<Forest>>,
    ) -> Self {
        let specs = layout(tile);
        let have: HashSet<HorizonKey> = have.iter().copied().collect();
        let missing: Vec<TileSpec> =
            specs.iter().filter(|s| !have.contains(&s.key)).cloned().collect();
        let (tx, rx) = mpsc::channel();
        let all = specs.clone();
        std::thread::spawn(move || {
            let start = std::time::Instant::now();
            let tiles = build_many(&missing, ground, forest.as_deref());
            let near_trees = forest
                .as_deref()
                .map(|f| f.near_trees(near_rect(&all)))
                .unwrap_or_default();
            log::info!(
                "horizon recentré : {} tuiles recalculées, {} arbres proches, en {:.0} ms",
                tiles.len(),
                near_trees.len(),
                start.elapsed().as_secs_f32() * 1000.0
            );
            let _ = tx.send(HorizonBuilt { tiles, near_trees });
        });
        HorizonJob { tile, specs, rx, built: None }
    }

    /// Fini ? `wait` bloque jusqu'à la fin.
    pub(crate) fn ready(&mut self, wait: bool) -> bool {
        if self.built.is_none() {
            let got = if wait { self.rx.recv().ok() } else { self.rx.try_recv().ok() };
            if got.is_some() {
                self.built = got;
            }
        }
        self.built.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Le carré résident (3×3 tuiles de 48 m) + les tuiles de la
    /// disposition pavent le carré de la dernière coquille, sans
    /// chevauchement — où que soit le joueur, y compris loin du spawn.
    #[test]
    fn l_horizon_mobile_pave_sans_trou_ni_doublon() {
        for tile in [(0, 0), (-1, 0), (3, -2), (57, -113), (-250, 249)] {
            let specs = gap_layout(tile);
            // Le carré de 144 m, calé sur la tuile (voir world).
            let s = crate::world::SHELL_TILE;
            let square = [
                (tile.0 - 1) as f32 * s,
                (tile.1 - 1) as f32 * s,
                (tile.0 + 2) as f32 * s,
                (tile.1 + 2) as f32 * s,
            ];
            // La première coquille entoure le carré, les tuiles qu'il
            // recouvre exactement existent (l'éclipse les retire).
            let covered = specs
                .iter()
                .filter(|t| {
                    t.key.0 == 0
                        && t.origin.x >= square[0]
                        && t.origin.x + t.size <= square[2]
                        && t.origin.z >= square[1]
                        && t.origin.z + t.size <= square[3]
                })
                .count();
            assert_eq!(covered, 9, "tuile {tile:?} : le carré doit recouvrir 9 tuiles");
            // Pavage : sur une grille de 48 m, chaque case de la
            // dernière coquille est couverte une fois et une seule.
            let last = specs.iter().filter(|t| t.key.0 == 3);
            let (mut x0, mut z0, mut x1, mut z1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for t in last {
                x0 = x0.min(t.origin.x);
                z0 = z0.min(t.origin.z);
                x1 = x1.max(t.origin.x + t.size);
                z1 = z1.max(t.origin.z + t.size);
            }
            let n = ((x1 - x0) / s) as usize;
            let mut count = vec![0u8; n * n];
            for t in &specs {
                let k = (t.size / s) as usize;
                let (i0, j0) = (((t.origin.x - x0) / s) as usize, ((t.origin.z - z0) / s) as usize);
                for j in j0..j0 + k {
                    for i in i0..i0 + k {
                        count[j * n + i] += 1;
                    }
                }
            }
            assert!(count.iter().all(|&c| c == 1), "tuile {tile:?} : trou ou doublon");
        }
    }

    /// La hauteur du maillage en (x, z) : le triangle du dessus.
    fn height_at(tris: &[Triangle], x: f32, z: f32) -> Option<f32> {
        let mut best: Option<f32> = None;
        for t in tris {
            let (ax, az, bx, bz, cx, cz) = (t.v0[0], t.v0[2], t.v1[0], t.v1[2], t.v2[0], t.v2[2]);
            let den = (bz - cz) * (ax - cx) + (cx - bx) * (az - cz);
            if den.abs() < 1e-9 {
                continue;
            }
            let wa = ((bz - cz) * (x - cx) + (cx - bx) * (z - cz)) / den;
            let wb = ((cz - az) * (x - cx) + (ax - cx) * (z - cz)) / den;
            let wc = 1.0 - wa - wb;
            if wa < -1e-4 || wb < -1e-4 || wc < -1e-4 {
                continue;
            }
            let y = wa * t.v0[1] + wb * t.v1[1] + wc * t.v2[1];
            best = Some(best.map_or(y, |b: f32| b.max(y)));
        }
        best
    }

    /// Les COUTURES entre coquilles, loin du spawn : de part et d'autre
    /// du bord extérieur de chaque coquille, la même hauteur. (Mesuré
    /// au ras du bord : on lit les SOMMETS de bord, pas la pente.)
    #[test]
    fn les_coquilles_mobiles_se_cousent() {
        let tile = (57, -113);
        let specs = gap_layout(tile);
        let ground = BrickMaps::default();
        for k in 0..3u8 {
            // Le bord est de la coquille k : ses tuiles de bord, et les
            // tuiles de k+1 juste derrière.
            let rect = specs.iter().find(|t| t.key.0 == k && t.outer.is_some()).unwrap().outer.unwrap().0;
            let xb = rect[2];
            let fine: Vec<&TileSpec> = specs
                .iter()
                .filter(|t| t.key.0 == k && (t.origin.x + t.size - xb).abs() < 0.01)
                .collect();
            let coarse: Vec<&TileSpec> = specs
                .iter()
                .filter(|t| t.key.0 == k + 1 && (t.origin.x - xb).abs() < 0.01)
                .collect();
            assert!(!fine.is_empty() && !coarse.is_empty(), "coquille {k} : bord introuvable");
            let fine_tris: Vec<Triangle> =
                fine.iter().flat_map(|t| build_tile(t, ground, None)).collect();
            let coarse_tris: Vec<Triangle> =
                coarse.iter().flat_map(|t| build_tile(t, ground, None)).collect();
            let mut worst = 0.0f32;
            let n = 400;
            for s in 0..n {
                let z = rect[1] + (s as f32 + 0.5) / n as f32 * (rect[3] - rect[1]);
                if let (Some(a), Some(b)) =
                    (height_at(&fine_tris, xb - 1e-3, z), height_at(&coarse_tris, xb + 1e-3, z))
                {
                    worst = worst.max((a - b).abs());
                }
            }
            assert!(worst < 0.01, "coquille {k}|{} : écart {worst} m au bord", k + 1);
        }
    }
}
