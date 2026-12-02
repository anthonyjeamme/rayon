//! Le MONDE en chunks : une grille infinie, générée par hachage.
//!
//! Chaque case de 12 m × 12 m se déduit entièrement de ses coordonnées :
//! mêmes coordonnées, même chunk — au triangle près. C'est la clef de
//! voûte du streaming : rien à sauvegarder, rien à synchroniser, les
//! oracles logiciels reproduisent le monde exact que la voie matérielle
//! rend, et un golden test reste un golden test.
//!
//! Un chunk fournit deux choses : sa géométrie SOLIDE (pylônes, ruines,
//! cubes — en espace monde, le TLAS place chaque chunk avec l'identité)
//! et ses LAMPES. Les triangles de lampe sont ajoutés à l'assemblage par
//! le raytracer, qui seul connaît l'index GLOBAL de chaque lampe dans le
//! buffer résident.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;

use crate::raytracer::{BrickMaps, QuadLight, Triangle};

/// Côté d'un chunk, en mètres.
pub const CHUNK_SIZE: f32 = 12.0;
/// Rayon de résidence, en chunks — ne sert plus qu'aux TESTS (les
/// oracles réduisent la scène). Le monde de démo, lui, est résident en
/// entier (rayon négatif = tout).
pub const RESIDENT_RADIUS: i32 = 2;

/// Le monde de DÉMO est BORNÉ : un carré de (2×DEMO_RING+1)² chunks,
/// TOUS résidents en permanence — plus de streaming, plus d'infini.
/// L'anneau extérieur porte des MONTAGNES qui ferment l'horizon avant
/// qu'on ne voie le bord du monde.
pub const DEMO_RING: i32 = 4;

/// La taille des tuiles de la PREMIÈRE coquille d'horizon (cellules de
/// 2 m) — et le pas d'alignement du carré de résidence mobile.
pub const SHELL_TILE: f32 = 48.0;

/// Au-delà de ce rayon en chunks (±384 m, le domaine de la coquille
/// fine), les chunks n'ont plus de terrain : les chaînes lointaines
/// sont un décor porté par les coquilles grossières.
pub const TERRAIN_RING: i32 = 32;

/// Où la SCÈNE INVITÉE (RAYON_SCENE, le Bistro) se pose : au nord des
/// plaines, dans une clairière aplanie par terrain_height — assez loin
/// (r ≥ 230 m) pour que ni la démo ni les tests ne la voient jamais.
pub const SCENE_POS: [f32; 3] = [0.0, -27.0, 300.0];

/// Le BUNKER de la pièce noire : un chunk réservé qui ne contient
/// qu'une boîte de pierre TOTALEMENT close. Dehors : plein soleil et
/// ciel de jour (réglés par le test). Dedans : le noir absolu — chaque
/// pixel non noir est une FUITE de lumière : fissure d'epsilon entre
/// triangles, rayon d'ombre qui transperce, trou de maillage.
/// Coordonnées publiques : le test place sa caméra à l'intérieur.
pub const BUNKER_CHUNK: (i32, i32) = (7, 7);
/// Le centre de la boîte (l'intérieur fait ~5,2 × 4 × 5,2 m).
pub const BUNKER_CENTER: [f32; 3] = [90.0, 1.0, 90.0];

/// Le monde porte-t-il son MOBILIER (pylônes, lanternes, bacs,
/// reliques, herbe, arbres, murs ruinés, bunker) — ou seulement son
/// TERRAIN ? `RAYON_WORLD=terrain` le vide ; toute autre valeur (et
/// l'absence de variable) garde la démo complète.
///
/// Le défaut est la DÉMO, et c'est délibéré : les références des tests
/// et les oracles cuisent ce monde-là, ils ne posent jamais la
/// variable. C'est le VIEWER qui demande le terrain nu (Anthony
/// repart de la page blanche pour reposer de meilleurs assets) — voir
/// son option `--demo` pour retrouver l'ancien.
pub fn props_enabled() -> bool {
    !matches!(
        world_kind(),
        WorldKind::Terrain | WorldKind::Displace | WorldKind::Gap
    )
}

/// Le profil du monde, lu une fois dans `RAYON_WORLD`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WorldKind {
    /// Le monde de DÉMO, complet — le défaut, et celui des tests.
    Demo,
    /// Le TERRAIN nu : son relief, ses arbres, rien d'autre.
    Terrain,
    /// Le BANC DE DISPLACEMENT : un sol parfaitement PLAT et vide, pour
    /// qu'un seul objet soit à l'écran et qu'on puisse le juger. Une
    /// table d'expérience, pas un monde.
    Displace,
    /// GAP : le relief RÉEL de la cuvette de Gap (Hautes-Alpes), lu dans
    /// `assets/gap/` — 24 × 24 km, à l'échelle 1:1. Le terrain nu, mais
    /// sur une vraie carte (voir gap_height).
    Gap,
}

pub fn world_kind() -> WorldKind {
    static KIND: std::sync::OnceLock<WorldKind> = std::sync::OnceLock::new();
    *KIND.get_or_init(|| match std::env::var("RAYON_WORLD") {
        Ok(v) if v.trim() == "terrain" => WorldKind::Terrain,
        Ok(v) if v.trim() == "displace" => WorldKind::Displace,
        Ok(v) if v.trim() == "gap" => WorldKind::Gap,
        _ => WorldKind::Demo,
    })
}

/// La TUILE de coquille (48 m) qui contient ce point — le carré
/// résident se cale dessus. Bornée à ±384 m, le domaine de la coquille
/// fine.
pub fn shell_tile_of(eye: Vec3) -> (i32, i32) {
    let t = ((eye.x / SHELL_TILE).floor() as i32, (eye.z / SHELL_TILE).floor() as i32);
    // GAP est ouvert : l'horizon se recentre sur le joueur
    // (raytracer::horizon), le carré le suit partout.
    if world_kind() == WorldKind::Gap {
        return t;
    }
    (t.0.clamp(-7, 6), t.1.clamp(-7, 6))
}

/// La tuile à garder, vue de l'œil et de celle où l'on est DÉJÀ.
///
/// Sans hystérésis, un œil posé sur une frontière de tuile rebascule à
/// la moindre oscillation — et chaque bascule refait l'assemblage
/// statique en entier (~170 Mo vers le GPU). Or l'œil est celui de la
/// CAMÉRA, qui orbite de 4,5 à 12 m autour du personnage : il suffit
/// que celui-ci se tienne près d'une frontière pour que TOURNER LA
/// CAMÉRA suffise à déclencher l'échange, plusieurs fois par seconde.
/// C'était exactement le symptôme du banc de displacement, dont le
/// point d'apparition (0,6 m) est à un pas du coin de quatre tuiles.
///
/// On ne quitte donc la tuile courante qu'une fois sorti d'une MARGE
/// d'un chunk autour d'elle. Le carré fait 144 m pour une tuile de
/// 48 : le décentrage que la marge autorise reste très en deçà de ce
/// qu'il couvre.
pub fn shell_tile_with_hysteresis(eye: Vec3, current: Option<(i32, i32)>) -> (i32, i32) {
    let Some(cur) = current else {
        return shell_tile_of(eye);
    };
    // Un chunk et demi : la caméra s'éloigne jusqu'à 12 m du
    // personnage (molette), il faut que le tour complet tienne dans la
    // marge. Le carré couvre 144 m pour une tuile de 48 : même
    // décentré de 18 m, il reste 30 m de monde fin devant l'œil avant
    // que la coquille d'horizon ne prenne le relais.
    const MARGIN: f32 = CHUNK_SIZE * 1.5;
    let (x0, z0) = (cur.0 as f32 * SHELL_TILE, cur.1 as f32 * SHELL_TILE);
    let inside = eye.x >= x0 - MARGIN
        && eye.x < x0 + SHELL_TILE + MARGIN
        && eye.z >= z0 - MARGIN
        && eye.z < z0 + SHELL_TILE + MARGIN;
    if inside {
        cur
    } else {
        shell_tile_of(eye)
    }
}

/// Un chunk généré : la matière et les lampes.
pub struct Chunk {
    /// Géométrie solide HORS terrain (pylônes, bacs, reliques…), en
    /// espace MONDE (le TLAS place à l'identité).
    pub solid: Vec<Triangle>,
    /// Le TERRAIN du chunk en TROIS niveaux de détail (48², 16², 8²
    /// cellules, jupes comprises) — les GROUPES DE MAILLAGE v1 : le
    /// raytracer préconstruit un BLAS par niveau et choisit à la
    /// frame, par distance, lequel le TLAS pose. Vides hors carte.
    pub terrain_lods: [Vec<Triangle>; 3],
    /// Les lampes du chunk. Leur géométrie visible est ajoutée par
    /// l'assemblage (l'index global n'est connu qu'à ce moment-là).
    pub lights: Vec<QuadLight>,
    /// La FLORE du chunk : des INSTANCES (variante, transformation
    /// monde), plus des triangles — le raytracer possède un BLAS par
    /// variante et le TLAS les pose. C'est ce qui a sorti l'herbe du
    /// statique cuit : un chunk n'en porte que quelques matrices.
    pub flora: Vec<(u32, glam::Mat4)>,
    /// Les ARBRES du chunk : des matrices seules — le raytracer possède
    /// les trois NIVEAUX du maillage et choisit, par distance et par
    /// instance, lequel le TLAS pose (groupes de maillage v1, comme les
    /// murs). C'est pour ça qu'ils ne vivent pas dans `flora` : la
    /// flore est posée une fois, l'arbre se re-choisit chaque frame.
    /// Chaque arbre porte son ESPÈCE (l'indice dans le pack) et sa pose.
    pub trees: Vec<(u32, glam::Mat4)>,
}

impl Chunk {
    /// Nombre total de triangles une fois les lampes ajoutées — la
    /// taille que le BLAS et l'assemblage doivent prévoir.
    pub fn triangle_count(&self) -> usize {
        self.solid.len() + self.lights.len() * 2
    }

    /// La géométrie complète [solide | lampes], les lampes numérotées à
    /// partir de `light_base` (l'index global de la première). Le BLAS
    /// est construit sur cet ordre : l'assemblage DOIT le reproduire.
    pub fn geometry(&self, light_base: usize) -> Vec<Triangle> {
        let mut out = self.solid.clone();
        for (i, light) in self.lights.iter().enumerate() {
            out.extend_from_slice(&light.as_triangles(light_base + i));
        }
        out
    }
}

/// Le générateur : l'état partagé (la ruine pré-déplacée) + la mémoïse.
pub struct World {
    brick: BrickMaps,
    /// La ruine de briques, déplacée UNE fois en espace local (coin à
    /// l'origine, face +z), puis posée par translation/rotation. La
    /// subdivision adaptative coûte des secondes : on ne la paie qu'au
    /// démarrage, jamais au passage d'une frontière de chunk.
    /// L'HERBE (assets/nature) : le NOMBRE de variantes de bouquets —
    /// les maillages vivent chez le raytracer (BLAS partagés), le monde
    /// ne sème que des transformations.
    flora_variants: usize,
    /// Les variantes ADMISES en prairie (voir set_prairie_variants) —
    /// vide : toutes.
    prairie_variants: Vec<u32>,
    /// Le nombre d'ESPÈCES d'arbres du pack (leurs maillages et leurs
    /// niveaux vivent chez le raytracer) — 0 : pas d'arbres.
    tree_species: usize,
    /// Les cartes du SOL (couleur/relief/rugosité de la prairie) —
    /// zéros par défaut : terrain aux couleurs unies (les tests du
    /// monde n'ont pas de tableau de textures).
    ground: BrickMaps,
    /// La carte de DÉPLACEMENT du sol : cuite dans le terrain FIN
    /// (micro-relief géométrique). Plate par défaut (tests).
    ground_disp: crate::displace::HeightMap,
    cache: HashMap<(i32, i32), Arc<Chunk>>,
}

/// PCG déterministe sur les coordonnées : le hasard FIGÉ du monde.
pub(crate) fn hash(cx: i32, cz: i32, salt: u32) -> u32 {
    let mut state = (cx as u32).wrapping_mul(0x9E37_79B9)
        ^ (cz as u32).wrapping_mul(0x85EB_CA6B)
        ^ salt.wrapping_mul(0xC2B2_AE35);
    state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Un flottant [0, 1) tiré du hachage.
pub(crate) fn hashf(cx: i32, cz: i32, salt: u32) -> f32 {
    hash(cx, cz, salt) as f32 * (1.0 / 4_294_967_296.0)
}

/// Bruit de VALEUR 2D : un flottant haché à chaque nœud de la grille
/// entière, interpolé en quintique (dérivées continues — les normales
/// du terrain en héritent). Déterministe comme tout le monde.
fn vnoise(x: f32, z: f32, salt: u32) -> f32 {
    let (xf, zf) = (x.floor(), z.floor());
    let (xi, zi) = (xf as i32, zf as i32);
    let (fx, fz) = (x - xf, z - zf);
    let sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let sz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let a = hashf(xi, zi, salt);
    let b = hashf(xi + 1, zi, salt);
    let c = hashf(xi, zi + 1, salt);
    let d = hashf(xi + 1, zi + 1, salt);
    a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz
}

/// Jumeau CPU EXACT du `gnoise` du shader (même hachage, même
/// interpolation quintique) : le bake du terrain doit voir les MÊMES
/// flaques que le pixel — l'eau reste plate, le displacement s'efface
/// dessous.
fn gnoise_cpu(px: f32, pz: f32) -> f32 {
    let h = |x: i32, z: i32| -> f32 {
        let mut state = (x as u32)
            .wrapping_mul(0x9E37_79B9)
            ^ (z as u32).wrapping_mul(0x85EB_CA6B)
            ^ 0xB529_7A4D;
        state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
        ((word >> 22) ^ word) as f32 * (1.0 / 4_294_967_296.0)
    };
    let (xf, zf) = (px.floor(), pz.floor());
    let (xi, zi) = (xf as i32, zf as i32);
    let (fx, fz) = (px - xf, pz - zf);
    let sx = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let sz = fz * fz * fz * (fz * (fz * 6.0 - 15.0) + 10.0);
    let a = h(xi, zi);
    let b = h(xi + 1, zi);
    let c = h(xi, zi + 1);
    let d = h(xi + 1, zi + 1);
    a + (b - a) * sx + (c - a) * sz + (a - b - c + d) * sx * sz
}

/// Le micro-relief CUIT dans le niveau fin (voir terrain_patch) : la
/// carte de déplacement du sol (±7,5 cm), fondue depuis le plateau du
/// spawn, effacée dans les flaques (jumeau exact du puddle_mask du
/// shader — sinon les miroirs se facettent). Une seule formule pour le
/// maillage et la collision.
fn ground_disp_offset(d: &crate::displace::HeightMap, x: f32, z: f32) -> f32 {
    let r = x.abs().max(z.abs());
    let fade = ((r - 8.0) / 10.0).clamp(0.0, 1.0);
    let puddle = smoothstep(0.68, 0.74, gnoise_cpu(x * 0.35 + 37.0, z * 0.35 + 91.0));
    (d.sample(x / 2.5, z / 2.5) - 0.5) * 0.15 * fade * (1.0 - puddle)
}

/// La carte de déplacement du sol que le MONDE cuit (la première posée
/// par set_ground_disp) — pour que la collision lise le même relief.
static GROUND_DISP: std::sync::OnceLock<crate::displace::HeightMap> = std::sync::OnceLock::new();

fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Un PATCH de terrain : la grille cells×cells du chunk sur la fonction
/// d'altitude globale.
///
/// LA COUTURE — toutes les frontières parlent une LANGUE COMMUNE : la
/// polyligne d'ancres tous les 2 m sur la grille MONDE, aux hauteurs
/// bande-2 (la grille de la coquille d'horizon). Chaque sommet de BORD,
/// quel que soit le niveau, est interpolé linéairement le long de cette
/// polyligne : deux voisins de niveaux DIFFÉRENTS calculent les mêmes
/// ancres, les mêmes lerp, au bit près — l'écart mesuré tombe de
/// 9-20 cm (les FENTES RECTILIGNES des captures d'Anthony, 2026-08-24)
/// à zéro (sonde probe_coutures_lod). L'intérieur FOND de la langue
/// commune vers le relief fin du niveau sur 2 m — un dégradé, pas une
/// marche. Les JUPES restent dessous en bretelles de la ceinture :
/// elles ne couvrent plus que l'ulp des jonctions en T.
/// (Les coquilles grossières, pas > 2 m, gardent leurs grilles brutes :
/// leurs coutures entre tailles différentes restent au décor.)
pub fn terrain_patch(
    origin: Vec3,
    size: f32,
    cells: usize,
    ground: BrickMaps,
    disp: Option<&crate::displace::HeightMap>,
) -> Vec<Triangle> {
    terrain_patch_bordered(origin, size, cells, ground, disp, None)
}

/// [`terrain_patch`] pour une tuile de COQUILLE d'horizon, qui peut
/// toucher la coquille suivante, plus grossière : `outer = (rect, pas)`,
/// le bord extérieur de la coquille (`[x0, z0, x1, z1]`) et le pas des
/// cellules de la voisine. Les sommets posés SUR ce bord prennent la hauteur du
/// bord de la voisine — ses sommets (relief bande-limité à SON pas),
/// reliés en ligne droite — : les deux côtés tombent sur le même
/// segment, plus de fente. Sans ça, sur un vrai relief (Gap), la
/// coquille fine et la grossière s'écartaient de plusieurs mètres et
/// les jupes ne couvraient plus : les FENTES NOIRES au loin (capture
/// d'Anthony, 2026-12-02). L'intérieur fond vers son propre relief sur
/// un pas de la voisine.
pub fn terrain_patch_bordered(
    origin: Vec3,
    size: f32,
    cells: usize,
    ground: BrickMaps,
    disp: Option<&crate::displace::HeightMap>,
    outer: Option<([f32; 4], f32)>,
) -> Vec<Triangle> {
    let step = size / cells as f32;
    // Le relief BANDE-LIMITÉ à la cellule (voir terrain_height_cell) —
    // sauf au niveau le plus fin, qui reste la fonction pleine au bit
    // près : la collision et les références des tests vivent dessus.
    let band = if step < 0.3 { 0.0 } else { step };
    let h_fine = move |x: f32, z: f32| -> f32 {
        let mut h = terrain_height_cell(x, z, band);
        // Le DÉPLACEMENT du sol, cuit dans le niveau FIN seulement : le
        // micro-relief de la carte du pack (±7,5 cm), en UV monde
        // continus (mêmes répétitions que la texture, 2,5 m). Fondu
        // depuis le plateau du spawn — le mobilier y pose sa base à
        // plat, et les références des tests avec lui. La collision du
        // viewer (terrain_height_render) l'ajoute aussi ; terrain_height,
        // la fonction pleine, l'ignore.
        if band == 0.0 {
            if let Some(d) = disp {
                h += ground_disp_offset(d, x, z);
            }
        }
        h
    };
    // La langue commune ne concerne que le sol FIN (chunks L0/L1/L2 et
    // la première coquille, dont elle est justement la grille — pour
    // elle c'est un mot pour mot). Les coquilles plus grossières
    // gardent leurs grilles.
    let stitch = step <= 2.01;
    let h2 = |x: f32, z: f32| terrain_height_cell(x, z, 2.0);
    let (x0, z0) = (origin.x, origin.z);
    let (x1, z1) = (origin.x + size, origin.z + size);
    // Le sommet de BORD : interpolé le long de la polyligne d'ancres
    // 2 m. `c/2` et `k*2` sont exacts en f32 (dyadiques), les ancres
    // tombent sur la grille MONDE : les deux côtés d'une couture font
    // EXACTEMENT la même arithmétique.
    let border_h = |x: f32, z: f32, along_z: bool| -> f32 {
        let c = if along_z { z } else { x };
        let k = (c / 2.0).floor();
        let t = c / 2.0 - k;
        let (ca, cb) = (k * 2.0, k * 2.0 + 2.0);
        let (ha, hb) = if along_z {
            (h2(x, ca), h2(x, cb))
        } else {
            (h2(ca, z), h2(cb, z))
        };
        ha + (hb - ha) * t
    };
    // L'intérieur : du bord vers le cœur, la langue commune FOND vers
    // le relief fin du niveau (displacement compris) sur 2 m.
    // Le bord EXTÉRIEUR de la coquille, dans la langue de la voisine
    // grossière : ses ancres tous les `cs` mètres, à SA bande.
    let outer_h = |x: f32, z: f32, along_z: bool, cs: f32| -> f32 {
        let hc = |x: f32, z: f32| terrain_height_cell(x, z, cs);
        let c = if along_z { z } else { x };
        let k = (c / cs).floor();
        let t = c / cs - k;
        let (ca, cb) = (k * cs, k * cs + cs);
        let (ha, hb) = if along_z { (hc(x, ca), hc(x, cb)) } else { (hc(ca, z), hc(cb, z)) };
        ha + (hb - ha) * t
    };
    let h_inner = |x: f32, z: f32| -> f32 {
        if !stitch {
            return h_fine(x, z);
        }
        let d = (x - x0).min(x1 - x).min(z - z0).min(z1 - z).max(0.0);
        let w = smoothstep(0.0, 2.0, d);
        let c = h2(x, z);
        c + (h_fine(x, z) - c) * w
    };
    let h_smooth = |x: f32, z: f32| -> f32 {
        let h = h_inner(x, z);
        let Some((r, cs)) = outer else {
            return h;
        };
        // Près du bord extérieur : on FOND vers la hauteur de la
        // voisine sur un de ses pas (le bord le plus proche décide).
        let (dx0, dx1) = (x - r[0], r[2] - x);
        let (dz0, dz1) = (z - r[1], r[3] - z);
        let (dx, dz) = (dx0.min(dx1), dz0.min(dz1));
        let d = dx.min(dz);
        if d >= cs {
            return h;
        }
        let b = if dx <= dz {
            outer_h(if dx0 <= dx1 { r[0] } else { r[2] }, z, true, cs)
        } else {
            outer_h(x, if dz0 <= dz1 { r[1] } else { r[3] }, false, cs)
        };
        let w = smoothstep(0.0, cs, d.max(0.0));
        b + (h - b) * w
    };
    let n_at = |x: f32, z: f32| -> Vec3 {
        let e = 0.18;
        let dx = h_smooth(x + e, z) - h_smooth(x - e, z);
        let dz = h_smooth(x, z + e) - h_smooth(x, z - e);
        Vec3::new(-dx, 2.0 * e, -dz).normalize()
    };
    let mut grid = Vec::with_capacity((cells + 1) * (cells + 1));
    for j in 0..=cells {
        for i in 0..=cells {
            let x = origin.x + i as f32 * step;
            let z = origin.z + j as f32 * step;
            let on_x_edge = i == 0 || i == cells;
            let on_z_edge = j == 0 || j == cells;
            let on_outer_x = outer.is_some_and(|(r, _)| x == r[0] || x == r[2]);
            let on_outer_z = outer.is_some_and(|(r, _)| z == r[1] || z == r[3]);
            let h = if let (Some((_, cs)), true) = (outer, on_outer_x || on_outer_z) {
                // Sur le bord extérieur : la langue de la voisine
                // grossière (un coin donne t = 0 par les deux arêtes).
                outer_h(x, z, on_outer_x, cs)
            } else if stitch && (on_x_edge || on_z_edge) {
                // Un coin donne t = 0 par les deux arêtes : même valeur.
                border_h(x, z, on_x_edge)
            } else {
                h_smooth(x, z)
            };
            let p = Vec3::new(x, -1.0 + h, z);
            grid.push((p, n_at(x, z)));
        }
    }
    // TOUT le terrain est prairie texturée, à toutes les échelles : la
    // ROCHE des pentes se décide PAR PIXEL dans le shader (dégradé sur
    // la normale interpolée). Toute couleur posée PAR FACE fait des
    // carrés — 24-48 m sur les chaînes, 3-6 m sur les pentes du plateau
    // via les niveaux L1/L2 (les « carrés blancs » d'Anthony,
    // 2026-08-23, deux fois : au loin puis de près, vérifiés à la
    // sonde de pixels — la roche gris neutre vire au blanc au soleil).
    // Les couleurs par face ci-dessous ne servent plus que de repli
    // quand la texture du sol manque.
    let albedo_of = |p: Vec3, n: Vec3| -> ([f32; 3], bool) {
        let h = p.y + 1.0;
        let prairie = [0.16, 0.24, 0.12];
        let terre = [0.27, 0.23, 0.18];
        let roche = [0.33, 0.31, 0.29];
        let t = (h / 7.0).clamp(0.0, 1.0);
        let mut c = [
            prairie[0] + (terre[0] - prairie[0]) * t,
            prairie[1] + (terre[1] - prairie[1]) * t,
            prairie[2] + (terre[2] - prairie[2]) * t,
        ];
        let mut grassy = true;
        if n.y < 0.78 {
            c = roche;
            grassy = false;
        }
        if ground.base > 0.0 {
            grassy = true;
        }
        // (La neige a vécu : posée PAR FACE, elle faisait des carrés de
        // 48 m sur les tuiles grossières de l'horizon. Elle reviendra
        // avec des couleurs par sommet — ou un critère au pixel.)
        (c, grassy)
    };
    // L'ordre d'émission fait les AMAS : les cellules sortent par blocs
    // de 8×8 — 128 triangles exactement, un meshlet à la Nanite. Un amas
    // = 128 triangles CONSÉCUTIFS du buffer : l'identité d'amas est un
    // simple index/128, aucune table — et c'est cette unité que la
    // hiérarchie de LOD par cluster découpera ensuite.
    let mut out = Vec::with_capacity(cells * cells * 2 + cells * 8);
    let block = 8usize.min(cells);
    for bj in (0..cells).step_by(block) {
        for bi in (0..cells).step_by(block) {
            for j in bj..(bj + block).min(cells) {
                for i in bi..(bi + block).min(cells) {
                    let (pa, na) = grid[j * (cells + 1) + i];
                    let (pb, nb) = grid[j * (cells + 1) + i + 1];
                    let (pc, nc) = grid[(j + 1) * (cells + 1) + i + 1];
                    let (pd, nd) = grid[(j + 1) * (cells + 1) + i];
                    let center = (pa + pc) * 0.5;
                    let (alb, grassy) = albedo_of(center, (na + nc).normalize());
                    let mut t1 = Triangle::smooth(pa, pc, pb, na, nc, nb, alb, 0.03)
                        .with_roughness(0.92);
                    let mut t2 = Triangle::smooth(pa, pd, pc, na, nd, nc, alb, 0.03)
                        .with_roughness(0.92);
                    // La PRAIRIE porte la texture du sol : UV planaires
                    // MONDE (x, z — continues entre faces, chunks et
                    // niveaux de détail), répétée tous les 2,5 m. La
                    // teinte passe au neutre, la carte fait la couleur.
                    if grassy && ground.base > 0.0 {
                        let uv = |p: Vec3| -> [f32; 2] { [p.x / 2.5, p.z / 2.5] };
                        t1 = t1.with_uvs(uv(pa), uv(pc), uv(pb));
                        t2 = t2.with_uvs(uv(pa), uv(pd), uv(pc));
                        for t in [&mut t1, &mut t2] {
                            t.albedo = [1.0, 1.0, 1.0];
                            t.textured = ground.base;
                            t.normal_tex = ground.normal;
                            t.rough_tex = ground.roughness;
                        }
                    }
                    out.push(t1);
                    out.push(t2);
                }
            }
        }
    }
    // Les jupes : chaque arête de bord descend — d'autant plus profond
    // que les cellules sont grandes (l'écart possible entre voisins de
    // résolutions différentes grandit avec la taille de cellule). Mais
    // COURTES : les grilles emboîtées et les bandes de relief alignées
    // ont réduit les écarts réels à des décimètres près du joueur — et
    // les anciens rideaux de step×5 (jusqu'à 40 m) étaient les « MURS
    // sous la map » de la capture d'Anthony (2026-08-23).
    let depth = (step * 1.5).clamp(1.0, 12.0);
    let roche = [0.30, 0.28, 0.26];
    let mut skirt = |(a, na): (Vec3, Vec3), (b, nb): (Vec3, Vec3)| {
        let a2 = a - Vec3::new(0.0, depth, 0.0);
        let b2 = b - Vec3::new(0.0, depth, 0.0);
        // Les jupes portent les NORMALES LISSES du terrain à leur arête
        // (copiées jusqu'en bas) : quand une jupe dépasse au-dessus du
        // voisin plus grossier, elle s'éclaire comme la pente qu'elle
        // prolonge — même soleil, même roche-par-pixel, même couleur.
        // Avec sa vraie normale couchée, elle se peignait en roche
        // sombre à l'ombre : les FENTES NOIRES le long des crêtes et
        // des coutures (captures d'Anthony, 2026-08-23, deux fois).
        let mut t1 = Triangle::smooth(a, b, b2, na, nb, nb, roche, 0.03).with_roughness(0.92);
        let mut t2 = Triangle::smooth(a, b2, a2, na, nb, na, roche, 0.03).with_roughness(0.92);
        // La jupe suit la prairie. UV dégénérés : de près la texture
        // s'étire, de loin elle n'est jamais lue.
        if ground.base > 0.0 {
            let uv = |p: Vec3| -> [f32; 2] { [p.x / 2.5, p.z / 2.5] };
            t1 = t1.with_uvs(uv(a), uv(b), uv(b2));
            t2 = t2.with_uvs(uv(a), uv(b2), uv(a2));
            for t in [&mut t1, &mut t2] {
                t.albedo = [1.0, 1.0, 1.0];
                t.textured = ground.base;
                t.normal_tex = ground.normal;
                t.rough_tex = ground.roughness;
            }
        }
        out.push(t1);
        out.push(t2);
    };
    for k in 0..cells {
        skirt(grid[k], grid[k + 1]);
        skirt(grid[cells * (cells + 1) + k + 1], grid[cells * (cells + 1) + k]);
        skirt(grid[(k + 1) * (cells + 1)], grid[k * (cells + 1)]);
        skirt(grid[k * (cells + 1) + cells], grid[(k + 1) * (cells + 1) + cells]);
    }
    out
}

/// Somme d'octaves de bruit de valeur — le relief à toutes les échelles.
pub(crate) fn fbm(x: f32, z: f32, salt: u32, octaves: u32) -> f32 {
    let mut sum = 0.0;
    let mut amp = 0.5;
    let mut freq = 1.0;
    let mut total = 0.0;
    for o in 0..octaves {
        sum += amp * vnoise(x * freq, z * freq, salt + o * 37);
        total += amp;
        amp *= 0.5;
        freq *= 2.03; // pas exactement 2 : casse les alignements de grille
    }
    sum / total
}

/// L'ALTITUDE du terrain au-dessus du niveau historique du sol
/// (y = −1), en mètres. Le terrain de jeu est le SOMMET du monde :
/// - le TERRAIN DE JEU (r ≲ 24 m) : le plateau sommital, presque plat —
///   bosses ≤ ~15 cm, RIEN autour du spawn (personnage, bac, mobilier
///   posent leurs bases à plat). Sa formule ne bouge pas d'un bit :
///   les références des tests vivent dessus ;
/// - les PENTES (24–84 m) : le monde DÉVALE (~28 m), crêtes rocheuses
///   en accidents — plus rien ne ferme l'horizon, on voit tout ;
/// - les PLAINES (au-delà) : vallonnements ~26 m plus bas, et les
///   GRANDES CHAÎNES qui ne se lèvent qu'à partir de 300 m — assez
///   loin pour rester un décor, pas un mur.
pub fn terrain_height(x: f32, z: f32) -> f32 {
    terrain_height_cell(x, z, 0.0)
}

/// La hauteur RENDUE du sol fin : la même COUTURE que terrain_patch —
/// près d'une frontière de chunk (grille 12 m), le relief fond vers la
/// bande 2 m sur 2 m. C'est ce que l'œil voit au niveau L0 ; la
/// collision du viewer marche dessus (sinon les pieds s'enfoncent de
/// l'écart de bande, jusqu'à ~2 dm, à chaque couture). Le displacement
/// cuit en fait partie (±7,5 cm — sans lui, les orteils s'enfonçaient),
/// dès que le monde a reçu sa carte (set_ground_disp).
pub fn terrain_height_render(x: f32, z: f32) -> f32 {
    // Le niveau FIN est une grille de 48×48 cellules de 25 cm par chunk,
    // coupée en deux triangles sur la diagonale (i, j)–(i+1, j+1) : on
    // interpole CE maillage, pas la fonction. Le displacement a du
    // détail bien plus fin que 25 cm — la fonction elle-même s'écartait
    // du sol vu de ±5 cm (sonde rendu − collision).
    const CELLS: usize = 48;
    let step = CHUNK_SIZE / CELLS as f32;
    let (cx, cz) = ((x / CHUNK_SIZE).floor(), (z / CHUNK_SIZE).floor());
    let (ox, oz) = (cx * CHUNK_SIZE, cz * CHUNK_SIZE);
    let fi = ((x - ox) / step).clamp(0.0, CELLS as f32 - 1e-4);
    let fj = ((z - oz) / step).clamp(0.0, CELLS as f32 - 1e-4);
    let (i, j) = (fi.floor() as usize, fj.floor() as usize);
    let (tx, tz) = (fi - i as f32, fj - j as f32);
    let v = |i: usize, j: usize| l0_vertex_height(ox, oz, step, CELLS, i, j);
    let ha = v(i, j);
    let hc = v(i + 1, j + 1);
    if tx >= tz {
        let hb = v(i + 1, j);
        ha + tx * (hb - ha) + tz * (hc - hb)
    } else {
        let hd = v(i, j + 1);
        ha + tz * (hd - ha) + tx * (hc - hd)
    }
}

/// La hauteur d'un SOMMET du niveau fin, au bit près comme
/// terrain_patch la calcule (bord : polyligne d'ancres 2 m ; intérieur :
/// fondu de la bande 2 m vers le relief plein + displacement).
fn l0_vertex_height(ox: f32, oz: f32, step: f32, cells: usize, i: usize, j: usize) -> f32 {
    let x = ox + i as f32 * step;
    let z = oz + j as f32 * step;
    let h2 = |x: f32, z: f32| terrain_height_cell(x, z, 2.0);
    let on_x_edge = i == 0 || i == cells;
    let on_z_edge = j == 0 || j == cells;
    if on_x_edge || on_z_edge {
        let c = if on_x_edge { z } else { x };
        let k = (c / 2.0).floor();
        let t = c / 2.0 - k;
        let (ca, cb) = (k * 2.0, k * 2.0 + 2.0);
        let (ha, hb) = if on_x_edge { (h2(x, ca), h2(x, cb)) } else { (h2(ca, z), h2(cb, z)) };
        return ha + (hb - ha) * t;
    }
    let size = cells as f32 * step;
    let d = (x - ox).min(ox + size - x).min(z - oz).min(oz + size - z).max(0.0);
    let w = smoothstep(0.0, 2.0, d);
    let c = h2(x, z);
    let disp = GROUND_DISP.get().map_or(0.0, |m| ground_disp_offset(m, x, z));
    c + (terrain_height(x, z) + disp - c) * w
}

/// La même altitude, BANDE-LIMITÉE à une taille de cellule : la
/// fonction pleine MOYENNÉE sur l'empreinte de la cellule (filtre
/// boîte 4×4) — le vrai mipmap du relief, sans dérive de valeurs.
/// Sans cela, les coquilles grossières de l'horizon échantillonnent
/// ponctuellement des bosses de 2-4 m et des plis en lame de rasoir :
/// facettes aléatoires, murs raides à contre-jour — les FENTES NOIRES
/// des captures d'Anthony (2026-08-23). `cell = 0` (ou < 30 cm) : la
/// fonction pleine, au bit près — la collision et les tests des
/// références vivent dessus. Coût : 16 évaluations par sommet, au
/// BUILD des maillages seulement.
pub fn terrain_height_cell(x: f32, z: f32, cell: f32) -> f32 {
    if cell < 0.3 {
        return terrain_height_full(x, z);
    }
    // Fenêtre de DEUX cellules (Nyquist : la plus petite longueur
    // d'onde représentable est 2·cell), 4×4 prises.
    let mut sum = 0.0;
    for oj in [-0.75f32, -0.25, 0.25, 0.75] {
        for oi in [-0.75f32, -0.25, 0.25, 0.75] {
            sum += terrain_height_full(x + oi * cell, z + oj * cell);
        }
    }
    sum / 16.0
}

fn terrain_height_full(x: f32, z: f32) -> f32 {
    // Le banc de displacement veut une TABLE, pas un paysage : sol
    // parfaitement plat, pour que l'objet mesuré soit seul en cause.
    if world_kind() == WorldKind::Displace {
        return 0.0;
    }
    if world_kind() == WorldKind::Gap {
        return gap_height(x, z);
    }
    let r = x.abs().max(z.abs());
    // Les bosses douces, partout hors spawn.
    let gentle = (fbm(x * 0.11, z * 0.11, 900, 3) - 0.5) * 2.0;
    // Les crêtes rocheuses qui accidentent les pentes.
    let n = fbm(x * 0.035, z * 0.035, 910, 4) * 2.0 - 1.0;
    let ridge = (1.0 - n.abs()).powi(2);
    let flat_fade = ((r - 8.0) / 10.0).clamp(0.0, 1.0);
    // La DESCENTE : nulle sur le plateau (s = 0 → la formule historique
    // du terrain de jeu, au bit près), lissée jusqu'aux plaines.
    let s = ((r - 24.0) / 60.0).clamp(0.0, 1.0);
    let drop = s * s * (3.0 - 2.0 * s) * 28.0;
    // Une cloche sur les pentes : les crêtes n'entament ni le plateau
    // ni les plaines.
    let side = s * (1.0 - s) * 4.0;
    let near = gentle * (0.15 + 2.2 * s) * flat_fade + ridge * 5.0 * side - drop;
    let far_w = ((r - 54.0) / 300.0).clamp(0.0, 1.0);
    if far_w <= 0.0 {
        return near;
    }
    let n2 = fbm(x * 0.0045, z * 0.0045, 920, 5) * 2.0 - 1.0;
    let big_ridge = (1.0 - n2.abs()).powi(2);
    let rolling = (fbm(x * 0.012, z * 0.012, 930, 3) - 0.5) * 2.0;
    // Les chaînes se lèvent LOIN (300 → 1200 m) : depuis le sommet, la
    // vue porte d'abord sur les plaines, les cimes enneigées ferment
    // l'horizon sans jamais surplomber le plateau proche.
    let lift = ((r - 300.0) / 900.0).clamp(0.0, 1.0);
    let lift = lift * lift * (3.0 - 2.0 * lift);
    let far = big_ridge * 90.0 * lift + rolling * 10.0 - 26.0;
    let h = near * (1.0 - far_w) + far * far_w;
    // La CLAIRIÈRE de la scène invitée : un disque aplani — le village
    // apporte son propre sol. Son bord (r ≥ 230 m) ne touche jamais la
    // formule de la démo.
    let ds = ((x - SCENE_POS[0]).powi(2) + (z - SCENE_POS[2]).powi(2)).sqrt();
    let w = 1.0 - ((ds - 78.0) / 40.0).clamp(0.0, 1.0);
    h * (1.0 - w) + (SCENE_POS[1] + 1.0) * w
}

/// La carte de GAP : heightmap 2049² en 16 bits (`assets/gap/`, tirée
/// de `C:/workspace/gap-map` — relief AWS Terrain Tiles, voir son
/// `metadata.json`). Les constantes ci-dessous en sont recopiées.
pub const GAP_MAP: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/gap/heightmap_2049.r16");
const GAP_SIZE: usize = 2049;
/// Mètres par pixel : 24 km / 2048.
const GAP_M_PER_PX: f32 = 11.718_75;
const GAP_ELEV_MIN: f32 = 567.371;
const GAP_ELEV_RANGE: f32 = 2103.509;
/// Le centre de Gap, en pixels : c'est l'ORIGINE du monde (le spawn).
const GAP_CENTER_PX: [f32; 2] = [1014.519, 745.192];

/// Les altitudes de la carte, en mètres réels, chargées une fois.
fn gap_meters() -> &'static [f32] {
    static MAP: std::sync::OnceLock<Vec<f32>> = std::sync::OnceLock::new();
    MAP.get_or_init(|| {
        let bytes = std::fs::read(GAP_MAP)
            .unwrap_or_else(|e| panic!("RAYON_WORLD=gap : {GAP_MAP} illisible ({e})"));
        assert_eq!(bytes.len(), GAP_SIZE * GAP_SIZE * 2, "{GAP_MAP} : taille inattendue");
        bytes
            .chunks_exact(2)
            .map(|b| {
                GAP_ELEV_MIN + u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0 * GAP_ELEV_RANGE
            })
            .collect()
    })
}

/// L'altitude de la carte au pixel FRACTIONNAIRE (px, py), en
/// Catmull-Rom : un pixel fait 11,7 m, une interpolation bilinéaire
/// montrerait ses facettes et ses plis à chaque pixel — la bicubique
/// garde des pentes continues. Hors carte : le bord, étiré.
fn gap_sample(px: f32, py: f32) -> f32 {
    let m = gap_meters();
    let at = |i: i32, j: i32| {
        let i = i.clamp(0, GAP_SIZE as i32 - 1) as usize;
        let j = j.clamp(0, GAP_SIZE as i32 - 1) as usize;
        m[j * GAP_SIZE + i]
    };
    let cr = |p0: f32, p1: f32, p2: f32, p3: f32, t: f32| {
        p1 + 0.5
            * t
            * (p2 - p0 + t * (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3 + t * (3.0 * (p1 - p2) + p3 - p0)))
    };
    let (fx, fy) = (px.floor(), py.floor());
    let (i, j) = (fx as i32, fy as i32);
    let (tx, ty) = (px - fx, py - fy);
    let row = |jj: i32| cr(at(i - 1, jj), at(i, jj), at(i + 1, jj), at(i + 2, jj), tx);
    cr(row(j - 1), row(j), row(j + 1), row(j + 2), ty)
}

/// Le PIXEL (fractionnaire) des cartes de Gap sous ce point du monde —
/// la heightmap et les masques (forêt…) partagent la même grille.
pub(crate) fn gap_pixel(x: f32, z: f32) -> [f32; 2] {
    [GAP_CENTER_PX[0] + x / GAP_M_PER_PX, GAP_CENTER_PX[1] + z / GAP_M_PER_PX]
}

/// Côté des cartes de Gap, en pixels.
pub(crate) const GAP_MAP_SIZE: usize = GAP_SIZE;

/// Le relief de GAP en coordonnées du monde : +x vers l'EST, +z vers le
/// SUD (le sens des lignes de l'image), 1 m = 1 m. L'altitude est
/// RELATIVE au centre de Gap (le spawn est à 0, comme dans les autres
/// mondes : les 567 m de la carte ne servent à rien au rendu). Par-
/// dessus, les bosses douces du terrain historique (~±0,4 m) : à 11,7 m
/// le pixel, la carte seule serait lisse comme une nappe sous les pieds.
fn gap_height(x: f32, z: f32) -> f32 {
    static ORIGIN: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
    let origin = *ORIGIN.get_or_init(|| gap_sample(GAP_CENTER_PX[0], GAP_CENTER_PX[1]));
    let h = gap_sample(
        GAP_CENTER_PX[0] + x / GAP_M_PER_PX,
        GAP_CENTER_PX[1] + z / GAP_M_PER_PX,
    ) - origin;
    let gentle = (fbm(x * 0.11, z * 0.11, 900, 3) - 0.5) * 2.0;
    h + gentle * 0.4
}

impl World {
    pub fn new(brick: BrickMaps, _height: &crate::displace::HeightMap) -> Self {
        // (La ruine de briques tessellée a vécu — la subdivision
        // adaptative coûtait des secondes de démarrage. Le paramètre
        // `_height` reste dans la signature : le module displace et ses
        // tests vivent toujours, et un futur décor pourra le reprendre.)
        Self {
            brick,
            flora_variants: 0,
            prairie_variants: Vec::new(),
            tree_species: 0,
            ground: BrickMaps::default(),
            ground_disp: crate::displace::HeightMap::flat(),
            cache: HashMap::new(),
        }
    }

    /// Déclare la carte de DÉPLACEMENT du sol (micro-relief cuit dans
    /// le terrain fin). À appeler AVANT la première génération.
    pub fn set_ground_disp(&mut self, disp: crate::displace::HeightMap) {
        let _ = GROUND_DISP.set(disp.clone());
        self.ground_disp = disp;
    }

    /// Déclare le nombre de variantes d'herbe disponibles (leurs
    /// maillages restent chez le raytracer). À appeler AVANT la
    /// première génération.
    pub fn set_flora_variants(&mut self, count: usize) {
        self.flora_variants = count;
    }

    /// Les variantes admises dans la PRAIRIE (indices dans la flore).
    /// Les « nappes denses » du pack en sont écartées : leurs cartons
    /// opaques aux rayons d'ombre se croisent et s'ombrent en NOIR
    /// (les taches de la capture d'Anthony, 2026-08-23 soir). Vide =
    /// toutes les variantes (l'ancien tirage).
    pub fn set_prairie_variants(&mut self, allowed: Vec<u32>) {
        self.prairie_variants = allowed;
    }

    /// Déclare le nombre d'ESPÈCES d'arbres disponibles. À appeler
    /// AVANT la première génération.
    pub fn set_tree_species(&mut self, count: usize) {
        self.tree_species = count;
    }

    /// Le SEMIS D'ARBRES d'un chunk : un tirage par cellule d'une
    /// grille 2×2 tremblée, refusé sur les pentes raides (un pied posé
    /// sur une crête flotterait d'un côté) et sur les hauteurs. Espèce,
    /// cap et taille hachés — le même chunk rend toujours le même bois.
    /// `density` est le nombre moyen d'arbres visés par chunk.
    fn sow_trees(&self, cx: i32, cz: i32, origin: Vec3, density: u32) -> Vec<(u32, glam::Mat4)> {
        let mut trees = Vec::new();
        if self.tree_species == 0 {
            return trees;
        }
        for k in 0..density.max(1) {
            let salt = 910 + k * 7;
            if density == 0 || hash(cx, cz, salt + 5) % 100 >= 70 {
                continue; // une cellule sur trois reste nue : pas de rangs d'oignons
            }
            let px = origin.x + 1.5 + hashf(cx, cz, salt) * 9.0;
            let pz = origin.z + 1.5 + hashf(cx, cz, salt + 20) * 9.0;
            let hy = terrain_height(px, pz);
            let e = 0.8;
            let gx = (terrain_height(px + e, pz) - terrain_height(px - e, pz)) / (2.0 * e);
            let gz = (terrain_height(px, pz + e) - terrain_height(px, pz - e)) / (2.0 * e);
            if (gx * gx + gz * gz).sqrt() > 0.6 {
                continue;
            }
            let species = (hash(cx, cz, salt + 80) as usize % self.tree_species) as u32;
            let yaw = hashf(cx, cz, salt + 40) * std::f32::consts::TAU;
            // Les arbres calculés (raytracer::trees) sortent à leur taille
            // réelle — chêne ~10 m, bouleau ~7 à 12 m : ±15 % suffit à
            // casser la répétition sans en faire des bonsaïs.
            let scale = 0.85 + hashf(cx, cz, salt + 60) * 0.3;
            // Enfoncé de 25 cm : le pied est posé à la hauteur du PIVOT,
            // sur une pente le côté aval flotterait.
            trees.push((
                species,
                glam::Mat4::from_translation(Vec3::new(px, -1.25 + hy, pz))
                    * glam::Mat4::from_rotation_y(yaw)
                    * glam::Mat4::from_scale(Vec3::splat(scale)),
            ));
        }
        trees
    }

    /// Déclare les cartes du SOL (couches du tableau de textures). À
    /// appeler AVANT la première génération.
    pub fn set_ground_maps(&mut self, maps: BrickMaps) {
        self.ground = maps;
    }

    /// L'ensemble résident autour d'un œil, trié (ordre DÉTERMINISTE :
    /// l'assemblage des attributs et des lampes en dépend).
    pub fn resident_around(eye: Vec3) -> Vec<(i32, i32)> {
        Self::resident_around_radius(eye, RESIDENT_RADIUS)
    }

    /// La même résidence, à rayon choisi — les tests d'ORACLE réduisent
    /// la scène (le brute force teste chaque triangle par rayon sous le
    /// TDR de Windows : 25 chunks avec l'herbe le dépassent).
    /// Le carré résident (12×12 chunks) autour d'une TUILE de coquille.
    pub fn resident_square_of_tile((sx, sz): (i32, i32)) -> Vec<(i32, i32)> {
        let tiles = (SHELL_TILE / CHUNK_SIZE) as i32; // 4 chunks par tuile
        let mut out = Vec::new();
        for z in (sz - 1) * tiles..(sz + 2) * tiles {
            for x in (sx - 1) * tiles..(sx + 2) * tiles {
                out.push((x, z));
            }
        }
        out
    }

    pub fn resident_around_radius(eye: Vec3, radius: i32) -> Vec<(i32, i32)> {
        // Rayon NÉGATIF : le monde OUVERT du viewer — un carré MOBILE
        // de 12×12 chunks (144 m) calé sur les TUILES DE 48 M de la
        // première coquille d'horizon, centré sur la tuile de l'œil.
        // L'alignement est la couture : le carré couvre exactement 3×3
        // tuiles de coquille, qui s'éclipsent sous lui — et ses bords
        // (les chunks L2, cellules de 2 m sur la même grille et la
        // même bande de relief que la coquille) coïncident au bit près
        // avec les cellules de coquille voisines. Le carré se recale
        // quand l'œil change de tuile ; il reste dans le domaine de la
        // coquille fine (±384 m) — au-delà, les chaînes sont un décor.
        if radius < 0 {
            return Self::resident_square_of_tile(shell_tile_of(eye));
        }
        let cx = (eye.x / CHUNK_SIZE).floor() as i32;
        let cz = (eye.z / CHUNK_SIZE).floor() as i32;
        let mut out = Vec::new();
        for z in cz - radius..=cz + radius {
            for x in cx - radius..=cx + radius {
                out.push((x, z));
            }
        }
        out
    }

    /// Le chunk (cx, cz), généré à la première demande puis mémoïsé.
    pub fn chunk(&mut self, cx: i32, cz: i32) -> Arc<Chunk> {
        if let Some(c) = self.cache.get(&(cx, cz)) {
            return c.clone();
        }
        let c = Arc::new(self.generate(cx, cz));
        self.cache.insert((cx, cz), c.clone());
        c
    }

    /// La recette d'un chunk. Tout vient du hachage des coordonnées —
    /// `&self` seulement : la même recette peut cuire sur n'importe quel
    /// thread, et deux cuissons du même chunk sont identiques au bit près.
    pub fn generate(&self, cx: i32, cz: i32) -> Chunk {
        let origin = Vec3::new(cx as f32 * CHUNK_SIZE, -1.0, cz as f32 * CHUNK_SIZE);
        let mut solid = Vec::new();
        let mut lights = Vec::new();
        let (cube_verts, cube_idx) = crate::mesh::cube();

        // LE MONDE NU (RAYON_WORLD=terrain) : le terrain, et rien
        // d'autre — ni bunker, ni pylônes, ni bacs, ni flore, ni
        // arbres. La page blanche sur laquelle reposer de meilleurs
        // assets ; la démo complète reste le défaut (donc les tests).
        if !props_enabled() {
            let ring = cx.abs().max(cz.abs());
            // La vitrine (pylônes, lanternes, miroir) : sur le terrain nu
            // et sur Gap, autour du point d'apparition.
            if matches!(world_kind(), WorldKind::Terrain | WorldKind::Gap) {
                showcase(cx, cz, &mut solid, &mut lights);
            }
            // Gap : la place de fête (guirlandes, lampadaires…) — voir fete.
            if world_kind() == WorldKind::Gap {
                fete(cx, cz, &mut solid, &mut lights);
                hall(cx, cz, &mut solid);
            }
            return Chunk {
                solid,
                lights,
                flora: Vec::new(),
                // Les ARBRES, eux, restent : ce sont les nouveaux (le
                // pack v1), et c'est pour les voir qu'on a fait le
                // ménage. Une CLAIRIÈRE de deux chunks autour du spawn :
                // on ouvre le viewer dans une éclaircie, pas le nez dans
                // une couronne.
                // (Gap : la FORÊT a son propre semis, hors chunks — voir
                // raytracer::forest.)
                trees: if world_kind() == WorldKind::Displace
                    || world_kind() == WorldKind::Gap
                    || cx.abs().max(cz.abs()) <= 1
                {
                    Vec::new()
                } else {
                    self.sow_trees(cx, cz, origin, 2)
                },
                // (Gap est ouvert : du terrain partout.)
                terrain_lods: if ring > TERRAIN_RING && world_kind() != WorldKind::Gap {
                    [Vec::new(), Vec::new(), Vec::new()]
                } else {
                    [
                        terrain_patch(
                            origin,
                            CHUNK_SIZE,
                            48,
                            self.ground,
                            Some(&self.ground_disp),
                        ),
                        terrain_patch(origin, CHUNK_SIZE, 12, self.ground, None),
                        terrain_patch(origin, CHUNK_SIZE, 6, self.ground, None),
                    ]
                },
            };
        }

        // Le chunk du BUNKER : rien d'autre que la boîte close. Un cube
        // fermé (maillage étanche, sommets partagés) — pas six murs
        // assemblés, dont les coutures seraient autant de fissures
        // possibles. C'est le test qui doit trouver les fuites, pas la
        // géométrie qui doit les offrir.
        if (cx, cz) == BUNKER_CHUNK {
            let center = Vec3::from(BUNKER_CENTER);
            // Des murs ÉPAIS : deux coques emboîtées. Une feuille simple
            // fuit à l'échelle de l'ulp — un rayon sur ~10⁷ passe par la
            // couture entre deux triangles (mesuré : 2-3 pixels par
            // rendu, identiques dans les DEUX traversées). Avec 20 cm
            // d'épaisseur, la couture d'une coque donne sur la face
            // pleine de l'autre : le zéro strict redevient exigible.
            for half in [Vec3::new(2.8, 2.2, 2.8), Vec3::new(2.6, 2.0, 2.6)] {
                for tri in cube_idx.chunks(3) {
                    let p =
                        |i: u16| center + Vec3::from(cube_verts[i as usize].position) * half;
                    solid.push(
                        Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), [0.35, 0.34, 0.33], 0.04)
                            .with_roughness(0.8),
                    );
                }
            }
            // Le bunker vit désormais dans le monde marchable : il a un
            // sol comme les autres (la boîte close reste close — le
            // terrain dehors ne change rien au noir dedans).
            return Chunk {
                solid,
                lights,
                flora: Vec::new(),
                trees: Vec::new(),
                terrain_lods: [
                    terrain_patch(origin, CHUNK_SIZE, 48, self.ground, Some(&self.ground_disp)),
                    terrain_patch(origin, CHUNK_SIZE, 12, self.ground, None),
                    terrain_patch(origin, CHUNK_SIZE, 6, self.ground, None),
                ],
            };
        }

        // LE TERRAIN existe partout où l'on peut marcher (±384 m, le
        // domaine de la coquille fine) ; le MOBILIER (pylônes, flore,
        // arbres, lanternes) reste borné au monde de démo.
        let ring = cx.abs().max(cz.abs());
        if ring > TERRAIN_RING {
            return Chunk {
                solid,
                lights,
                flora: Vec::new(),
                trees: Vec::new(),
                terrain_lods: [Vec::new(), Vec::new(), Vec::new()],
            };
        }

        // LE TERRAIN, en trois GROUPES de détail EMBOÎTÉS : 48² (25 cm,
        // fonction pleine), 12² (1 m, bande 1 m), 6² (2 m, bande 2 m) —
        // le raytracer pose l'un des trois par distance, chaque frame.
        // Le niveau L2 vit sur LA MÊME grille et LA MÊME bande de
        // relief que la première coquille d'horizon : à la frontière du
        // carré mobile, la couture chunk↔coquille est exacte au bit
        // près. Entre chunks de même niveau la couture est exacte ;
        // entre niveaux, les jupes courtes couvrent les écarts de bande.
        let terrain_lods = [
            terrain_patch(origin, CHUNK_SIZE, 48, self.ground, Some(&self.ground_disp)),
            terrain_patch(origin, CHUNK_SIZE, 12, self.ground, None),
            terrain_patch(origin, CHUNK_SIZE, 6, self.ground, None),
        ];

        // LA GRANDE PRAIRIE (anneau 3 → tout le monde marchable) : un
        // semis DENSE en grille tremblée 5×5 — là où le sol est de
        // l'herbe (plaque du masque), plat (gradient doux), hors
        // flaques. Le TLAS n'en paie que les chunks RÉSIDENTS (le
        // carré mobile, ≤ 144) : la prairie peut couvrir les plaines
        // entières sans plafond. Hors du terrain de jeu ET hors de la
        // résidence réduite des tests (anneaux ≤ 2) : le brute force
        // des oracles ne la voit jamais.
        let mut prairie: Vec<(u32, glam::Mat4)> = Vec::new();
        if self.flora_variants > 0 && ring >= 3 {
            // 8×8 : la grille 5×5 faisait une steppe clairsemée (une
            // touffe par 5,8 m² — la capture d'Anthony, 2026-08-23
            // soir). 64 touffes par chunk = une par 2,25 m², ~9 000
            // instances TLAS sur le carré résident : sous le plafond
            // (16 384), et le coût GPU se mesure aux vues prairie.
            const GRID: u32 = 8;
            for gz in 0..GRID {
                for gx in 0..GRID {
                    let salt = 2000 + gz * GRID + gx;
                    // Les décalages de sel s'espacent de 64 (la taille
                    // de la grille) : deux cellules ne partagent jamais
                    // un tirage.
                    let px = origin.x
                        + (gx as f32 + 0.15 + hashf(cx, cz, salt) * 0.7)
                            * (CHUNK_SIZE / GRID as f32);
                    let pz = origin.z
                        + (gz as f32 + 0.15 + hashf(cx, cz, salt + 64) * 0.7)
                            * (CHUNK_SIZE / GRID as f32);
                    // De l'herbe seulement : plaque d'herbe du masque
                    // (jumeau du shader), hors flaque, pente douce.
                    let gmask = 0.7 * gnoise_cpu(px * 0.026, pz * 0.026)
                        + 0.3 * gnoise_cpu(px * 0.11, pz * 0.11);
                    if smoothstep(0.45, 0.75, gmask) > 0.4 {
                        continue; // plaque de terre
                    }
                    if gnoise_cpu(px * 0.35 + 37.0, pz * 0.35 + 91.0) > 0.66 {
                        continue; // zone de flaque
                    }
                    let e = 0.6;
                    let dx = terrain_height(px + e, pz) - terrain_height(px - e, pz);
                    let dz = terrain_height(px, pz + e) - terrain_height(px, pz - e);
                    if (dx * dx + dz * dz) / (4.0 * e * e) > 0.16 {
                        continue; // pente raide : la roche reste nue
                    }
                    let hy = terrain_height(px, pz);
                    let var = if self.prairie_variants.is_empty() {
                        ((hash(cx, cz, salt + 128) as usize) % self.flora_variants) as u32
                    } else {
                        self.prairie_variants
                            [(hash(cx, cz, salt + 128) as usize) % self.prairie_variants.len()]
                    };
                    let yaw = hashf(cx, cz, salt + 192) * std::f32::consts::TAU;
                    let scale = 1.8 + hashf(cx, cz, salt + 256) * 1.4;
                    prairie.push((
                        var as u32,
                        glam::Mat4::from_translation(Vec3::new(px, -1.0 + hy, pz))
                            * glam::Mat4::from_rotation_y(yaw)
                            * glam::Mat4::from_scale(Vec3::splat(scale)),
                    ));
                }
            }
        }

        if ring > DEMO_RING {
            return Chunk {
                solid,
                lights,
                flora: prairie,
                trees: Vec::new(),
                terrain_lods,
            };
        }
        let playfield = ring <= 1;

        // Une boîte posée au sol : le legos de tout le chunk.
        let push_box = |center: Vec3, half: Vec3, yaw: f32, albedo: [f32; 3],
                            steel: bool,
                            out: &mut Vec<Triangle>| {
            let rot = glam::Mat3::from_rotation_y(yaw);
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| {
                    center + rot * (Vec3::from(cube_verts[i as usize].position) * half)
                };
                let t = Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), albedo, 0.04);
                out.push(if steel {
                    t.metal(0.22)
                } else {
                    t.with_roughness(0.75)
                });
            }
        };

        // Les PYLÔNES : 2 à 4, sur une sous-grille 2×2 tremblée — jamais
        // au bord (une lanterne déportée doit rester dans son chunk).
        // TERRAIN DE JEU seulement : les collines et les montagnes
        // restent sauvages.
        let count = if playfield {
            2 + (hash(cx, cz, 1) % 3) as usize
        } else {
            0
        };
        for p in 0..count {
            let (gx, gz) = ((p % 2) as f32, (p / 2 % 2) as f32);
            let jx = hashf(cx, cz, 10 + p as u32) * 3.0 - 1.5;
            let jz = hashf(cx, cz, 20 + p as u32) * 3.0 - 1.5;
            let x = origin.x + 3.0 + gx * 6.0 + jx;
            let z = origin.z + 3.0 + gz * 6.0 + jz;
            let h = 2.5 + hashf(cx, cz, 30 + p as u32) * 3.0;
            let yaw = hashf(cx, cz, 40 + p as u32) * std::f32::consts::TAU;
            let steel = hash(cx, cz, 50 + p as u32) % 5 == 0;
            push_box(
                Vec3::new(x, -1.0 + h * 0.5, z),
                Vec3::new(0.30, h * 0.5, 0.30),
                yaw,
                if steel {
                    [0.60, 0.61, 0.65]
                } else {
                    [0.30, 0.29, 0.28]
                },
                steel,
                &mut solid,
            );
            // Une LANTERNE sur environ un pylône sur deux : un petit
            // panneau sous potence, déporté vers le centre du chunk.
            if hash(cx, cz, 60 + p as u32) % 2 == 0 {
                let center = origin + Vec3::new(CHUNK_SIZE * 0.5, 0.0, CHUNK_SIZE * 0.5);
                let toward =
                    (Vec3::new(center.x - x, 0.0, center.z - z)).normalize_or_zero();
                let c = Vec3::new(x, -1.0 + h * 0.62, z) + toward * 0.60;
                let warm = hash(cx, cz, 70 + p as u32) % 4 != 0;
                let tint: [f32; 3] = if warm {
                    [1.00, 0.62, 0.30]
                } else {
                    [0.72, 0.84, 1.00]
                };
                let power = 14.0 + hashf(cx, cz, 80 + p as u32) * 14.0;
                lights.push(QuadLight::new(
                    c + Vec3::new(-0.16, 0.0, -0.16),
                    Vec3::new(0.0, 0.0, 0.32),
                    Vec3::new(0.32, 0.0, 0.0),
                    [power * tint[0], power * tint[1], power * tint[2]],
                ));
            }
        }

        // Un BAC À EAU : quatre margelles de pierre et une nappe d'eau —
        // du verre en nappe mince (transmission) : le Fresnel fait les
        // REFLETS (rasant = miroir, aplomb = transparent), la réfraction
        // teinte et montre le damier du fond. Le sol global sert de
        // fond ; l'eau chevauche légèrement les margelles (aucune
        // couture d'epsilon entre nappe et pierre).
        let push_basin = |center_xz: Vec3, inner: f32, solid: &mut Vec<Triangle>| {
            let th = 0.16;
            let wall_h = 0.40;
            let stone = [0.38, 0.37, 0.36];
            let cx0 = center_xz.x;
            let cz0 = center_xz.z;
            for (dx, dz, hx, hz) in [
                (inner + th * 0.5, 0.0, th * 0.5, inner + th),
                (-(inner + th * 0.5), 0.0, th * 0.5, inner + th),
                (0.0, inner + th * 0.5, inner, th * 0.5),
                (0.0, -(inner + th * 0.5), inner, th * 0.5),
            ] {
                push_box(
                    Vec3::new(cx0 + dx, -1.0 + wall_h * 0.5, cz0 + dz),
                    Vec3::new(hx, wall_h * 0.5, hz),
                    0.0,
                    stone,
                    false,
                    solid,
                );
            }
            let y = -1.0 + wall_h - 0.12; // la nappe, 12 cm sous la margelle
            let r = inner + th * 0.5;
            let water = [0.62, 0.86, 0.88];
            let (a, b, c, d) = (
                Vec3::new(cx0 - r, y, cz0 - r),
                Vec3::new(cx0 + r, y, cz0 - r),
                Vec3::new(cx0 + r, y, cz0 + r),
                Vec3::new(cx0 - r, y, cz0 + r),
            );
            solid.push(Triangle::flat(a, b, c, water, 0.02).water());
            solid.push(Triangle::flat(a, c, d, water, 0.02).water());
        };
        // Un chunk sur huit en porte un ; le chunk du SPAWN en a un
        // GARANTI (Anthony veut voir l'eau sans chercher). Sa position
        // est retenue : l'herbe ne pousse pas dans l'eau.
        let mut basin: Option<(Vec3, f32)> = None;
        if (cx, cz) == (0, 0) {
            let c = origin + Vec3::new(9.0, 0.0, 9.0);
            push_basin(c, 1.2, &mut solid);
            basin = Some((c, 1.2));
        } else if playfield && hash(cx, cz, 14) % 8 == 0 {
            let bx = origin.x + 4.0 + hashf(cx, cz, 15) * 4.0;
            let bz = origin.z + 4.0 + hashf(cx, cz, 16) * 4.0;
            let inner = 1.0 + hashf(cx, cz, 17) * 0.8;
            push_basin(Vec3::new(bx, 0.0, bz), inner, &mut solid);
            basin = Some((Vec3::new(bx, 0.0, bz), inner));
        }

        // L'HERBE : trois foyers par chunk, un VRAI tapis — une dizaine
        // de bouquets qui se CHEVAUCHENT dans un disque de 2 m (Anthony :
        // « de l'herbe dense !! », pas des souches éparses). Variante,
        // cap et taille hachés ; jamais dans l'eau du bac. Le chunk
        // n'émet que des INSTANCES (variante, matrice) : les triangles
        // vivent une seule fois chez le raytracer, le TLAS fait le
        // reste — même semis exactement qu'à l'époque cuite (mêmes
        // hachages, mêmes transformations).
        let mut flora: Vec<(u32, glam::Mat4)> = Vec::new();
        if self.flora_variants > 0 && ring <= 2 {
            for cl in 0..3u32 {
                let fx = origin.x + 2.4 + hashf(cx, cz, 100 + cl) * 7.2;
                let fz = origin.z + 2.4 + hashf(cx, cz, 110 + cl) * 7.2;
                let count = 10 + (hash(cx, cz, 120 + cl) % 3) as u32;
                for k in 0..count {
                    let salt = 130 + cl * 40 + k;
                    let ang = hashf(cx, cz, salt) * std::f32::consts::TAU;
                    let rad = hashf(cx, cz, salt + 200).sqrt() * 1.8;
                    let px = fx + ang.cos() * rad;
                    let pz = fz + ang.sin() * rad;
                    if let Some((c, inner)) = basin {
                        let d = Vec3::new(px - c.x, 0.0, pz - c.z).length();
                        if d < inner + 0.7 {
                            continue;
                        }
                    }
                    // L'herbe ÉPOUSE le terrain — mais pas les pentes
                    // raides ni les hauteurs (les collines restent nues,
                    // la roche encore plus).
                    let hy = terrain_height(px, pz);
                    if hy > 1.2 {
                        continue;
                    }
                    // Même liste admise que la prairie : les nappes
                    // denses s'auto-ombrent en noir partout, le jardin
                    // n'y échappe pas (capture d'Anthony au pied des
                    // pylônes, 2026-08-24).
                    let var = if self.prairie_variants.is_empty() {
                        ((hash(cx, cz, salt + 400) as usize) % self.flora_variants) as u32
                    } else {
                        self.prairie_variants
                            [(hash(cx, cz, salt + 400) as usize) % self.prairie_variants.len()]
                    };
                    let yaw = hashf(cx, cz, salt + 600) * std::f32::consts::TAU;
                    let scale = 2.0 + hashf(cx, cz, salt + 800) * 1.2;
                    flora.push((
                        var as u32,
                        glam::Mat4::from_translation(Vec3::new(px, -1.0 + hy, pz))
                            * glam::Mat4::from_rotation_y(yaw)
                            * glam::Mat4::from_scale(Vec3::splat(scale)),
                    ));
                }
            }
        }
        // La grande prairie des anneaux 3-4 rejoint la flore du chunk
        // (au-delà de DEMO_RING, elle est déjà partie plus haut).
        flora.extend(prairie);

        // Les ARBRES : clairsemés, anneaux 2-4 seulement — hors du
        // terrain de jeu, et surtout hors de la résidence réduite des
        // tests (l'oracle brute force paierait ~28k triangles par
        // arbre). Ils habitent les PENTES : la barrière n'est pas une
        // altitude mais la raideur — un pied d'arbre posé sur une crête
        // flotterait d'un côté. Des matrices seules : le raytracer élit
        // le niveau de détail par instance, chaque frame.
        let trees: Vec<(u32, glam::Mat4)> = if (2..=4).contains(&ring) {
            self.sow_trees(cx, cz, origin, 3)
        } else {
            Vec::new()
        };

        // (La ruine de briques tessellée a vécu : les murs Megascans —
        // le bâtiment glTF — suffisent, et la subdivision coûtait des
        // secondes au démarrage pour un pan de mur.)

        // Un CUBE D'OR un chunk sur huit ; un BLOC DE VERRE (avec son
        // accent de couleur derrière) sur un autre huitième — sur le
        // terrain de jeu seulement.
        let relic = if playfield { hash(cx, cz, 6) % 8 } else { 99 };
        let rx = origin.x + 4.0 + hashf(cx, cz, 7) * 4.0;
        let rz = origin.z + 4.0 + hashf(cx, cz, 8) * 4.0;
        if relic == 3 {
            const OR: [f32; 3] = [1.00, 0.77, 0.34];
            let s = 0.45 + hashf(cx, cz, 9) * 0.3;
            let yaw = hashf(cx, cz, 11) * std::f32::consts::TAU;
            let rot = glam::Mat3::from_rotation_y(yaw);
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| {
                    Vec3::new(rx, -1.0 + s, rz)
                        + rot * (Vec3::from(cube_verts[i as usize].position) * s)
                };
                solid.push(
                    Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), OR, 0.0).metal(0.35),
                );
            }
            // Sa braise, au pied.
            lights.push(QuadLight::new(
                Vec3::new(rx - 0.45, -0.95, rz - 0.15),
                Vec3::new(0.40, 0.0, 0.20),
                Vec3::new(0.0, 0.22, 0.0),
                [6.5, 1.4, 0.5],
            ));
        } else if relic == 5 {
            let yaw = hashf(cx, cz, 12) * std::f32::consts::TAU;
            let rot = glam::Mat3::from_rotation_y(yaw);
            let half = Vec3::new(0.45, 0.95, 0.45);
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| {
                    Vec3::new(rx, -1.0 + half.y, rz)
                        + rot * (Vec3::from(cube_verts[i as usize].position) * half)
                };
                solid.push(
                    Triangle::flat(
                        p(tri[0]),
                        p(tri[1]),
                        p(tri[2]),
                        [0.92, 0.98, 0.96],
                        0.0,
                    )
                    .glass(),
                );
            }
            // L'accent derrière le verre : la teinte est hachée aussi.
            let hue = hashf(cx, cz, 13);
            let accent = [
                1.2 + 6.0 * (1.0 - hue),
                2.6,
                1.2 + 6.0 * hue,
            ];
            lights.push(QuadLight::new(
                Vec3::new(rx + 0.30, -0.92, rz - 0.65),
                Vec3::new(0.0, 0.28, 0.0),
                Vec3::new(-0.50, 0.0, 0.25),
                accent,
            ));
        }

        Chunk {
            solid,
            lights,
            flora,
            trees,
            terrain_lods,
        }
    }

    /// Les couches de texture des briques (pour les tests).
    pub fn brick(&self) -> BrickMaps {
        self.brick
    }
}

/// Le CHARGEUR : la même recette, cuite sur un thread d'arrière-plan.
///
/// Au passage d'une frontière, cinq chunks naissent d'un coup ; les
/// générer dans la frame, c'est un à-coup senti à la manette. Le chargeur
/// reçoit les demandes, cuit ailleurs, et livre quand c'est prêt — la
/// frame assemble ce qu'elle A, l'horizon se remplit une frame plus tard.
///
/// Le déterminisme du monde rend le chemin BLOQUANT trivial : `get_now`
/// cuit sur place, et si le thread livre plus tard le même chunk, les
/// deux copies sont identiques au bit près — aucune course possible.
pub struct ChunkLoader {
    gen: Arc<World>,
    req_tx: std::sync::mpsc::Sender<(i32, i32)>,
    res_rx: std::sync::mpsc::Receiver<((i32, i32), Arc<Chunk>)>,
    /// Les demandes en vol (envoyées, pas encore livrées).
    pending: std::collections::HashSet<(i32, i32)>,
    /// Les chunks livrés — la mémoïse que `World.cache` tenait avant.
    ready: HashMap<(i32, i32), Arc<Chunk>>,
}

impl ChunkLoader {
    pub fn new(gen: World) -> Self {
        let gen = Arc::new(gen);
        let (req_tx, req_rx) = std::sync::mpsc::channel::<(i32, i32)>();
        let (res_tx, res_rx) = std::sync::mpsc::channel();
        // PLUSIEURS fournils : au passage d'une tuile de 48 m, le carré
        // mobile réclame ~48 chunks d'un coup — un seul thread les
        // cuisait en file (des secondes de carré incomplet). La recette
        // étant pure (`&self`, déterministe au bit près), les cuissons
        // se partagent sans autre précaution qu'un tour de rôle sur la
        // file des demandes.
        let req_rx = Arc::new(std::sync::Mutex::new(req_rx));
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(2)
            .clamp(2, 6);
        for w in 0..workers {
            let rx = req_rx.clone();
            let tx = res_tx.clone();
            let worker = gen.clone();
            std::thread::Builder::new()
                .name(format!("chunk-loader-{w}"))
                .spawn(move || loop {
                    let key = { rx.lock().expect("file chunk-loader").recv() };
                    let Ok((cx, cz)) = key else { break };
                    let chunk = Arc::new(worker.generate(cx, cz));
                    if tx.send(((cx, cz), chunk)).is_err() {
                        break; // le raytracer est parti : plus personne à livrer
                    }
                })
                .expect("thread chunk-loader");
        }
        Self {
            gen,
            req_tx,
            res_rx,
            pending: std::collections::HashSet::new(),
            ready: HashMap::new(),
        }
    }

    /// Récolte les livraisons du thread. À appeler chaque frame.
    pub fn drain(&mut self) {
        while let Ok((key, chunk)) = self.res_rx.try_recv() {
            self.pending.remove(&key);
            self.ready.insert(key, chunk);
        }
    }

    /// ÉVICTION de la mémoïse : le monde ouvert se marche — sans borne,
    /// une promenade d'un kilomètre accumule des centaines de chunks
    /// cuits (~1 Mo chacun). On garde ceux d'un voisinage large autour
    /// de l'œil (les revenir est gratuit : la recette est déterministe).
    pub fn evict_far(&mut self, eye: Vec3, keep_radius: f32) {
        let r = (keep_radius / CHUNK_SIZE).ceil() as i32;
        let cx = (eye.x / CHUNK_SIZE).floor() as i32;
        let cz = (eye.z / CHUNK_SIZE).floor() as i32;
        self.ready
            .retain(|&(x, z), _| (x - cx).abs() <= r && (z - cz).abs() <= r);
    }

    /// Demande une cuisson en arrière-plan — sans effet si le chunk est
    /// déjà prêt ou déjà en vol.
    pub fn request(&mut self, key: (i32, i32)) {
        if self.ready.contains_key(&key) || self.pending.contains(&key) {
            return;
        }
        self.pending.insert(key);
        let _ = self.req_tx.send(key);
    }

    /// Le chunk, s'il est livré.
    pub fn get(&self, key: (i32, i32)) -> Option<&Arc<Chunk>> {
        self.ready.get(&key)
    }

    /// Le chemin BLOQUANT en LOT (tests, captures, toute première
    /// frame) : cuit tous les manquants d'un coup, répartis sur les
    /// cœurs — la première image d'un carré de 144 chunks n'attend
    /// plus une file d'un seul thread.
    pub fn get_now_all(&mut self, keys: &[(i32, i32)]) {
        let missing: Vec<(i32, i32)> = keys
            .iter()
            .copied()
            .filter(|k| !self.ready.contains_key(k))
            .collect();
        if missing.is_empty() {
            return;
        }
        let gen = &self.gen;
        let next = std::sync::atomic::AtomicUsize::new(0);
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(missing.len());
        let done: Vec<((i32, i32), Arc<Chunk>)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..workers)
                .map(|_| {
                    s.spawn(|| {
                        let mut out = Vec::new();
                        loop {
                            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                            let Some(&(cx, cz)) = missing.get(i) else {
                                break;
                            };
                            out.push(((cx, cz), Arc::new(gen.generate(cx, cz))));
                        }
                        out
                    })
                })
                .collect();
            handles
                .into_iter()
                .flat_map(|h| h.join().expect("cuisson bloquante"))
                .collect()
        });
        for (k, c) in done {
            self.ready.insert(k, c);
        }
    }

    /// Le chemin BLOQUANT (tests, captures, toute première frame) :
    /// cuit sur place si absent. Voir l'en-tête pour l'absence de course.
    pub fn get_now(&mut self, key: (i32, i32)) -> Arc<Chunk> {
        if let Some(c) = self.ready.get(&key) {
            return c.clone();
        }
        let c = Arc::new(self.gen.generate(key.0, key.1));
        self.ready.insert(key, c.clone());
        c
    }

    /// Les couches de texture des briques (relais vers le générateur).
    pub fn brick(&self) -> BrickMaps {
        self.gen.brick()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_world() -> World {
        World::new(BrickMaps::default(), &crate::displace::HeightMap::flat())
    }

    /// Mêmes coordonnées, même chunk — au bit près. C'est le contrat qui
    /// rend le monde streamable ET testable.
    #[test]
    fn le_monde_est_deterministe() {
        let mut a = flat_world();
        let mut b = flat_world();
        for &(cx, cz) in &[(0, 0), (-3, 7), (12, -5)] {
            let ca = a.chunk(cx, cz);
            let cb = b.chunk(cx, cz);
            assert_eq!(ca.solid.len(), cb.solid.len());
            assert_eq!(ca.lights.len(), cb.lights.len());
            for (ta, tb) in ca.solid.iter().zip(cb.solid.iter()) {
                assert_eq!(ta.v0, tb.v0);
                assert_eq!(ta.albedo, tb.albedo);
            }
        }
    }

    /// Chaque chunk reste dans sa case (marge : une lanterne déportée).
    /// Un triangle qui déborde irait se faire ranger dans le BLAS d'un
    /// chunk mais éclairerait comme s'il vivait dans un autre.
    #[test]
    fn un_chunk_reste_dans_sa_case() {
        let mut w = flat_world();
        for &(cx, cz) in &[(0, 0), (5, -2), (-8, 3), (2, 9)] {
            let c = w.chunk(cx, cz);
            let (x0, z0) = (cx as f32 * CHUNK_SIZE, cz as f32 * CHUNK_SIZE);
            for t in c.geometry(0) {
                for v in [t.v0, t.v1, t.v2] {
                    assert!(
                        v[0] >= x0 - 0.01 && v[0] <= x0 + CHUNK_SIZE + 0.01,
                        "x = {} hors de [{x0}, {}] au chunk ({cx}, {cz})",
                        v[0],
                        x0 + CHUNK_SIZE
                    );
                    assert!(
                        v[2] >= z0 - 0.01 && v[2] <= z0 + CHUNK_SIZE + 0.01,
                        "z = {} hors du chunk ({cx}, {cz})",
                        v[2]
                    );
                }
            }
        }
    }

    /// Le chargeur livre exactement ce que la cuisson sur place produit :
    /// le thread d'arrière-plan n'a pas de recette à lui.
    #[test]
    fn le_chargeur_livre_le_meme_monde() {
        let mut loader = ChunkLoader::new(flat_world());
        let keys = [(0, 0), (-3, 7), (12, -5)];
        for &k in &keys {
            loader.request(k);
        }
        let reference = flat_world();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        for &k in &keys {
            let delivered = loop {
                loader.drain();
                if let Some(c) = loader.get(k) {
                    break c.clone();
                }
                assert!(std::time::Instant::now() < deadline, "chunk {k:?} jamais livré");
                std::thread::yield_now();
            };
            let baked = reference.generate(k.0, k.1);
            assert_eq!(delivered.solid.len(), baked.solid.len());
            assert_eq!(delivered.lights.len(), baked.lights.len());
            for (ta, tb) in delivered.solid.iter().zip(baked.solid.iter()) {
                assert_eq!(ta.v0, tb.v0);
                assert_eq!(ta.albedo, tb.albedo);
            }
        }
        // Et le chemin bloquant rend la MÊME copie que la livraison.
        let now = loader.get_now(keys[0]);
        assert!(Arc::ptr_eq(&now, loader.get(keys[0]).unwrap()));
    }

    /// L'ensemble résident : 5 × 5 centré sur la case de l'œil, dans un
    /// ordre stable (l'assemblage des attributs en dépend).
    #[test]
    fn la_residence_suit_l_oeil() {
        let r = World::resident_around(Vec3::new(0.5, 0.0, 0.5));
        assert_eq!(r.len(), 25);
        assert_eq!(r[0], (-2, -2));
        assert_eq!(r[24], (2, 2));
        let r2 = World::resident_around(Vec3::new(CHUNK_SIZE + 0.5, 0.0, 0.5));
        assert_eq!(r2[0], (-1, -2));
    }

    /// LA CAMÉRA QUI TOURNE ne doit pas déménager le monde. Le point
    /// d'apparition du banc est à 60 cm du coin de quatre tuiles de
    /// 48 m ; la caméra orbite jusqu'à 12 m autour du personnage. Sans
    /// hystérésis, un tour complet traverse les quatre tuiles et
    /// déclenche autant d'échanges de carré — 210 ms chacun, mesurés
    /// (« grosses lenteurs quand je bouge la caméra », 2026-08-24).
    #[test]
    fn tourner_la_camera_ne_change_pas_de_tuile() {
        let perso = Vec3::new(0.6, 0.0, 0.6);
        let mut nu = 0;
        let mut avec = 0;
        let mut tile = Some(shell_tile_of(perso));
        let mut brut = shell_tile_of(perso);
        for i in 0..360 {
            let a = i as f32 * std::f32::consts::TAU / 360.0;
            // Le pire cas : la molette au maximum (12 m).
            let eye = perso + Vec3::new(a.cos(), 0.0, a.sin()) * 12.0;
            let b = shell_tile_of(eye);
            if b != brut {
                nu += 1;
                brut = b;
            }
            let t = shell_tile_with_hysteresis(eye, tile);
            if Some(t) != tile {
                avec += 1;
            }
            tile = Some(t);
        }
        assert!(nu >= 4, "le tour devrait traverser plusieurs tuiles sans hystérésis (vu {nu})");
        assert_eq!(avec, 0, "l'hystérésis laisse encore {avec} échanges par tour de caméra");
    }

    /// Mais elle ne doit pas non plus COLLER : en marchant, on finit
    /// par changer de tuile — sinon le monde ne suivrait plus.
    #[test]
    fn marcher_loin_finit_par_changer_de_tuile() {
        let mut tile = Some(shell_tile_of(Vec3::ZERO));
        let start = tile;
        for i in 0..200 {
            let eye = Vec3::new(i as f32, 0.0, 0.0);
            tile = Some(shell_tile_with_hysteresis(eye, tile));
        }
        assert_ne!(tile, start, "le carré ne suit plus le joueur");
    }
}

/// LA VITRINE du monde nu : huit pylônes en cercle autour du point
/// d'apparition, chacun d'une matière que le moteur sait rendre — chrome
/// poli, or brossé, cuivre, verre, laque noire, plastique rouge, pierre,
/// acier — et chacun sa lanterne colorée sous potence, tournée vers le
/// centre ; plus un grand MIROIR plan derrière le cercle. De quoi voir
/// d'un coup d'œil les reflets nets et flous, la
/// réfraction, les ombres douces et la lumière colorée qui rebondit.
///
/// Chaque pylône appartient au chunk qui contient son pied (le cercle
/// est tourné de 22,5° pour qu'aucun pied ne tombe sur une frontière).
fn showcase(cx: i32, cz: i32, solid: &mut Vec<Triangle>, lights: &mut Vec<QuadLight>) {
    const RADIUS: f32 = 8.0;
    const HEIGHT: f32 = 3.4;
    let center = Vec3::new(
        crate::raytracer::CHARACTER_SPAWN[0],
        0.0,
        crate::raytracer::CHARACTER_SPAWN[2],
    );
    // (albedo, matière, teinte de la lanterne)
    #[derive(Clone, Copy)]
    enum Finish {
        Metal(f32),
        Glass,
        Gloss(f32),
    }
    let pylons: [([f32; 3], Finish, [f32; 3]); 8] = [
        ([0.95, 0.95, 0.96], Finish::Metal(0.02), [1.00, 0.55, 0.20]), // chrome, lanterne ambre
        ([1.00, 0.78, 0.34], Finish::Metal(0.28), [0.35, 0.60, 1.00]), // or brossé, bleu
        ([0.95, 0.64, 0.54], Finish::Metal(0.12), [0.30, 1.00, 0.55]), // cuivre, vert
        ([0.92, 0.97, 1.00], Finish::Glass, [1.00, 0.30, 0.65]),       // verre, magenta
        ([0.02, 0.02, 0.02], Finish::Gloss(0.04), [1.00, 0.95, 0.85]), // laque noire, blanc chaud
        ([0.70, 0.06, 0.05], Finish::Gloss(0.35), [0.25, 0.90, 1.00]), // plastique rouge, cyan
        ([0.42, 0.40, 0.37], Finish::Gloss(0.85), [1.00, 0.80, 0.25]), // pierre, jaune
        ([0.56, 0.57, 0.60], Finish::Metal(0.45), [0.65, 0.35, 1.00]), // acier, violet
    ];
    let (cube_verts, cube_idx) = crate::mesh::cube();
    let push_box = |c: Vec3, half: Vec3, yaw: f32, albedo: [f32; 3], finish: Finish, out: &mut Vec<Triangle>| {
        let rot = glam::Mat3::from_rotation_y(yaw);
        for tri in cube_idx.chunks(3) {
            let p = |i: u16| c + rot * (Vec3::from(cube_verts[i as usize].position) * half);
            let t = Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), albedo, 0.04);
            out.push(match finish {
                Finish::Metal(r) => t.metal(r),
                Finish::Glass => t.glass(),
                Finish::Gloss(r) => t.with_roughness(r),
            });
        }
    };
    for (k, (albedo, finish, tint)) in pylons.into_iter().enumerate() {
        let a = (k as f32 + 0.5) * std::f32::consts::TAU / 8.0;
        let (x, z) = (center.x + RADIUS * a.cos(), center.z + RADIUS * a.sin());
        if ((x / CHUNK_SIZE).floor() as i32, (z / CHUNK_SIZE).floor() as i32) != (cx, cz) {
            continue;
        }
        // Le pied enfoncé de 30 cm : sur une pente, l'aval ne flotte pas.
        let ground = -1.0 + terrain_height(x, z) - 0.3;
        let yaw = -a;
        let h = HEIGHT + 0.3;
        // Un socle de pierre sombre, le fût de la matière montrée.
        push_box(
            Vec3::new(x, ground + 0.25, z),
            Vec3::new(0.42, 0.25, 0.42),
            yaw,
            [0.16, 0.16, 0.17],
            Finish::Gloss(0.7),
            solid,
        );
        push_box(
            Vec3::new(x, ground + 0.5 + (h - 0.5) * 0.5, z),
            Vec3::new(0.26, (h - 0.5) * 0.5, 0.26),
            yaw,
            albedo,
            finish,
            solid,
        );
        // La potence, vers le centre, et la lanterne qui pend dessous.
        let toward = Vec3::new(center.x - x, 0.0, center.z - z).normalize_or_zero();
        let top = ground + h - 0.15;
        let arm = Vec3::new(x, top, z) + toward * 0.45;
        push_box(arm, Vec3::new(0.05, 0.05, 0.45), yaw + std::f32::consts::FRAC_PI_2, [0.08, 0.08, 0.09], Finish::Metal(0.4), solid);
        let lamp = Vec3::new(x, top - 0.08, z) + toward * 0.75;
        let power = 32.0;
        lights.push(QuadLight::new(
            lamp + Vec3::new(-0.18, 0.0, -0.18),
            Vec3::new(0.0, 0.0, 0.36),
            Vec3::new(0.36, 0.0, 0.0),
            [power * tint[0], power * tint[1], power * tint[2]],
        ));
    }

    // LE MIROIR : un grand panneau plan, métal poli à 98 % et rugosité
    // nulle — un vrai miroir de salle de bains, là où le chrome du
    // pylône n'offre qu'une face de 52 cm. Posé derrière le cercle, entre
    // la laque noire et le plastique rouge, face au centre : on s'y voit
    // dès l'apparition. Sur une diagonale, pour que le panneau entier
    // tienne dans un seul chunk.
    let a = 225.0f32.to_radians();
    let (x, z) = (center.x + 10.0 * a.cos(), center.z + 10.0 * a.sin());
    if ((x / CHUNK_SIZE).floor() as i32, (z / CHUNK_SIZE).floor() as i32) == (cx, cz) {
        let ground = -1.0 + terrain_height(x, z) - 0.3;
        // Le socle de pierre sombre, puis le panneau (mince dans le sens
        // du rayon, large de 2,4 m, haut de 2,6 m).
        push_box(
            Vec3::new(x, ground + 0.25, z),
            Vec3::new(0.2, 0.25, 1.3),
            -a,
            [0.16, 0.16, 0.17],
            Finish::Gloss(0.7),
            solid,
        );
        push_box(
            Vec3::new(x, ground + 0.5 + 1.3, z),
            Vec3::new(0.04, 1.3, 1.2),
            -a,
            [0.98, 0.98, 0.98],
            Finish::Metal(0.0),
            solid,
        );
    }
}

/// LA SALLE AUX RAYONS de Gap : une grande salle close (20 × 12 m, 7 m
/// sous plafond) à l'est de la place, pour VOIR les rayons de soleil.
/// Dehors, l'air clair est bien trop mince pour qu'un rayon se voie sur
/// quelques mètres ; ici, une FENTE verticale dans le mur est (côté
/// soleil du matin) lâche une lame de lumière dans une salle sombre et
/// POUSSIÉREUSE (voir hall_dust). La porte est dans le mur ouest.
const HALL_X: [f32; 2] = [36.0, 56.0];
const HALL_Z: [f32; 2] = [-6.0, 6.0];
const HALL_HEIGHT: f32 = 7.0;
pub(crate) const HALL_WALL: f32 = 0.4;

/// Le plancher de la salle (y monde) et le bas de ses fondations : au-
/// dessus du point le plus haut du terrain sous elle, et sous le plus bas.
fn hall_levels() -> (f32, f32) {
    static LEVELS: std::sync::OnceLock<(f32, f32)> = std::sync::OnceLock::new();
    *LEVELS.get_or_init(|| {
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for i in 0..=20 {
            for j in 0..=12 {
                let x = HALL_X[0] - HALL_WALL + (HALL_X[1] - HALL_X[0] + 2.0 * HALL_WALL) * i as f32 / 20.0;
                let z = HALL_Z[0] - HALL_WALL + (HALL_Z[1] - HALL_Z[0] + 2.0 * HALL_WALL) * j as f32 / 12.0;
                let g = -1.0 + terrain_height(x, z);
                lo = lo.min(g);
                hi = hi.max(g);
            }
        }
        (hi + 0.1, lo - 0.6)
    })
}

/// La POUSSIÈRE de la salle (Gap) : la boîte intérieure (min, max) où
/// l'air est chargé — la grille de brume l'y ajoute.
pub fn hall_dust() -> Option<([f32; 3], [f32; 3])> {
    if world_kind() != WorldKind::Gap {
        return None;
    }
    let (floor, _) = hall_levels();
    Some((
        [HALL_X[0], floor, HALL_Z[0]],
        [HALL_X[1], floor + HALL_HEIGHT, HALL_Z[1]],
    ))
}

/// Les OUVERTURES de la salle (Gap), vues de l'intérieur : la porte
/// (ouest) puis la fente (est), chacune un rectangle (min, max) posé sur
/// la face INTÉRIEURE de son mur (x constant). La poussière ne reçoit le
/// ciel que par elles : la grille de brume les vise directement.
pub fn hall_openings() -> Option<[([f32; 3], [f32; 3]); 2]> {
    if world_kind() != WorldKind::Gap {
        return None;
    }
    let (floor, _) = hall_levels();
    Some([
        ([HALL_X[0], floor, -0.8], [HALL_X[0], floor + 2.6, 0.8]),
        ([HALL_X[1], floor + 0.8, -0.3], [HALL_X[1], floor + 6.2, 0.3]),
    ])
}

/// Les arbres de Gap laissent la salle et son côté soleil dégagés (une
/// couronne à l'est éteindrait la fente).
pub fn hall_clearing(x: f32, z: f32) -> bool {
    x > HALL_X[0] - 8.0 && x < HALL_X[1] + 45.0 && z > HALL_Z[0] - 20.0 && z < HALL_Z[1] + 30.0
}

fn hall(cx: i32, cz: i32, solid: &mut Vec<Triangle>) {
    let mine = |x: f32, z: f32| ((x / CHUNK_SIZE).floor() as i32, (z / CHUNK_SIZE).floor() as i32) == (cx, cz);
    let (cube_verts, cube_idx) = crate::mesh::cube();
    let (floor, foot) = hall_levels();
    let top = floor + HALL_HEIGHT;
    let plaster = [0.55, 0.52, 0.47];
    let wood = [0.36, 0.25, 0.16];
    // Une boîte alignée de `a` à `b`, découpée en modules d'au plus 2 m
    // (chacun dans le chunk de son centre) ; les modules débordent de
    // 2 cm sur leurs voisins : pas de jour entre deux.
    let mut block = |a: Vec3, b: Vec3, albedo: [f32; 3], out: &mut Vec<Triangle>| {
        let n = |l: f32| (l / 2.0).ceil().max(1.0) as usize;
        let (nx, nz) = (n(b.x - a.x), n(b.z - a.z));
        for i in 0..nx {
            for k in 0..nz {
                let lo = Vec3::new(
                    a.x + (b.x - a.x) * i as f32 / nx as f32,
                    a.y,
                    a.z + (b.z - a.z) * k as f32 / nz as f32,
                );
                let hi = Vec3::new(
                    a.x + (b.x - a.x) * (i + 1) as f32 / nx as f32,
                    b.y,
                    a.z + (b.z - a.z) * (k + 1) as f32 / nz as f32,
                );
                let c = (lo + hi) * 0.5;
                if !mine(c.x, c.z) {
                    continue;
                }
                let half = (hi - lo) * 0.5 + Vec3::splat(0.02);
                for tri in cube_idx.chunks(3) {
                    let p = |j: u16| c + Vec3::from(cube_verts[j as usize].position) * half;
                    out.push(Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), albedo, 0.04).with_roughness(0.9));
                }
            }
        }
    };
    let (x0, x1, z0, z1, w) = (HALL_X[0], HALL_X[1], HALL_Z[0], HALL_Z[1], HALL_WALL);
    // Le plancher (sur ses fondations) et le toit.
    block(Vec3::new(x0, foot, z0), Vec3::new(x1, floor, z1), wood, solid);
    block(Vec3::new(x0 - w, top, z0 - w), Vec3::new(x1 + w, top + 0.3, z1 + w), plaster, solid);
    // Les murs nord et sud, pleins, coins compris.
    for (za, zb) in [(z0 - w, z0), (z1, z1 + w)] {
        block(Vec3::new(x0 - w, foot, za), Vec3::new(x1 + w, top, zb), plaster, solid);
    }
    // Un mur pignon (est ou ouest) percé d'une ouverture [oz0, oz1] ×
    // [oy0, oy1] : de part et d'autre, dessous, dessus.
    let mut gable = |xa: f32, xb: f32, oz: [f32; 2], oy: [f32; 2], out: &mut Vec<Triangle>| {
        block(Vec3::new(xa, foot, z0), Vec3::new(xb, top, oz[0]), plaster, out);
        block(Vec3::new(xa, foot, oz[1]), Vec3::new(xb, top, z1), plaster, out);
        if oy[0] > foot {
            block(Vec3::new(xa, foot, oz[0]), Vec3::new(xb, oy[0], oz[1]), plaster, out);
        }
        block(Vec3::new(xa, oy[1], oz[0]), Vec3::new(xb, top, oz[1]), plaster, out);
    };
    // La FENTE, côté soleil : 60 cm de large, de 0,8 m à 6,2 m de haut —
    // le soleil arrive de biais (~22°) dans un mur de 40 cm : il en passe
    // ~45 cm (à 25 cm, il n'en passait que 5).
    gable(x1, x1 + w, [-0.3, 0.3], [floor + 0.8, floor + 6.2], solid);
    // La PORTE, à l'ouest : 1,6 × 2,6 m, au ras du plancher.
    gable(x0 - w, x0, [-0.8, 0.8], [foot, floor + 2.6], solid);
    // Le seuil : une marche de bois devant la porte, jusqu'au terrain.
    block(Vec3::new(x0 - w - 1.2, foot, -0.8), Vec3::new(x0 - w, floor, 0.8), wood, solid);
}

/// LA PLACE DE FÊTE de Gap, autour du point d'apparition — une scène de
/// NUIT (Gap s'ouvre de nuit) pour éprouver les lumières multiples :
/// - huit MÂTS sur un cercle de 16 m, reliés par des GUIRLANDES qui
///   pendent en chaînette : huit sur le pourtour (ampoules de couleurs
///   alternées) et quatre en étoile au-dessus de la place (une couleur
///   chacune) ;
/// - six LAMPADAIRES à lumière chaude sur un cercle de 26 m ;
/// - un BRASERO orange au centre-sud ;
/// - deux ENSEIGNES au néon (magenta, cyan) sur leurs panneaux.
/// Chaque ampoule est une vraie lampe (un petit panneau émissif) : ~270
/// sources en tout, en plus des lanternes de la vitrine.
///
/// Comme la vitrine, chaque pièce appartient au chunk qui contient son
/// point de référence (pied, milieu de segment, ampoule).
fn fete(cx: i32, cz: i32, solid: &mut Vec<Triangle>, lights: &mut Vec<QuadLight>) {
    let mine = |x: f32, z: f32| ((x / CHUNK_SIZE).floor() as i32, (z / CHUNK_SIZE).floor() as i32) == (cx, cz);
    let ground = |x: f32, z: f32| -1.0 + terrain_height(x, z);
    let (cube_verts, cube_idx) = crate::mesh::cube();
    // Une poutre de `a` à `b`, de demi-épaisseur `r` (le fil, les mâts).
    let mut beam = |a: Vec3, b: Vec3, r: f32, albedo: [f32; 3], metal: bool, out: &mut Vec<Triangle>| {
        let d = b - a;
        let len = d.length();
        if len < 1e-4 {
            return;
        }
        let rot = glam::Quat::from_rotation_arc(Vec3::Y, d / len);
        let c = (a + b) * 0.5;
        let half = Vec3::new(r, len * 0.5, r);
        for tri in cube_idx.chunks(3) {
            let p = |i: u16| c + rot * (Vec3::from(cube_verts[i as usize].position) * half);
            let t = Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), albedo, 0.04);
            out.push(if metal { t.metal(0.35) } else { t.with_roughness(0.8) });
        }
    };
    // Une ampoule : un panneau de 9 cm tourné vers le bas.
    let bulb = |p: Vec3, colour: [f32; 3], power: f32, out: &mut Vec<QuadLight>| {
        let s = 0.09;
        out.push(QuadLight::new(
            p + Vec3::new(-s * 0.5, 0.0, -s * 0.5),
            Vec3::new(0.0, 0.0, s),
            Vec3::new(s, 0.0, 0.0),
            [colour[0] * power, colour[1] * power, colour[2] * power],
        ));
    };
    const PALETTE: [[f32; 3]; 6] = [
        [1.00, 0.15, 0.10], // rouge
        [0.20, 1.00, 0.25], // vert
        [0.20, 0.40, 1.00], // bleu
        [1.00, 0.80, 0.15], // jaune
        [1.00, 0.20, 0.85], // magenta
        [0.15, 0.95, 1.00], // cyan
    ];

    // Les MÂTS : 6 m, acier sombre.
    const RING: f32 = 16.0;
    const MAST: f32 = 6.0;
    let mast_top: Vec<Vec3> = (0..8)
        .map(|k| {
            let a = k as f32 * std::f32::consts::TAU / 8.0 + 0.2;
            let (x, z) = (RING * a.cos(), RING * a.sin());
            Vec3::new(x, ground(x, z) + MAST, z)
        })
        .collect();
    for top in &mast_top {
        if mine(top.x, top.z) {
            let foot = Vec3::new(top.x, top.y - MAST - 0.4, top.z);
            beam(foot, *top, 0.07, [0.06, 0.06, 0.07], true, solid);
        }
    }
    // Les GUIRLANDES : une chaînette de a à b, une ampoule tous les
    // ~0,8 m, le fil en segments.
    let mut garland = |a: Vec3, b: Vec3, colours: &[[f32; 3]], solid: &mut Vec<Triangle>, lights: &mut Vec<QuadLight>| {
        let span = Vec3::new(b.x - a.x, 0.0, b.z - a.z).length();
        let sag = 0.07 * span;
        let at = |t: f32| a.lerp(b, t) - Vec3::Y * (sag * 4.0 * t * (1.0 - t));
        let segs = (span / 0.8).round().max(2.0) as usize;
        for i in 0..segs {
            let (p, q) = (at(i as f32 / segs as f32), at((i + 1) as f32 / segs as f32));
            let m = (p + q) * 0.5;
            if mine(m.x, m.z) {
                beam(p, q, 0.012, [0.03, 0.03, 0.03], false, solid);
            }
            if i > 0 && mine(p.x, p.z) {
                // L'ampoule pend 6 cm sous le fil.
                bulb(p - Vec3::Y * 0.06, colours[i % colours.len()], 18.0, lights);
            }
        }
    };
    for k in 0..8 {
        garland(mast_top[k], mast_top[(k + 1) % 8], &PALETTE, solid, lights);
    }
    let singles: [[f32; 3]; 4] = [
        [1.00, 0.78, 0.45], // blanc chaud
        [0.25, 0.45, 1.00], // bleu
        [1.00, 0.30, 0.60], // rose
        [0.35, 1.00, 0.40], // vert
    ];
    for (n, k) in [0usize, 2, 4, 6].into_iter().enumerate() {
        // Un peu plus bas que le pourtour : les fils ne se touchent pas.
        let drop = Vec3::Y * (0.4 + 0.25 * n as f32);
        garland(mast_top[k] - drop, mast_top[(k + 3) % 8] - drop, &singles[n..n + 1], solid, lights);
    }

    // Les LAMPADAIRES : fût de 4,5 m, potence vers la place, lumière
    // chaude (sodium adouci).
    for k in 0..6 {
        let a = k as f32 * std::f32::consts::TAU / 6.0 + 0.5;
        let (x, z) = (26.0 * a.cos(), 26.0 * a.sin());
        if !mine(x, z) {
            continue;
        }
        let g = ground(x, z);
        let top = Vec3::new(x, g + 4.5, z);
        beam(Vec3::new(x, g - 0.3, z), top, 0.08, [0.10, 0.11, 0.12], true, solid);
        let toward = Vec3::new(-x, 0.0, -z).normalize();
        let head = top + toward * 0.9;
        beam(top, head, 0.04, [0.10, 0.11, 0.12], true, solid);
        let s = 0.45;
        lights.push(QuadLight::new(
            head - Vec3::Y * 0.08 + Vec3::new(-s * 0.5, 0.0, -s * 0.5),
            Vec3::new(0.0, 0.0, s),
            Vec3::new(s, 0.0, 0.0),
            [40.0, 26.0, 13.0],
        ));
    }

    // Le BRASERO : une vasque de pierre, et son feu (trois panneaux
    // orangés juste au-dessus).
    let (bx, bz) = (0.5, 4.5);
    if mine(bx, bz) {
        let g = ground(bx, bz);
        beam(Vec3::new(bx, g - 0.2, bz), Vec3::new(bx, g + 0.55, bz), 0.45, [0.12, 0.11, 0.10], false, solid);
        for (i, (dx, dz)) in [(-0.15f32, -0.1f32), (0.12, 0.05), (0.0, 0.15)].into_iter().enumerate() {
            let s = 0.32;
            let h = 0.62 + 0.12 * i as f32;
            lights.push(QuadLight::new(
                Vec3::new(bx + dx - s * 0.5, g + h, bz + dz - s * 0.5),
                Vec3::new(0.0, 0.0, s),
                Vec3::new(s, 0.0, 0.0),
                [30.0, 9.0, 1.5],
            ));
        }
    }

    // Le BASSIN : une cuve de pierre hors sol (on ne creuse pas le relief),
    // 3,4 m de côté, 52 cm d'EAU sur un fond en damier. Tout y est posé
    // pour que la RÉFRACTION se lise d'un coup d'œil : le damier se
    // déforme sous les ridules, trois perches plantées de biais se
    // « cassent » à la surface, et une lampe immergée éclaire la cuve
    // par dessous (la nuit, c'est elle qui montre le fond).
    let (px, pz) = (2.8, -4.2);
    if mine(px, pz) {
        let g = ground(px, pz);
        const INNER: f32 = 1.7;
        const WALL: f32 = 0.16;
        let stone = [0.34, 0.33, 0.32];
        let mut slab = |c: Vec3, half: Vec3, out: &mut Vec<Triangle>| {
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| c + Vec3::from(cube_verts[i as usize].position) * half;
                out.push(Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), stone, 0.04).with_roughness(0.85));
            }
        };
        // Les margelles, 70 cm au-dessus du sol, enfoncées de 50 cm.
        let (y0, y1) = (g - 0.5, g + 0.70);
        let (yc, yh) = ((y0 + y1) * 0.5, (y1 - y0) * 0.5);
        let o = INNER + WALL * 0.5;
        slab(Vec3::new(px + o, yc, pz), Vec3::new(WALL * 0.5, yh, INNER + WALL), solid);
        slab(Vec3::new(px - o, yc, pz), Vec3::new(WALL * 0.5, yh, INNER + WALL), solid);
        slab(Vec3::new(px, yc, pz + o), Vec3::new(INNER, yh, WALL * 0.5), solid);
        slab(Vec3::new(px, yc, pz - o), Vec3::new(INNER, yh, WALL * 0.5), solid);
        // Le fond : un damier de 8 × 8 carreaux, 6 cm au-dessus du sol.
        let floor = g + 0.06;
        let tile = 2.0 * INNER / 8.0;
        for i in 0..8 {
            for j in 0..8 {
                let (x0, z0) = (px - INNER + i as f32 * tile, pz - INNER + j as f32 * tile);
                let colour = if (i + j) % 2 == 0 { [0.86, 0.90, 0.92] } else { [0.06, 0.30, 0.58] };
                let (a, b, c, d) = (
                    Vec3::new(x0, floor, z0),
                    Vec3::new(x0 + tile, floor, z0),
                    Vec3::new(x0 + tile, floor, z0 + tile),
                    Vec3::new(x0, floor, z0 + tile),
                );
                // Normale vers le HAUT (a, c, b).
                solid.push(Triangle::flat(a, c, b, colour, 0.04).with_roughness(0.6));
                solid.push(Triangle::flat(a, d, c, colour, 0.04).with_roughness(0.6));
            }
        }
        // La nappe, 12 cm sous la margelle, normale vers le haut : c'est
        // elle qui dit au shader de quel côté de l'eau se trouve le rayon.
        // Elle mord de 8 cm dans les margelles (pas de couture).
        let surface = g + 0.58;
        let r = INNER + WALL * 0.5;
        let water = [0.70, 0.90, 0.92];
        let (a, b, c, d) = (
            Vec3::new(px - r, surface, pz - r),
            Vec3::new(px + r, surface, pz - r),
            Vec3::new(px + r, surface, pz + r),
            Vec3::new(px - r, surface, pz + r),
        );
        solid.push(Triangle::flat(a, c, b, water, 0.02).water());
        solid.push(Triangle::flat(a, d, c, water, 0.02).water());
        // Les PERCHES : plantées de biais, moitié dans l'eau — le bâton
        // qui se casse à la surface.
        for (fx, fz, tx, tz, colour) in [
            (-0.9f32, 0.6f32, -0.2f32, 1.1f32, [0.90f32, 0.10, 0.08]),
            (0.5, 0.9, 1.1, 0.3, [0.95, 0.80, 0.10]),
            (0.9, -0.7, 0.2, -1.2, [0.92, 0.92, 0.92]),
        ] {
            beam(
                Vec3::new(px + fx, floor, pz + fz),
                Vec3::new(px + tx, surface + 0.9, pz + tz),
                0.04,
                colour,
                false,
                solid,
            );
        }
        // La lampe immergée : un panneau de 40 cm posé au fond.
        let s = 0.4;
        lights.push(QuadLight::new(
            Vec3::new(px - s * 0.5, floor + 0.04, pz - s * 0.5),
            Vec3::new(0.0, 0.0, s),
            Vec3::new(s, 0.0, 0.0),
            [5.0, 11.0, 13.0],
        ));
    }

    // Les ENSEIGNES : un panneau sombre de 3 × 1 m sur deux pieds, et sa
    // bande de néon (2,4 × 0,14 m) tournée vers la place.
    for (a, colour) in [(2.0f32, [1.0f32, 0.15, 0.8]), (4.4, [0.1, 0.9, 1.0])] {
        let (x, z) = (21.0 * a.cos(), 21.0 * a.sin());
        if !mine(x, z) {
            continue;
        }
        let g = ground(x, z);
        let inward = Vec3::new(-x, 0.0, -z).normalize();
        let side = Vec3::new(-inward.z, 0.0, inward.x);
        let c = Vec3::new(x, g + 2.6, z);
        for s in [-1.3f32, 1.3] {
            let f = Vec3::new(x, g, z) + side * s;
            beam(f - Vec3::Y * 0.3, f + Vec3::Y * 3.1, 0.06, [0.08, 0.08, 0.09], true, solid);
        }
        // Le panneau : une poutre couchée, épaisse de 8 cm.
        beam(c - side * 1.5, c + side * 1.5, 0.5, [0.04, 0.04, 0.05], false, solid);
        // Le néon, 2 cm devant la face qui regarde la place.
        let front = c + inward * 0.52;
        for (dy, k) in [(0.22f32, 1.0f32), (-0.22, 0.6)] {
            lights.push(QuadLight::new(
                front - side * 1.2 + Vec3::Y * (dy - 0.07),
                side * 2.4,
                Vec3::Y * 0.14,
                [colour[0] * 60.0 * k, colour[1] * 60.0 * k, colour[2] * 60.0 * k],
            ));
        }
    }
}
