//! Du squelette à la surface : des tubes pour le bois, des plans pour les
//! feuilles.
//!
//! Ce qui sort est un [`Piece`] de `pz2_render::props`, le même que celui
//! d'un `.glb` déposé dans `assets/models` : le jeu n'a pas à savoir qu'un
//! arbre a été calculé et non dessiné. Deux matières — l'écorce et le
//! feuillage —, une troisième pour le banc seul, qui dessine les normales.
//!
//! ## Les tubes
//!
//! Chaque tige est un tube fait d'anneaux, un par nœud, et la question est
//! de savoir dans quel sens tourner chaque anneau. Le repère de Frenet n'est
//! pas défini sur un segment droit et se retourne à chaque changement de
//! courbure ; on suit donc le **repère à rotation minimale** de Wang, Jüttler,
//! Zheng et Liu (*Computation of rotation minimizing frames*, ACM TOG 2008),
//! par double réflexion : le côté d'un anneau est celui du précédent, réfléchi
//! deux fois pour suivre la tangente. C'est ce qui évite qu'un tube se vrille
//! et que sa texture tourne autour de lui.
//!
//! ## Les feuilles
//!
//! Un rectangle, **pivot au pied** : le premier bord est sur le pétiole, le
//! rectangle s'étend vers la pointe. Le sens de parcours est celui de wgpu —
//! trigonométrique vu du côté de la normale —, donc la face avant est bien la
//! face que la normale dit. Les coordonnées d'image sont posées pour une image
//! dont **la tige est en bas** : `v` vaut un au pied et zéro à la pointe.
//!
//! La normale portée par les sommets n'est pas tout à fait celle du plan :
//! elle est tirée vers la direction qui va du milieu de la couronne à la
//! feuille — voir `Tree::leaf_shade`. C'est ce que font SpeedTree et la
//! plupart des jeux : un feuillage de plans éclairé plan par plan scintille,
//! un feuillage éclairé comme une boule se lit comme une masse.
//!
//! ## Où la saison passe
//!
//! Une feuille est dessinée **là où la saison la met** — voir
//! [`crate::Season`] : sur sa brindille, couchée au sol sous l'arbre, ou pas
//! du tout. C'est le même rectangle dans les trois cas, donc un arbre d'hiver
//! ne pèse pas un triangle de plus que le même arbre d'été ; seule sa matière
//! change, et c'est ce qui sépare les quatre listes d'indices d'ici : le vert,
//! le sec, le tapis, et la feuille qui tombe.
//!
//! La **feuille qui tombe** est la seule chose de cette caisse qui bouge sans
//! qu'on refasse le maillage : elle est sortie à part, dans sa propre matière,
//! et c'est le nuanceur qui la fait descendre — voir `Part::flight` et
//! `props.wgsl`. On n'en sort que deux par arbre, et pour une raison qui n'est
//! pas le coût : le nuanceur déplace une matière d'un seul écart, donc deux
//! feuilles d'une même matière tomberaient collées l'une à l'autre.


use glam::Vec3;
use crate::props::{Part, Piece, PropVertex};

use crate::art::Art;
use crate::params::Look;
use crate::season::{Season, Where};
use crate::skeleton::{Leaf, Skeleton, Stem};

/// Combien de côtés a le tube d'une tige, par niveau. Le tronc en a douze,
/// une brindille trois : à la distance du jeu un tube de trois côtés se lit
/// rond dès qu'il fait moins de quatre pixels.
pub const SIDES: [usize; 4] = [12, 8, 5, 3];

/// Dans quel état on prend la plante, et ce que le banc veut voir en plus.
///
/// Les deux dans le même paquet parce qu'ils arrivent par le même chemin et
/// au même moment : ce sont les entrées du maillage qui ne sont pas dans la
/// plante. Un arbre ne porte pas sa saison — il n'y a qu'un chêne, et c'est
/// le monde qui décide du mois où on le regarde.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Show {
    /// Sans les feuilles : le bois seul, pour lire la ramure.
    pub bare: bool,
    /// Des épingles jaunes sur chaque feuille, dans le sens de sa face. C'est
    /// le juge de paix du sens des feuilles.
    pub normals: bool,
    /// L'image des feuilles, quand on en donne une. À faux, le feuillage
    /// revient à des rectangles pleins : c'est là qu'on voit où sont vraiment
    /// les plans, et combien ils sont.
    pub art: bool,
    /// Où l'année en est, et donc ce qui reste de feuillage — voir
    /// [`Season`].
    pub season: Season,
}

impl Default for Show {
    /// L'arbre entier, avec son image, en plein été. C'est ce que le jeu
    /// voudra le plus souvent, et c'est l'arbre qu'il montrait avant qu'il y
    /// ait des saisons.
    fn default() -> Self {
        Self { bare: false, normals: false, art: true, season: Season::default() }
    }
}

/// À quelle hauteur le tapis de feuilles est posé, en mètres au-dessus du pied
/// de la plante.
///
/// Pas à zéro : un rectangle exactement dans le plan du sol se bat avec lui
/// pour la profondeur, et le tapis papillote d'un pixel sur l'autre. Un
/// centimètre suffit à trancher, et un centimètre ne se voit pas.
///
/// C'est le **pied** de la plante et non le bas de sa boîte : une branche
/// basse qui retombe passe sous zéro, et un tapis accroché au bas de la boîte
/// flotterait d'autant au-dessus de la terre. Ce qui pose la plante doit donc
/// poser son pied sur le sol — voir `pz2_editor::level::footprint`.
pub const FLOOR: f32 = 0.012;

/// L'épaisseur du tapis, en mètres : de quoi que deux feuilles qui se
/// recouvrent ne soient pas dans le même plan.
const THICK: f32 = 0.03;

/// De combien une feuille s'écarte du pied de sa brindille en tombant, en
/// fraction de la hauteur d'où elle tombe.
///
/// Un quart : une feuille lâchée à huit mètres se pose à deux mètres de
/// l'aplomb de sa branche. C'est ce qui étale le tapis un peu au-delà de la
/// couronne, au lieu d'en faire l'ombre exacte.
const SPREAD: f32 = 0.25;

/// Combien de feuilles d'un arbre sont en vol. Voir la note du haut de ce
/// fichier : deux, et chacune dans sa propre matière.
pub const FLIGHT: usize = 2;

/// Leurs graines, une par matière. Elles décident du rythme de la chute et du
/// tournoiement — voir `props.wgsl`. Jamais zéro : c'est ce qui dit d'une
/// matière qu'elle ne tombe pas.
const FLIGHT_SEEDS: [f32; FLIGHT] = [0.21, 0.68];

/// De combien la chute est plus rare **hors de la saison des feuilles**.
///
/// Un arbre lâche une feuille toutes les demi-minutes en octobre, et c'est ce
/// qu'on veut voir ; le même rythme en juillet ferait pleuvoir les feuilles
/// sur une rue d'été. Dix : une feuille par quart d'heure et par arbre, ce qui
/// se remarque une fois et ne s'explique pas.
const QUIET: f32 = 10.0;

/// Les matières d'une plante, dans l'ordre où [`mesh`] les sort. Ce qui tient
/// un rang doit pouvoir le nommer.
pub const BARK: usize = 0;
/// Les feuilles vertes encore sur la plante.
pub const GREEN: usize = 1;
/// Celles qui ont séché sans encore tomber.
pub const SERE: usize = 2;
/// Le tapis au sol.
pub const CARPET: usize = 3;
/// Les feuilles en vol : [`FLIGHT`] matières d'une feuille chacune, à partir
/// de ce rang-là.
pub const FLYING: usize = 4;
/// Les épingles du banc — voir [`Show::normals`].
pub const PINS: usize = FLYING + FLIGHT;
/// Combien de matières une plante porte en tout.
pub const PARTS: usize = PINS + 1;

/// De combien la couleur d'une feuille du tapis est plus sombre que celle
/// d'une feuille sèche restée sur l'arbre.
///
/// Ce qui est au sol est mouillé, piétiné et à l'ombre de ce qui reste :
/// un tapis de la couleur de l'automne se lit comme un autocollant orange
/// posé sur la terre.
const TRODDEN: f32 = 0.72;

/// La couleur des épingles. Jaune : ce n'est pas une couleur d'arbre.
const PIN: [f32; 4] = [1.0, 0.85, 0.2, 1.0];

/// Le maillage de cet arbre-là.
///
/// `art` porte les images de l'écorce et des feuilles, déjà décodées — voir
/// [`Art`]. Vide, les deux matières sortent de leur couleur, ce qui reste
/// lisible et ne demande aucun fichier.
///
/// Les images ne sont pas lues ici et ne le sont nulle part dans cette
/// caisse : c'est la règle de `pz2_render::props`, et un arbre doit pouvoir
/// se calculer sans disque.
pub fn mesh(skeleton: &Skeleton, look: &Look, show: Show, art: &Art) -> Piece {
    let mut vertices = Vec::new();
    let mut bark = Vec::new();
    let mut green = Vec::new();
    let mut sere = Vec::new();
    let mut carpet = Vec::new();
    let mut flights: Vec<Vec<u32>> = vec![Vec::new(); FLIGHT];
    let mut pins = Vec::new();

    let mut joints = Joints::new();
    for stem in &skeleton.stems {
        tube(stem, &mut vertices, &mut bark, &mut joints);
    }
    if !show.bare {
        let crown = skeleton.crown();
        let shade = look.leaf_shade.clamp(0.0, 1.0);
        let season = show.season;
        let flying = flying(skeleton, season);
        for (k, leaf) in skeleton.leaves.iter().enumerate() {
            // Une feuille en vol est déjà comptée : la laisser aussi dans le
            // feuillage la dessinerait deux fois, l'une accrochée et l'autre
            // en train de tomber.
            if let Some(rank) = flying.iter().position(|f| *f == Some(k)) {
                let leaf = flat(leaf);
                quad(&leaf, crown, shade, &mut vertices, &mut flights[rank]);
                continue;
            }
            let held = match season.place(leaf.shed) {
                Where::Gone => continue,
                Where::Down => {
                    let leaf = laid(leaf);
                    quad(&leaf, crown, shade, &mut vertices, &mut carpet);
                    if show.normals {
                        pin(&leaf, &mut vertices, &mut pins);
                    }
                    continue;
                }
                Where::Held => leaf,
            };
            let into = match season.dried(held.shed) {
                true => &mut sere,
                false => &mut green,
            };
            quad(held, crown, shade, &mut vertices, into);
            if show.normals {
                pin(held, &mut vertices, &mut pins);
            }
        }
    }

    let colour = |c: [f32; 3]| [c[0], c[1], c[2], 1.0];
    let dimmed = |c: [f32; 3]| [c[0] * TRODDEN, c[1] * TRODDEN, c[2] * TRODDEN, 1.0];
    let worn = |image: &Option<std::sync::Arc<crate::props::Picture>>| match show.art {
        true => image.clone(),
        false => None,
    };
    // Une feuille est une feuille : même image, même percement, même
    // rugosité, où qu'elle soit. Seule sa couleur dit la saison, et c'est
    // pour ça que ce sont des matières et non des maillages.
    let leafy = |indices: Vec<u32>, colour: [f32; 4]| Part {
        indices,
        texture: worn(&art.leaf),
        colour,
        // Percé à demi même sans image : c'est à ça que le nuanceur
        // reconnaît un feuillage et le fait frémir au vent, et l'image
        // blanche par défaut passe le seuil partout. Avec une image, c'est
        // ce seuil-là qui découpe la feuille dans son rectangle.
        cutout: 0.5,
        rough: 0.75,
        ..Part::default()
    };
    let mut parts = vec![
        Part {
            indices: bark,
            texture: worn(&art.bark),
            colour: colour(look.bark),
            rough: 0.92,
            ..Part::default()
        },
        leafy(green, colour(look.foliage)),
        leafy(sere, colour(look.dry)),
        // Le tapis ne frémit pas : le vent ne prend une feuille qu'à la
        // hauteur d'où elle pend — voir `wind_bend` dans `props.wgsl` —, et
        // celle-là est à un centimètre du sol.
        leafy(carpet, dimmed(look.dry)),
    ];
    for (rank, indices) in flights.into_iter().enumerate() {
        // Verte ou sèche, comme celles qui restent : une feuille ne change pas
        // de couleur en se détachant.
        let mut part = match show.season.dry > 0.35 {
            true => leafy(indices, colour(look.dry)),
            false => leafy(indices, colour(look.foliage)),
        };
        // La chute suit la saison : c'est quand les feuilles ont séché
        // qu'elles tombent, et le nuanceur n'a pas d'autre moyen de le savoir.
        let pace = 1.0 + (1.0 - show.season.dry.clamp(0.0, 1.0)) * (QUIET - 1.0);
        part.flight = [FLIGHT_SEEDS[rank], FLOOR, pace];
        parts.push(part);
    }
    parts.push(Part { indices: pins, colour: PIN, rough: 1.0, ..Part::default() });
    Piece { vertices, parts, sway: look.sway }
}

/// Les feuilles qu'on sort du feuillage pour les faire tomber : les
/// prochaines à lâcher, c'est-à-dire celles dont le rang de chute est le plus
/// haut parmi celles qui tiennent encore.
///
/// Les prochaines et non deux au hasard : ce sont celles qui ont séché, donc
/// celles dont la couleur est déjà celle d'une feuille morte. Une feuille
/// verte qui tombe en octobre se remarque.
///
/// `None` quand l'arbre n'a rien à donner : un arbre nu ne perd plus rien.
fn flying(skeleton: &Skeleton, season: Season) -> [Option<usize>; FLIGHT] {
    let mut best = [None; FLIGHT];
    if season.bare() {
        return best;
    }
    for (k, leaf) in skeleton.leaves.iter().enumerate() {
        if season.place(leaf.shed) != Where::Held {
            continue;
        }
        // Une insertion dans une liste de deux : le rang le plus haut devant.
        for slot in 0..FLIGHT {
            let higher = match best[slot] {
                None => true,
                Some(other) => leaf.shed > skeleton.leaves[other].shed,
            };
            if higher {
                best[slot..].rotate_right(1);
                best[slot] = Some(k);
                break;
            }
        }
    }
    best
}

/// La même feuille, couchée à plat, pointe dans une direction quelconque.
///
/// C'est la forme d'une feuille tombée, et c'est aussi celle qu'on donne à
/// une feuille en vol : elle finira au sol, et le nuanceur qui la fait
/// descendre ne sait que la déplacer — il ne peut pas la tourner à
/// l'atterrissage.
fn flat(leaf: &Leaf) -> Leaf {
    let turn = hash(leaf.at, 3) * std::f32::consts::TAU;
    Leaf { dir: Vec3::new(turn.cos(), turn.sin(), 0.0), normal: Vec3::Z, ..*leaf }
}

/// La même feuille, posée au sol sous sa brindille.
///
/// Le hasard vient de sa place et non d'un générateur promené dans le
/// maillage : un tapis doit être le même d'un calcul sur l'autre, et l'ordre
/// dans lequel on parcourt les feuilles n'a pas à décider où elles sont
/// tombées.
fn laid(leaf: &Leaf) -> Leaf {
    let flat = flat(leaf);
    // Autour du pied de sa brindille, d'autant plus loin qu'elle tombe de
    // haut. La racine carrée répartit à plat sur le disque : sans elle tout
    // s'entasse au milieu.
    let turn = hash(leaf.at, 11) * std::f32::consts::TAU;
    let away = hash(leaf.at, 17).sqrt() * SPREAD * leaf.at.z.max(0.0);
    let at = Vec3::new(
        leaf.at.x + turn.cos() * away,
        leaf.at.y + turn.sin() * away,
        FLOOR + hash(leaf.at, 23) * THICK,
    );
    Leaf { at, from: at, ..flat }
}

/// Un nombre entre zéro et un, tiré d'un point et d'un grain de sel.
/// Toujours le même pour le même point : c'est ce qu'on demande à un tapis.
///
/// Un brassage de bits et non le `sin(x) * 43758` des nuanceurs : celui-là ne
/// rend pas la même chose d'une machine à l'autre au dernier bit près, et un
/// tapis de feuilles est un maillage — on le compare dans les tests, et on
/// finira par le comparer d'une machine à l'autre.
pub(crate) fn hash(at: Vec3, salt: u32) -> f32 {
    let mut h = salt ^ 0x9e37_79b9;
    for v in [at.x, at.y, at.z] {
        h ^= v.to_bits();
        h = h.wrapping_mul(0x85eb_ca6b);
        h ^= h >> 13;
    }
    (h >> 8) as f32 / (1u32 << 24) as f32
}

/// Le tube d'une tige : un anneau par nœud, refermé à la pointe.
/// Les anneaux où une tige s'arrête pour qu'une fourche reparte, par la
/// position de leur centre : le repère du tube, les sommets et leurs
/// normales. Voir [`tube`].
pub(crate) type Joints = std::collections::HashMap<[u32; 3], (Vec3, Vec<Vec3>, Vec<Vec3>)>;

fn joint_key(at: Vec3) -> [u32; 3] {
    [at.x.to_bits(), at.y.to_bits(), at.z.to_bits()]
}

pub(crate) fn tube(stem: &Stem, vertices: &mut Vec<PropVertex>, indices: &mut Vec<u32>, joints: &mut Joints) {
    let n = stem.nodes.len();
    if n < 2 {
        return;
    }
    let foot = stem.foot;
    let rough = foot.lobes > 0 || foot.gnarl > 0.0;
    // Un contrefort veut au moins trois côtés pour lui : sa crête et ses deux
    // flancs. Sur douze côtés, cinq contreforts se liraient en pentagone.
    let sides = match rough {
        true => SIDES[0].max(foot.lobes as usize * 3).min(24),
        false => SIDES[(stem.level as usize).min(SIDES.len() - 1)],
    };
    let bumps = Bumps::of(stem);

    // Les tangentes : celle du segment qui suit, lissée avec celle qui précède
    // aux nœuds du milieu. Un anneau posé sur la tangente d'un seul segment
    // fait un pli à chaque coude.
    let mut tangents = Vec::with_capacity(n);
    for i in 0..n {
        let ahead = if i + 1 < n { stem.nodes[i + 1].at - stem.nodes[i].at } else { Vec3::ZERO };
        let behind = if i > 0 { stem.nodes[i].at - stem.nodes[i - 1].at } else { Vec3::ZERO };
        let t = (ahead.normalize_or_zero() + behind.normalize_or_zero()).normalize_or(Vec3::Z);
        tangents.push(t);
    }

    // Le repère à rotation minimale : le premier côté est quelconque, les
    // suivants s'en déduisent par double réflexion.
    let mut frames = Vec::with_capacity(n);
    // Un brin de fourche part de l'anneau où sa porteuse s'est arrêtée : il en
    // reprend le repère, pour que ses anneaux tournent comme les siens.
    let joined = joints.get(&joint_key(stem.nodes[0].at)).cloned();
    let mut r = match &joined {
        Some((frame, _, _)) => frame.reject_from_normalized(tangents[0]).normalize_or(tangents[0].any_orthonormal_vector()),
        None => tangents[0].any_orthonormal_vector(),
    };
    frames.push(r);
    for i in 0..n - 1 {
        let v1 = stem.nodes[i + 1].at - stem.nodes[i].at;
        let c1 = v1.length_squared();
        if c1 < 1e-12 {
            frames.push(r);
            continue;
        }
        let r_l = r - v1 * (2.0 / c1 * v1.dot(r));
        let t_l = tangents[i] - v1 * (2.0 / c1 * v1.dot(tangents[i]));
        let v2 = tangents[i + 1] - t_l;
        let c2 = v2.length_squared();
        r = if c2 < 1e-12 { r_l } else { r_l - v2 * (2.0 / c2 * v2.dot(r_l)) };
        r = r.reject_from_normalized(tangents[i + 1]).normalize_or(tangents[i + 1].any_orthonormal_vector());
        frames.push(r);
    }

    // Les anneaux. Un sommet de plus par tour pour la couture de l'image : le
    // dernier est au même endroit que le premier, avec `u` à un.
    let base_radius = stem.nodes[0].radius.max(1e-4);
    let around = std::f32::consts::TAU * base_radius;
    let mut along = 0.0;
    let mut rings = Vec::with_capacity(n);
    for i in 0..n {
        if i > 0 {
            along += stem.nodes[i].at.distance(stem.nodes[i - 1].at);
        }
        let (t, r) = (tangents[i], frames[i]);
        // (r, s, t) est direct : r × s = t.
        let s = t.cross(r);
        let node = stem.nodes[i];
        let rise = node.at.z - stem.nodes[0].at.z;
        rings.push(vertices.len() as u32);
        for j in 0..=sides {
            let a = std::f32::consts::TAU * j as f32 / sides as f32;
            let radial = r * a.cos() + s * a.sin();
            // L'angle est pris autour du monde et non du repère du tube : les
            // contreforts restent là où ils sont quand le tronc se penche.
            let heading = radial.y.atan2(radial.x);
            let swell = match rough {
                true => bumps.at(heading, rise),
                false => 1.0,
            };
            vertices.push(PropVertex {
                position: (node.at + radial * node.radius * swell).to_array(),
                normal: radial.to_array(),
                uv: [j as f32 / sides as f32, along / around],
            });
        }
    }

    // Un tube bosselé n'a plus la normale de son cercle : elle est refaite
    // sur la surface, sinon les contreforts sont éclairés comme un cylindre
    // et ne se voient qu'à la silhouette.
    if rough {
        let row = sides + 1;
        let at = |i: usize, j: usize| Vec3::from(vertices[rings[i] as usize + j].position);
        let mut normals = Vec::with_capacity(n * row);
        for i in 0..n {
            for j in 0..=sides {
                let (prev, next) = ((j + sides - 1) % sides, (j + 1) % sides);
                let around = at(i, next) - at(i, prev);
                let up = at((i + 1).min(n - 1), j) - at(i.saturating_sub(1), j);
                let radial = Vec3::from(vertices[rings[i] as usize + j].normal);
                let mut normal = around.cross(up).normalize_or(radial);
                if normal.dot(radial) < 0.0 {
                    normal = -normal;
                }
                normals.push(normal);
            }
        }
        for i in 0..n {
            for j in 0..=sides {
                vertices[rings[i] as usize + j].normal = normals[i * row + j].to_array();
            }
        }
    }

    // Et il en reprend les sommets eux-mêmes : son premier anneau **est** le
    // dernier de sa porteuse, point pour point. Deux anneaux calculés chacun
    // de son côté ne tombent jamais tout à fait ensemble — un repère tourné
    // de quelques degrés, un rayon au centième, un tronc bosselé qui
    // continue en brins ronds — et chaque écart est un jour dans l'écorce.
    if let Some((_, ring, normals)) = &joined {
        let theirs = ring.len().saturating_sub(1).max(1);
        for j in 0..=sides {
            let k = ((j as f32 * theirs as f32 / sides as f32).round() as usize).min(ring.len() - 1);
            let v = &mut vertices[rings[0] as usize + j];
            v.position = ring[k].to_array();
            v.normal = normals[k].to_array();
        }
    }
    if !stem.tip {
        let last = rings[n - 1] as usize;
        let ring = (0..=sides).map(|j| Vec3::from(vertices[last + j].position)).collect();
        let normals = (0..=sides).map(|j| Vec3::from(vertices[last + j].normal)).collect();
        joints.insert(joint_key(stem.nodes[n - 1].at), (frames[n - 1], ring, normals));
    }

    // Les faces, dans le sens trigonométrique vues de l'extérieur : le repère
    // étant direct, monter le long du tube et tourner de `r` vers `s` sont
    // les deux sens qu'il faut.
    for i in 0..n - 1 {
        let (lo, hi) = (rings[i], rings[i + 1]);
        for j in 0..sides as u32 {
            let (a, b) = (lo + j, lo + j + 1);
            let (c, d) = (hi + j, hi + j + 1);
            indices.extend_from_slice(&[a, b, d, a, d, c]);
        }
    }

    // La pointe, refermée si la tige y garde un rayon : un tube ouvert se voit
    // du dessus, et le jeu regarde du dessus.
    //
    // Et seulement si la tige finit vraiment là. Au départ d'une fourche, le
    // couvercle est plus large que les brins qui en repartent : il dépassait
    // tout autour du tronc, en dents de scie.
    let last = stem.nodes[n - 1];
    if stem.tip && last.radius > 0.002 {
        let t = tangents[n - 1];
        let centre = vertices.len() as u32;
        vertices.push(PropVertex {
            position: (last.at + t * last.radius * 0.5).to_array(),
            normal: t.to_array(),
            uv: [0.5, along / around],
        });
        let ring = rings[n - 1];
        for j in 0..sides as u32 {
            indices.extend_from_slice(&[centre, ring + j, ring + j + 1]);
        }
    }
}

/// Le relief d'un tronc : de combien son rayon est tiré, selon le côté et la
/// hauteur — voir [`crate::Foot`].
pub(crate) struct Bumps {
    foot: crate::Foot,
    /// Où chaque contrefort pointe, et de combien il sort par rapport aux
    /// autres. Tirés de la position du pied : le même arbre a les mêmes.
    pub(crate) lobes: Vec<(f32, f32)>,
    /// La largeur d'un contrefort, en radians.
    width: f32,
    seed: f32,
}

impl Bumps {
    pub(crate) fn of(stem: &Stem) -> Self {
        let foot = stem.foot;
        // Tirés du bout du tronc et non de son pied : le pied est toujours à
        // l'origine, le bout bouge avec la graine — deux chênes de graines
        // différentes n'ont pas les mêmes contreforts.
        let at = stem.nodes.last().map(|n| n.at).unwrap_or(Vec3::ZERO);
        let seed = hash(at, 7) * 100.0;
        let count = foot.lobes as usize;
        let lobes = (0..count)
            .map(|k| {
                let even = std::f32::consts::TAU * k as f32 / count as f32;
                // Ni tout à fait réguliers ni tout à fait égaux : cinq
                // contreforts identiques font une étoile.
                let jitter = (hash(at, 11 + k as u32) - 0.5) * std::f32::consts::TAU / count as f32 * 0.6;
                let size = 0.55 + hash(at, 31 + k as u32) * 0.7;
                (even + jitter + seed, size)
            })
            .collect();
        let width = std::f32::consts::PI / count.max(1) as f32 * 0.55;
        Self { foot, lobes, width, seed }
    }

    /// Ce par quoi multiplier le rayon, sur ce côté-là, à cette hauteur au
    /// dessus du pied.
    fn at(&self, heading: f32, rise: f32) -> f32 {
        let mut swell = 0.0;
        if !self.lobes.is_empty() && self.foot.depth > 0.0 {
            // L'effacement est plus rapide qu'une droite : un contrefort est
            // large au sol et n'est déjà plus qu'une nervure à mi-hauteur.
            let fade = (1.0 - rise / self.foot.rise.max(0.05)).clamp(0.0, 1.0).powf(1.8);
            for (toward, size) in &self.lobes {
                let off = angle_between(heading, *toward) / self.width;
                swell += size * (-off * off).exp();
            }
            swell *= self.foot.depth * fade;
        }
        if self.foot.gnarl > 0.0 {
            // Des bosses lentes, en tournant et en montant : deux ondes qui ne
            // se répètent pas au même pas, pour qu'aucun motif ne revienne.
            let s = self.seed;
            let wave = (3.0 * heading + 1.3 * rise + s).sin() * 0.6
                + (5.0 * heading - 2.1 * rise + s * 1.7).sin() * 0.4;
            swell += self.foot.gnarl * wave;
        }
        (1.0 + swell).max(0.3)
    }
}

/// L'écart entre deux angles, entre zéro et un demi-tour.
fn angle_between(a: f32, b: f32) -> f32 {
    let d = (a - b).rem_euclid(std::f32::consts::TAU);
    d.min(std::f32::consts::TAU - d)
}

/// Le plan d'une feuille : quatre sommets, deux triangles, pivot au pied.
///
/// `across` va de la gauche vers la droite de la feuille quand on la regarde
/// du côté de sa face avec la pointe en haut : c'est `dir × normal`. Les
/// sommets vont dans le sens trigonométrique vus de ce côté-là, donc la face
/// avant est le côté de la normale — voir les tests.
fn quad(leaf: &Leaf, crown: Vec3, shade: f32, vertices: &mut Vec<PropVertex>, indices: &mut Vec<u32>) {
    let across = leaf.dir.cross(leaf.normal).normalize_or(Vec3::X);
    let half = across * (leaf.width * 0.5);
    let tip = leaf.at + leaf.dir * leaf.length;
    let middle = leaf.at + leaf.dir * (leaf.length * 0.5);
    // La normale d'éclairage : celle du plan, tirée vers celle d'une boule
    // centrée sur la couronne. Jamais tournée vers le sol pour autant — une
    // feuille du bas de la couronne s'éclaire alors de côté, pas par-dessous.
    let mut outward = (middle - crown).normalize_or(leaf.normal);
    // Une feuille qui tourne le dos au milieu de la couronne : la direction
    // de la boule est derrière elle. On la renvoie de son côté par symétrie
    // sur son plan — c'est toujours « vers le dehors », mais du côté de la
    // face, et la normale d'éclairage reste de ce côté-là.
    let behind = outward.dot(leaf.normal);
    if behind < 0.0 {
        outward -= leaf.normal * (2.0 * behind);
    }
    let mut lit = leaf.normal.lerp(outward, shade.min(0.95)).normalize_or(leaf.normal);
    if lit.z < 0.0 {
        lit.z = 0.0;
        lit = lit.normalize_or(leaf.normal);
    }
    let lit = lit.to_array();
    let base = vertices.len() as u32;
    // Pied gauche, pied droit, pointe droite, pointe gauche. L'image se lit
    // la tige en bas : v vaut un au pied.
    let corners = [
        (leaf.at - half, [0.0, 1.0]),
        (leaf.at + half, [1.0, 1.0]),
        (tip + half, [1.0, 0.0]),
        (tip - half, [0.0, 0.0]),
    ];
    for (p, uv) in corners {
        vertices.push(PropVertex { position: p.to_array(), normal: lit, uv });
    }
    indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
}

/// Une épingle plantée au milieu de la feuille, dans le sens de sa face :
/// deux lames croisées pour qu'on la voie de partout.
fn pin(leaf: &Leaf, vertices: &mut Vec<PropVertex>, indices: &mut Vec<u32>) {
    let middle = leaf.at + leaf.dir * (leaf.length * 0.5);
    let head = middle + leaf.normal * (leaf.length * 0.6);
    let thick = (leaf.length * 0.04).max(0.002);
    let across = leaf.dir.cross(leaf.normal).normalize_or(Vec3::X);
    for wide in [leaf.dir, across] {
        let half = wide * thick;
        let base = vertices.len() as u32;
        let n = wide.cross(leaf.normal).normalize_or(Vec3::Z).to_array();
        for p in [middle - half, middle + half, head + half, head - half] {
            vertices.push(PropVertex { position: p.to_array(), normal: n, uv: [0.5, 0.5] });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
}

/// Un sol pour le banc : un carré gris posé à plat, et un quadrillage au
/// mètre par-dessus. Deux matières mélangées au fond, qui reçoivent l'ombre
/// sans en porter — voir `Part::blend`.
pub fn ground(half: f32) -> Piece {
    let mut vertices = Vec::new();
    let mut floor = Vec::new();
    let mut lines = Vec::new();
    let flat = |vertices: &mut Vec<PropVertex>, indices: &mut Vec<u32>, lo: Vec3, hi: Vec3| {
        let base = vertices.len() as u32;
        for p in [
            Vec3::new(lo.x, lo.y, lo.z),
            Vec3::new(hi.x, lo.y, lo.z),
            Vec3::new(hi.x, hi.y, lo.z),
            Vec3::new(lo.x, hi.y, lo.z),
        ] {
            vertices.push(PropVertex {
                position: p.to_array(),
                normal: [0.0, 0.0, 1.0],
                uv: [0.5, 0.5],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };
    flat(&mut vertices, &mut floor, Vec3::new(-half, -half, 0.0), Vec3::new(half, half, 0.0));
    let count = half.floor() as i32;
    let width = 0.012;
    for k in -count..=count {
        let x = k as f32;
        flat(&mut vertices, &mut lines, Vec3::new(x - width, -half, 0.002), Vec3::new(x + width, half, 0.002));
        flat(&mut vertices, &mut lines, Vec3::new(-half, x - width, 0.002), Vec3::new(half, x + width, 0.002));
    }
    Piece {
        vertices,
        parts: vec![
            Part { indices: floor, colour: [0.30, 0.31, 0.29, 1.0], blend: true, rough: 1.0, ..Part::default() },
            Part { indices: lines, colour: [0.16, 0.17, 0.16, 1.0], blend: true, rough: 1.0, ..Part::default() },
        ],
        sway: 0.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Tree;
    use crate::skeleton::grow;

    /// La normale géométrique d'un triangle, dans le sens de parcours de wgpu.
    fn facing(vertices: &[PropVertex], tri: &[u32]) -> Vec3 {
        let p = |i: u32| Vec3::from_array(vertices[i as usize].position);
        let (a, b, c) = (p(tri[0]), p(tri[1]), p(tri[2]));
        (b - a).cross(c - a).normalize_or_zero()
    }

    fn vertex_normal(vertices: &[PropVertex], tri: &[u32]) -> Vec3 {
        let n = |i: u32| Vec3::from_array(vertices[i as usize].normal);
        (n(tri[0]) + n(tri[1]) + n(tri[2])).normalize_or_zero()
    }

    /// Les quatre saisons d'un arbre : le nombre de rectangles ne bouge pas,
    /// c'est leur place qui change.
    ///
    /// C'est le test qui tient la promesse du haut de ce fichier. Un chêne
    /// d'hiver qui coûterait le double d'un chêne d'été ferait des saisons un
    /// luxe qu'on n'allumerait jamais.
    #[test]
    fn un_arbre_dhiver_coute_ce_que_coute_un_arbre_dete() {
        for k in 0..Tree::PRESETS.len() {
            let tree = Tree::preset(k);
            let skeleton = grow(&tree);
            let count = |year: f32| {
                let season = Season::of(year).kept(tree.evergreen);
                let show = Show { season, ..Show::default() };
                let piece = mesh(&skeleton, &tree.look(), show, &Art::default());
                let leaves = (GREEN..PARTS - 1)
                    .map(|p| piece.parts[p].indices.len() / 6)
                    .sum::<usize>();
                (piece.parts[BARK].indices.len(), leaves)
            };
            let (wood, summer) = count(0.05);
            let (again, winter) = count(0.62);
            assert_eq!(wood, again, "{} : le bois a changé avec la saison", tree.name);
            assert_eq!(summer, skeleton.leaves.len(), "{} : l'été perd des feuilles", tree.name);
            assert_eq!(winter, summer, "{} : {winter} feuilles l'hiver, {summer} l'été", tree.name);
        }
    }

    /// L'année déplace les feuilles : aux branches l'été, au sol l'hiver, et
    /// les deux en automne.
    #[test]
    fn lannee_couche_les_feuilles_au_sol() {
        let tree = Tree::oak();
        let skeleton = grow(&tree);
        let built = |year: f32| {
            let show = Show { season: Season::of(year), ..Show::default() };
            mesh(&skeleton, &tree.look(), show, &Art::default())
        };
        let count = |piece: &Piece, part: usize| piece.parts[part].indices.len() / 6;

        let summer = built(0.05);
        assert!(count(&summer, GREEN) > 100, "l'été n'a pas de feuilles vertes");
        assert_eq!(count(&summer, SERE), 0, "l'été a des feuilles sèches");
        assert_eq!(count(&summer, CARPET), 0, "l'été a un tapis");

        let autumn = built(0.42);
        assert!(count(&autumn, SERE) > 0, "l'automne ne roussit pas");
        assert!(count(&autumn, CARPET) > 0, "l'automne ne tombe pas");
        assert!(count(&autumn, GREEN) > 0, "l'automne a tout perdu d'un coup");

        let winter = built(0.62);
        assert_eq!(count(&winter, GREEN), 0, "l'hiver garde du vert");
        assert_eq!(count(&winter, SERE), 0, "l'hiver garde des feuilles");
        assert_eq!(count(&winter, CARPET), skeleton.leaves.len(), "l'hiver n'a pas tout au sol");

        let spring = built(0.95);
        assert!(count(&spring, GREEN) > 0, "le printemps ne reverdit pas");
        assert!(count(&spring, CARPET) < count(&winter, CARPET), "le tapis ne pourrit pas");
    }

    /// Le tapis est **couché au sol**, au pied de la plante, et à plat : c'est
    /// tout ce qu'on lui demande, et c'est aussi ce qui dit où le sol est.
    ///
    /// Au pied et non au bas de la boîte : ce qui pose la plante doit poser
    /// son pied sur la terre, sans quoi le tapis flotte de ce qu'une branche
    /// basse descend — voir [`FLOOR`].
    #[test]
    fn le_tapis_est_couche_au_pied_de_larbre() {
        let tree = Tree::oak();
        let skeleton = grow(&tree);
        let show = Show { season: Season::of(0.62), ..Show::default() };
        let piece = mesh(&skeleton, &tree.look(), show, &Art::default());
        let carpet = &piece.parts[CARPET].indices;
        assert!(!carpet.is_empty());
        let (lo, hi) = skeleton.bounds();
        let wide = (hi[0] - lo[0]).max(hi[1] - lo[1]);
        for tri in carpet.chunks(3) {
            // À plat : la normale d'éclairage regarde le ciel, la géométrie
            // aussi.
            assert!(facing(&piece.vertices, tri).z > 0.99, "une feuille du tapis est de travers");
            for i in tri {
                let p = Vec3::from_array(piece.vertices[*i as usize].position);
                assert!(p.z >= FLOOR, "une feuille du tapis est sous le sol : {p}");
                assert!(p.z <= FLOOR + THICK, "une feuille du tapis flotte : {p}");
                // Sous l'arbre, à ce que le vent l'écarte près : un tapis qui
                // s'en irait à dix mètres ne serait plus le sien.
                let away = Vec3::new(p.x, p.y, 0.0).length();
                assert!(away < wide, "une feuille est tombée à {away:.1} m du tronc");
            }
        }
    }

    /// La feuille qui tombe est sortie à part, une par matière, couchée à
    /// plat, et sa matière porte de quoi la faire descendre.
    #[test]
    fn la_feuille_qui_tombe_est_seule_dans_sa_matiere() {
        let tree = Tree::oak();
        let skeleton = grow(&tree);
        let piece = mesh(&skeleton, &tree.look(), Show::default(), &Art::default());
        for rank in FLYING..PINS {
            let part = &piece.parts[rank];
            assert_eq!(part.indices.len(), 6, "la matière {rank} ne porte pas une feuille");
            assert!(part.flight[0] > 0.0, "la matière {rank} ne tombe pas");
            assert_eq!(part.flight[1], FLOOR, "elle ne se pose pas sur le tapis");
            // En plein été, la chute est rare : voir `QUIET`.
            assert_eq!(part.flight[2], QUIET, "une feuille d'été tombe au rythme d'octobre");
            // À plat : le nuanceur ne sait que la déplacer, donc elle doit
            // déjà être dans la position où elle atterrit.
            assert!(facing(&piece.vertices, &part.indices[..3]).z > 0.99);
            // Et ses quatre coins sont à la même hauteur, sans quoi la chute
            // étirerait le rectangle — voir `leaf_fall` dans `props.wgsl`.
            let z = |i: usize| piece.vertices[part.indices[i] as usize].position[2];
            for i in 1..6 {
                assert!((z(i) - z(0)).abs() < 1e-5, "ses coins ne sont pas à la même hauteur");
            }
        }
        // Deux graines différentes : deux feuilles qui tomberaient au même
        // rythme tomberaient ensemble, et on verrait le truc.
        assert_ne!(piece.parts[FLYING].flight[0], piece.parts[FLYING + 1].flight[0]);
        // En automne, elles tombent au rythme de l'automne.
        let autumn = Show { season: Season::of(0.45), ..Show::default() };
        let falling = mesh(&skeleton, &tree.look(), autumn, &Art::default());
        let pace = falling.parts[FLYING].flight[2];
        assert!(pace < 1.2, "l'automne ne presse pas la chute : {pace}");
        // Un arbre nu n'en lâche aucune.
        let winter = Show { season: Season::of(0.62), ..Show::default() };
        let bare = mesh(&skeleton, &tree.look(), winter, &Art::default());
        for rank in FLYING..PINS {
            assert!(bare.parts[rank].indices.is_empty(), "un arbre nu lâche une feuille");
        }
    }

    /// Le tapis ne bouge pas d'un calcul sur l'autre : c'est la place de
    /// chaque feuille qui décide d'où elle est tombée, et non un générateur
    /// promené dans le maillage.
    #[test]
    fn le_meme_arbre_laisse_le_meme_tapis() {
        let tree = Tree::birch();
        let skeleton = grow(&tree);
        let show = Show { season: Season::of(0.55), ..Show::default() };
        let once = mesh(&skeleton, &tree.look(), show, &Art::default());
        let twice = mesh(&skeleton, &tree.look(), show, &Art::default());
        let strewn = |piece: &Piece| {
            piece.parts[CARPET]
                .indices
                .iter()
                .map(|i| piece.vertices[*i as usize].position)
                .collect::<Vec<_>>()
        };
        assert_eq!(strewn(&once), strewn(&twice));
    }

    /// Un tronc droit et seul : ses faces tournent dans le sens que wgpu
    /// prend pour l'avant, et ses normales sortent du bois.
    #[test]
    fn les_faces_du_bois_regardent_dehors() {
        let mut tree = Tree::birch();
        tree.levels = 1;
        tree.leaves = 0;
        tree.level[0].curve_var = 0.0;
        tree.level[0].splits = 0.0;
        tree.base_splits = 0;
        let s = grow(&tree);
        let piece = mesh(&s, &tree.look(), Show::default(), &Art::default());
        let bark = &piece.parts[0].indices;
        assert!(!bark.is_empty());
        for tri in bark.chunks(3) {
            let geo = facing(&piece.vertices, tri);
            let n = vertex_normal(&piece.vertices, tri);
            assert!(geo.dot(n) > 0.0, "une face du bois tourne à l'envers : {geo} contre {n}");
            // Loin de l'axe, pas vers lui.
            let p = Vec3::from_array(piece.vertices[tri[0] as usize].position);
            let radial = Vec3::new(p.x, p.y, 0.0);
            if radial.length() > 1e-3 && geo.z.abs() < 0.9 {
                assert!(geo.dot(radial) > 0.0, "une face regarde l'axe du tronc");
            }
        }
    }

    /// Chaque feuille : ses deux triangles tournent dans le sens de sa face,
    /// son pied est au pied, sa pointe à sa longueur, et sa normale
    /// d'éclairage ne pique jamais vers le sol.
    #[test]
    fn les_feuilles_regardent_du_cote_de_leur_face() {
        for k in 0..Tree::PRESETS.len() {
            let tree = Tree::preset(k);
            let s = grow(&tree);
            let piece = mesh(&s, &tree.look(), Show::default(), &Art::default());
            let foliage = &piece.parts[GREEN].indices;
            // Sauf celles qui tombent : elles sont sorties à part, et
            // couchées à plat — voir `flying`.
            let gone = flying(&s, Show::default().season);
            let held: Vec<&Leaf> = s
                .leaves
                .iter()
                .enumerate()
                .filter(|(k, _)| !gone.contains(&Some(*k)))
                .map(|(_, leaf)| leaf)
                .collect();
            assert_eq!(foliage.len(), held.len() * 6, "{}", tree.name);
            for (leaf, tris) in held.iter().zip(foliage.chunks(6)) {
                for tri in tris.chunks(3) {
                    let geo = facing(&piece.vertices, tri);
                    assert!(
                        geo.dot(leaf.normal) > 0.999,
                        "{} : un plan de feuille tourne à l'envers : {geo} pour {}",
                        tree.name,
                        leaf.normal
                    );
                    let lit = vertex_normal(&piece.vertices, tri);
                    assert!(lit.z >= -1e-4, "{} : normale d'éclairage vers le sol", tree.name);
                    assert!(lit.dot(leaf.normal) > 0.0, "{} : normale d'éclairage à l'envers", tree.name);
                }
                let foot = Vec3::from_array(piece.vertices[tris[0] as usize].position);
                let tip = Vec3::from_array(piece.vertices[tris[2] as usize].position);
                let mid_foot = (foot + Vec3::from_array(piece.vertices[tris[1] as usize].position)) * 0.5;
                assert!(mid_foot.distance(leaf.at) < 1e-4, "{} : le pied n'est pas au pied", tree.name);
                let reach = (tip - foot).dot(leaf.dir);
                assert!((reach - leaf.length).abs() < 1e-4, "{} : la pointe n'est pas à sa longueur", tree.name);
                // L'image : la tige en bas, donc v = 1 au pied et 0 à la pointe.
                assert_eq!(piece.vertices[tris[0] as usize].uv, [0.0, 1.0]);
                assert_eq!(piece.vertices[tris[2] as usize].uv, [1.0, 0.0]);
            }
        }
    }

    /// Sans image, le feuillage doit quand même être reconnu comme un
    /// feuillage par le nuanceur : c'est le seuil qui le dit.
    #[test]
    fn le_feuillage_est_perce_et_l_ecorce_pleine() {
        let tree = Tree::oak();
        let piece = mesh(&grow(&tree), &tree.look(), Show::default(), &Art::default());
        assert_eq!(piece.parts.len(), PARTS);
        assert_eq!(piece.parts[BARK].cutout, 0.0);
        assert!(piece.parts[GREEN].cutout > 0.0);
        assert!(piece.parts[SERE].cutout > 0.0);
        assert!(piece.parts[CARPET].cutout > 0.0);
        assert!(piece.parts[PINS].indices.is_empty(), "pas d'épingles sans qu'on les demande");
        let pinned = mesh(&grow(&tree), &tree.look(), Show { normals: true, ..Show::default() }, &Art::default());
        assert!(!pinned.parts[PINS].indices.is_empty());
        let bare = mesh(&grow(&tree), &tree.look(), Show { bare: true, normals: true, ..Show::default() }, &Art::default());
        for k in GREEN..PARTS {
            assert!(bare.parts[k].indices.is_empty(), "le bois seul porte la matière {k}");
        }
    }

    /// Un pied à contreforts n'est plus rond : ses sommets s'écartent du cercle
    /// près du sol et y reviennent en montant, et ses normales regardent
    /// toujours dehors.
    #[test]
    fn les_contreforts_sortent_du_pied_et_s_effacent() {
        let mut tree = Tree::oak();
        tree.levels = 1;
        tree.leaves = 0;
        tree.base_splits = 0;
        tree.level[0].splits = 0.0;
        tree.foot = crate::Foot { lobes: 5, depth: 0.6, rise: 1.2, gnarl: 0.0 };
        let s = grow(&tree);
        let piece = mesh(&s, &tree.look(), Show::default(), &Art::default());
        let stem = &s.stems[0];
        let sides = 15 + 1;
        let spread = |i: usize| {
            let d: Vec<f32> = (0..sides - 1)
                .map(|j| {
                    let p = Vec3::from_array(piece.vertices[i * sides + j].position);
                    (p - stem.nodes[i].at).length() / stem.nodes[i].radius
                })
                .collect();
            d.iter().cloned().fold(0.0, f32::max) - d.iter().cloned().fold(f32::MAX, f32::min)
        };
        assert!(spread(0) > 0.3, "le pied est resté rond : {}", spread(0));
        let zs: Vec<f32> = stem.nodes.iter().map(|n| n.at.z).collect();
        let high = zs.iter().position(|z| *z > 1.5).unwrap_or_else(|| panic!("pas d'anneau au-dessus du pied : {zs:?}"));
        assert!(spread(high) < 0.01, "le haut du tronc a des contreforts : {}", spread(high));
        for i in 0..stem.nodes.len() {
            for j in 0..sides {
                let v = piece.vertices[i * sides + j];
                let out = Vec3::from_array(v.position) - stem.nodes[i].at;
                assert!(Vec3::from_array(v.normal).dot(out) > 0.0, "une normale du pied regarde dedans");
            }
        }
    }

    /// Le tube ne se vrille pas : d'un anneau au suivant, le premier sommet
    /// reste du même côté — c'est ce que le repère à rotation minimale
    /// garantit, et ce qu'on ne peut pas voir sur un tronc sans texture.
    #[test]
    fn le_tube_ne_se_vrille_pas() {
        let mut tree = Tree::oak();
        tree.levels = 1;
        tree.leaves = 0;
        tree.base_splits = 0;
        tree.level[0].splits = 0.0;
        tree.level[0].segments = 12;
        tree.level[0].curve_var = 120.0;
        // Un tronc rond : ses anneaux ont alors le nombre de côtés du niveau,
        // et le premier sommet est sur le rayon qu'on mesure.
        tree.foot = crate::Foot::default();
        let s = grow(&tree);
        let piece = mesh(&s, &tree.look(), Show::default(), &Art::default());
        let stem = &s.stems[0];
        let sides = SIDES[0] + 1;
        for i in 0..stem.nodes.len() - 1 {
            let a = Vec3::from_array(piece.vertices[i * sides].position) - stem.nodes[i].at;
            let b = Vec3::from_array(piece.vertices[(i + 1) * sides].position) - stem.nodes[i + 1].at;
            let (a, b) = (a.normalize_or_zero(), b.normalize_or_zero());
            assert!(a.dot(b) > 0.7, "l'anneau {i} tourne de {:.0}°", a.dot(b).acos().to_degrees());
        }
    }

    /// Un brin de fourche part exactement de l'anneau où le tronc s'arrête :
    /// ses premiers sommets sont ceux du tronc, au bit près, même sur un tronc
    /// bosselé qui continue en brins ronds. Sans ça il y a un jour entre les
    /// deux.
    #[test]
    fn une_fourche_reprend_l_anneau_du_tronc() {
        let mut tree = Tree::oak();
        tree.levels = 1;
        tree.leaves = 0;
        tree.base_splits = 1;
        tree.base = 0.3;
        tree.level[0].splits = 0.0;
        tree.foot = crate::Foot { lobes: 0, depth: 0.0, rise: 0.0, gnarl: 0.15 };
        let s = grow(&tree);
        let piece = mesh(&s, &tree.look(), Show::default(), &Art::default());
        let ring = |p: &Piece, start: usize, count: usize| -> Vec<[f32; 3]> {
            (start..start + count).map(|i| p.vertices[i].position).collect()
        };
        let trunk = &s.stems[0];
        // Le tronc bosselé a douze côtés, ses brins ronds aussi : treize
        // sommets par anneau, couture comprise.
        let row = SIDES[0] + 1;
        let end = ring(&piece, (trunk.nodes.len() - 1) * row, row);
        let brin = ring(&piece, trunk.nodes.len() * row, row);
        assert_eq!(end, brin, "le brin ne repart pas de l'anneau du tronc");
    }

    /// Une fourche ne pose pas de couvercle.
    ///
    /// Ce que ça coûtait : le tronc était refermé par un disque à son rayon
    /// plein, les deux brins repartaient plus fins, et le disque dépassait
    /// tout autour — une couronne en dents de scie au milieu du tronc, qu'on
    /// voit dès qu'on s'approche.
    #[test]
    fn une_fourche_ne_pose_pas_de_couvercle() {
        let mut tree = Tree::oak();
        tree.levels = 1;
        tree.leaves = 0;
        tree.base_splits = 1;
        tree.base = 0.3;
        tree.level[0].splits = 0.0;
        // Un tronc rond, pour que ses anneaux aient les côtés du niveau.
        tree.foot = crate::Foot::default();
        let s = grow(&tree);
        let piece = mesh(&s, &tree.look(), Show::default(), &Art::default());
        // Le tronc fourchu et ses deux brins : seuls les brins sont refermés,
        // donc il y a deux bouchons et non trois.
        assert_eq!(s.stems.len(), 3);
        assert!(!s.stems[0].tip);
        let rings: usize = s
            .stems
            .iter()
            .map(|st| st.nodes.len() * (SIDES[st.level as usize] + 1))
            .sum();
        let caps = piece.vertices.len() - rings;
        assert_eq!(caps, 2, "il y a {caps} bouchons pour deux pointes");
    }

    /// Le sol : deux matières mélangées, à plat, sans vent.
    #[test]
    fn le_sol_est_a_plat() {
        let g = ground(10.0);
        assert_eq!(g.parts.len(), 2);
        assert!(g.parts.iter().all(|p| p.blend));
        assert_eq!(g.sway, 0.0);
        for v in &g.vertices {
            assert_eq!(v.normal, [0.0, 0.0, 1.0]);
            assert!(v.position[2] >= 0.0 && v.position[2] < 0.01);
        }
    }
}
