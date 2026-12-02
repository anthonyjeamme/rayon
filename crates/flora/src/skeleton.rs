//! La croissance : des nombres à un squelette.
//!
//! Le squelette est ce qu'un arbre est avant d'avoir une surface : des tiges,
//! chacune une suite de nœuds — une position et un rayon —, et des feuilles,
//! chacune un point d'attache et deux directions. C'est lui que le maillage
//! habille, et c'est lui qu'on regarderait pour savoir où une branche gêne.
//!
//! La récursion est celle de Weber et Penn : une tige est dessinée segment par
//! segment, en se courbant un peu à chaque pas ; puis ses enfants sont posés
//! le long d'elle, en spirale, et chacun est dessiné de la même façon un
//! niveau plus bas. Les feuilles sont posées comme des enfants sur les tiges
//! du dernier niveau.
//!
//! ## Le repère d'une tige
//!
//! Chaque tige porte sa direction `dir` et un côté `side`, perpendiculaire.
//! La courbure tourne la direction autour du côté : c'est ce qui fait qu'une
//! branche se courbe dans le plan qui la contient avec sa porteuse — vers le
//! ciel ou vers le sol — et pas n'importe où. Le côté d'un enfant est l'axe
//! autour duquel on l'a écarté de sa porteuse, justement pour ça.
//!
//! ## Où une feuille regarde
//!
//! C'est la question qu'on se pose le plus et qu'on rate le plus. Une feuille
//! est un plan qui **part** de sa brindille : son pied est sur la brindille,
//! sa pointe s'en éloigne dans la direction `dir`. Sa face — sa normale — est
//! perpendiculaire à `dir` et choisie **la plus tournée vers le ciel
//! possible** ; c'est ce que fait une feuille qui cherche la lumière, et c'est
//! le repère que l'article donne à ses tiges (le y d'une branche horizontale
//! pointe vers le ciel). `leaf_bend` la couche ensuite un peu plus vers
//! l'horizontale. La normale a donc toujours un z positif ou nul, et les tests
//! du bas le vérifient.

use glam::{Quat, Vec3};

use crate::params::{Shape, Tree};

/// Un point d'une tige : où il est, et le rayon du bois là.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Node {
    pub at: Vec3,
    pub radius: f32,
}

/// Une tige : ses nœuds du pied à la pointe, et son niveau — zéro pour le
/// tronc. Une fourche fait deux tiges, qui commencent au même nœud.
#[derive(Clone, Debug, PartialEq)]
pub struct Stem {
    pub level: u8,
    pub nodes: Vec<Node>,
    /// Ce que le tronc a de pas rond — voir [`crate::Foot`]. Le défaut, rond,
    /// pour toute autre tige.
    pub foot: crate::Foot,
    /// Vrai quand la tige finit en l'air, faux quand une fourche la continue.
    ///
    /// Ce que ça décide : refermer le tube ou non — voir [`crate::mesh`]. Un
    /// bout refermé au milieu d'une fourche pose un couvercle **plus large**
    /// que les brins qui en repartent, et il dépasse tout autour du tronc.
    pub tip: bool,
}

/// Une feuille : un rectangle sans épaisseur, décrit par son pied et deux
/// directions.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Leaf {
    /// Le point d'où elle part : sur l'axe de sa brindille pour un arbre, sur
    /// la peau du volume pour un buisson taillé — voir [`crate::bush`].
    pub from: Vec3,
    /// Son pied : le bout du pétiole, là où le rectangle commence.
    pub at: Vec3,
    /// Du pied vers la pointe. Unitaire.
    pub dir: Vec3,
    /// Sa face, perpendiculaire à `dir`. Unitaire.
    ///
    /// Sur un arbre elle n'est jamais tournée vers le sol : une feuille
    /// cherche la lumière. Sur un buisson taillé elle regarde le dehors du
    /// volume, dessous compris — voir [`crate::bush`].
    pub normal: Vec3,
    /// En mètres.
    pub length: f32,
    pub width: f32,
    /// Son rang dans la chute, de zéro à un : tiré au sort, réparti
    /// uniformément, et le même pour une même graine.
    ///
    /// C'est lui qui décide de ce qu'une saison fait d'elle — voir
    /// [`crate::Season`] : sous `keep` elle est sur sa brindille, au-dessus
    /// elle est tombée. Un rang et non un tirage refait à chaque image :
    /// l'arbre doit perdre ses feuilles **dans un ordre**, et les mêmes
    /// d'abord, sans quoi le feuillage clignoterait à chaque calcul.
    pub shed: f32,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Skeleton {
    pub stems: Vec<Stem>,
    pub leaves: Vec<Leaf>,
}

impl Skeleton {
    /// Le point le plus haut du bois, en mètres au-dessus du pied.
    pub fn height(&self) -> f32 {
        self.stems
            .iter()
            .flat_map(|s| s.nodes.iter())
            .map(|n| n.at.z)
            .fold(0.0, f32::max)
    }

    /// Le pavé qui enferme tout le bois et toutes les feuilles.
    pub fn bounds(&self) -> (Vec3, Vec3) {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for n in self.stems.iter().flat_map(|s| s.nodes.iter()) {
            lo = lo.min(n.at - Vec3::splat(n.radius));
            hi = hi.max(n.at + Vec3::splat(n.radius));
        }
        for l in &self.leaves {
            lo = lo.min(l.at).min(l.at + l.dir * l.length);
            hi = hi.max(l.at).max(l.at + l.dir * l.length);
        }
        if lo.x > hi.x {
            return (Vec3::ZERO, Vec3::ZERO);
        }
        (lo, hi)
    }

    /// Le milieu de la couronne : le centre du pavé des feuilles, ou celui du
    /// bois s'il n'y a pas de feuilles. C'est vers lui que les normales
    /// d'éclairage des feuilles sont tirées — voir `crate::mesh`.
    pub fn crown(&self) -> Vec3 {
        let mut lo = Vec3::splat(f32::INFINITY);
        let mut hi = Vec3::splat(f32::NEG_INFINITY);
        for l in &self.leaves {
            lo = lo.min(l.at);
            hi = hi.max(l.at);
        }
        if lo.x > hi.x {
            let (lo, hi) = self.bounds();
            return (lo + hi) * 0.5;
        }
        (lo + hi) * 0.5
    }
}

/// Un générateur de trois lignes. Ce qu'on lui demande est d'être le même
/// d'une fois sur l'autre pour une même graine, pas d'être imprévisible.
#[derive(Clone, Copy, Debug)]
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u32) -> Self {
        // Brassée pour que deux graines voisines ne donnent pas deux arbres
        // voisins, et jamais nulle : un xorshift à zéro y reste.
        let s = (seed as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x2545_F491_4F6C_DD1D;
        Self(s | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Entre zéro compris et un exclu.
    pub fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u32 << 24) as f32
    }

    /// Entre moins un et un.
    pub fn spread(&mut self) -> f32 {
        self.unit() * 2.0 - 1.0
    }

    /// Un entier tiré au sort autour de ce nombre : la partie entière, plus
    /// un avec la probabilité de la partie décimale. Douze brindilles et
    /// demie font douze ou treize, et non toujours douze.
    pub fn count(&mut self, x: f32) -> usize {
        if x <= 0.0 {
            return 0;
        }
        let floor = x.floor();
        let extra = if self.unit() < x - floor { 1 } else { 0 };
        floor as usize + extra
    }
}

/// Un tour complet, en radians.
const TAU: f32 = std::f32::consts::TAU;

/// En dessous de ce rayon, le bois n'est plus dessiné : un tube d'un
/// millimètre ne fait pas un pixel à la distance où le jeu regarde.
pub const THINNEST: f32 = 0.0015;

/// Sur quelle fraction de sa longueur un brin de fourche rejoint le rayon que
/// le modèle des tuyaux lui donne.
///
/// Il part de celui de la tige qu'il continue, donc le bois est continu au
/// raccord, et il s'affine sur un dixième de sa longueur. Ce n'est pas la
/// physique de l'arbre, c'est la couture : les deux rayons sont justes, ce qui
/// ne l'était pas est de passer de l'un à l'autre en un point.
const SPLICE: f32 = 0.10;

/// Un morceau de tige à dessiner : ce qu'il faut pour partir d'un point et
/// aller jusqu'à la pointe.
///
/// Un morceau et pas une tige : une fourche coupe la tige en morceaux, et
/// chaque brin repart d'ici avec une fraction `z0` déjà parcourue, pour que
/// l'amincissement continue au lieu de recommencer.
#[derive(Clone, Copy)]
struct Shoot {
    level: usize,
    start: Vec3,
    dir: Vec3,
    side: Vec3,
    /// La longueur de la tige entière, du pied à la pointe.
    length: f32,
    /// Le rayon de la tige entière à son pied, avant amincissement.
    radius: f32,
    /// Ce que les fourches en amont ont retiré au rayon.
    thin: f32,
    /// Et ce qu'elles lui avaient retiré **juste avant** ce morceau-ci.
    ///
    /// Les deux diffèrent au départ d'un brin de fourche, et le rayon passe de
    /// l'un à l'autre sur [`SPLICE`] au lieu de sauter. Un brin qui commençait
    /// d'un coup au quart plus fin que le tronc laissait une marche tout
    /// autour du bois, visible de près.
    thin_from: f32,
    /// La fraction de la tige déjà parcourue quand ce morceau commence.
    z0: f32,
    /// La longueur de la porteuse, et où sur elle ce morceau est né.
    parent_len: f32,
    offset: f32,
    /// La part des enfants qui revient à ce brin : un, ou une fraction après
    /// une fourche.
    share: f32,
}

/// Un nœud pendant la croissance : ce que le squelette garde, et ce que la
/// pose des enfants relit.
#[derive(Clone, Copy)]
struct Knot {
    z: f32,
    at: Vec3,
    radius: f32,
    dir: Vec3,
    side: Vec3,
}

struct Grow<'a> {
    tree: &'a Tree,
    rng: Rng,
    out: Skeleton,
}

/// Fait pousser l'arbre que ces nombres décrivent.
pub fn grow(tree: &Tree) -> Skeleton {
    let mut g = Grow { tree, rng: Rng::new(tree.seed), out: Skeleton::default() };
    let height = (tree.height + g.rng.spread() * tree.height_var).max(0.1);
    let trunk = &tree.level[0];
    let length = (height * (trunk.length + g.rng.spread() * trunk.length_var)).max(0.1);
    g.shoot(Shoot {
        level: 0,
        start: Vec3::ZERO,
        dir: Vec3::Z,
        side: Vec3::X,
        length,
        radius: length * tree.ratio,
        thin: 1.0,
        thin_from: 1.0,
        z0: 0.0,
        parent_len: length,
        offset: 0.0,
        share: 1.0,
    });
    // Le bois des rameaux s'en va, leurs feuilles restent où elles ont poussé
    // — voir [`Tree::twigless`]. Retiré après coup et non jamais poussé : le
    // tirage au sort reste le même, donc l'arbre aussi, case cochée ou non.
    if tree.twigless {
        g.out.stems.retain(|s| s.level < TWIGS);
    }
    g.out
}

/// Le niveau des rameaux : le tronc est le 0, les branches le 1.
const TWIGS: u8 = 2;

/// `v` tourné de `angle` radians autour de `axis`, unitaire.
fn turn(v: Vec3, axis: Vec3, angle: f32) -> Vec3 {
    Quat::from_axis_angle(axis, angle) * v
}

/// La normale d'une feuille dont la pointe va par là : perpendiculaire, et
/// la plus tournée vers le ciel possible. C'est la verticale débarrassée de
/// sa part le long de `dir`, donc son z vaut `1 - dir.z²`, jamais négatif.
///
/// Une feuille qui pointe droit vers le ciel n'a pas de « plus haut » : sa
/// face prend alors le côté qu'on lui donne.
fn skyward(dir: Vec3, fallback: Vec3) -> Vec3 {
    let n = Vec3::Z - dir * dir.z;
    if n.length_squared() < 1e-6 {
        return fallback.reject_from_normalized(dir).normalize_or(Vec3::X);
    }
    n.normalize()
}

/// Où le premier segment du tronc est recoupé, en fraction de sa longueur.
/// Serré en bas : c'est là que le pied change le plus vite.
const FOOT_RINGS: [f32; 4] = [0.06, 0.15, 0.3, 0.55];

impl Grow<'_> {
    fn levels(&self) -> usize {
        (self.tree.levels as usize).clamp(1, crate::params::LEVELS)
    }

    /// Le rayon d'une tige de ce niveau à cette fraction de sa longueur,
    /// amincissement et évasement compris.
    fn radius_at(&self, level: usize, base: f32, thin: f32, z: f32) -> f32 {
        let taper = self.tree.level[level].taper.clamp(0.0, 1.0);
        let mut r = base * (1.0 - taper * z.clamp(0.0, 1.0));
        if level == 0 && self.tree.flare > 0.0 {
            let y = (1.0 - 8.0 * z).max(0.0);
            r *= self.tree.flare * (100.0_f32.powf(y) - 1.0) / 100.0 + 1.0;
        }
        (r * thin).max(THINNEST)
    }

    /// Dessine un morceau de tige, puis ce qu'il porte.
    fn shoot(&mut self, s: Shoot) {
        // Garde-fou : un arbre à quarante mille tiges n'est pas un arbre,
        // c'est un curseur poussé trop loin, et la fenêtre doit y survivre.
        if self.out.stems.len() > 40_000 {
            return;
        }
        let tree = self.tree;
        let lv = tree.level[s.level];
        let total = lv.segments.max(1) as f32;
        let remaining = ((1.0 - s.z0) * total).round().max(1.0) as usize;
        let step_z = (1.0 - s.z0) / remaining as f32;
        let seg = s.length * step_z;

        let mut knots = Vec::with_capacity(remaining + 1);
        let mut at = s.start;
        let mut dir = s.dir;
        let mut side = s.side;
        let mut z = s.z0;
        // Le raccord d'un brin de fourche : voir [`SPLICE`]. Hors fourche les
        // deux amincissements sont les mêmes et il ne se passe rien.
        let spliced = |z: f32| match s.thin_from == s.thin {
            true => s.thin,
            false => {
                let t = ((z - s.z0) / SPLICE).clamp(0.0, 1.0);
                s.thin_from + (s.thin - s.thin_from) * t
            }
        };
        knots.push(Knot { z, at, radius: self.radius_at(s.level, s.radius, spliced(z), z), dir, side });

        // La dette des fourches : « 0,4 par segment » se paie une fourche
        // tous les deux segments et demi, et non jamais ou toujours.
        let mut owed = 0.0;
        let mut split_into = None;

        for i in 0..remaining {
            // La courbure : autour du côté, en degrés répartis sur les segments.
            let bend = (lv.curve + self.rng.spread() * lv.curve_var.abs()) / total;
            dir = turn(dir, side, bend.to_radians());
            // Et un peu de travers, autour du troisième axe : sans quoi une
            // branche reste dans un plan, ce qu'aucune branche ne fait.
            let third = dir.cross(side).normalize_or(Vec3::Z);
            let sway = self.rng.spread() * lv.curve_var.abs() * 0.5 / total;
            let q = Quat::from_axis_angle(third, sway.to_radians());
            dir = q * dir;
            side = q * side;
            // Le redressement vers le ciel, à partir des rameaux — l'article
            // l'applique aux sous-branches et plus profond, et appliqué aux
            // branches il dresse la couronne en balai. D'autant plus fort que
            // la tige est loin de la verticale : l'article pondère par
            // l'orientation du repère, ce qui revient au sinus de
            // l'inclinaison quand le repère regarde le ciel.
            if s.level > 1 && tree.attraction != 0.0 {
                let decl = dir.z.clamp(-1.0, 1.0).acos();
                let up = tree.attraction * decl * decl.sin() / total;
                let axis = dir.cross(Vec3::Z);
                if axis.length_squared() > 1e-8 {
                    let q = Quat::from_axis_angle(axis.normalize(), up);
                    dir = q * dir;
                    side = q * side;
                }
            }
            dir = dir.normalize_or(Vec3::Z);
            side = side.reject_from_normalized(dir).normalize_or(dir.any_orthonormal_vector());

            let z_before = z;
            // Le premier segment du tronc est recoupé près du sol : c'est là
            // que l'évasement et les contreforts se jouent, sur un mètre, et
            // un segment de tronc en fait souvent plus. Sans ces anneaux-là
            // le pied reste un cône d'un seul tenant.
            if s.level == 0 && s.z0 == 0.0 && i == 0 && (tree.flare > 0.0 || tree.foot.lobes > 0) {
                for f in FOOT_RINGS {
                    let zf = z + step_z * f;
                    let radius = self.radius_at(s.level, s.radius, spliced(zf), zf);
                    knots.push(Knot { z: zf, at: at + dir * seg * f, radius, dir, side });
                }
            }
            at += dir * seg;
            z = if i + 1 == remaining { 1.0 } else { z + step_z };
            let radius = self.radius_at(s.level, s.radius, spliced(z), z);
            knots.push(Knot { z, at, radius, dir, side });

            if i + 1 == remaining {
                break;
            }
            // Une fourche ? Celle du pied de la couronne d'abord, qui est
            // décidée et non tirée ; puis celles qu'on doit au hasard.
            let base = tree.base.clamp(0.0, 0.95);
            let crossed = if base > 0.0 {
                z_before < base && z >= base
            } else {
                s.z0 == 0.0 && i == 0
            };
            let mut clones = 0usize;
            if s.level == 0 && tree.base_splits > 0 && crossed {
                clones = tree.base_splits as usize;
            } else if lv.splits > 0.0 {
                let want = lv.splits + owed;
                clones = want.floor() as usize;
                owed = want - clones as f32;
            }
            if clones > 0 {
                split_into = Some(clones + 1);
                break;
            }
        }

        let stem_end = knots.last().copied().unwrap_or(knots[0]);
        let z_end = stem_end.z;

        // Ce que ce morceau porte, avant les fourches : les enfants sont posés
        // sur ce qu'on a dessiné, et les brins d'une fourche poseront les leurs.
        self.out.stems.push(Stem {
            level: s.level as u8,
            nodes: knots.iter().map(|k| Node { at: k.at, radius: k.radius }).collect(),
            // Le pied est celui du tronc, et du tronc seul : un brin de
            // fourche part en l'air, il n'a pas de racines.
            foot: match s.level == 0 && s.z0 == 0.0 {
                true => tree.foot,
                false => crate::Foot::default(),
            },
            tip: split_into.is_none(),
        });
        self.children(&s, &knots, z_end);
        self.leaves(&s, &knots, z_end, split_into.is_none());

        if let Some(m) = split_into {
            self.fork(&s, stem_end, m);
        }
    }

    /// Les brins d'une fourche, à partir de ce nœud-là.
    ///
    /// L'angle d'ouverture est celui de l'article, moins l'inclinaison de la
    /// tige : un tronc vertical s'ouvre de tout l'angle, une branche déjà
    /// horizontale ne s'ouvre plus mais ses brins s'écartent **autour de la
    /// verticale**, dans le plan du sol. Une fourche qui s'ouvrirait autour
    /// de l'axe de la branche mettrait un brin en l'air et l'autre par terre.
    ///
    /// Le rayon suit le modèle des tuyaux — la section conservée à la
    /// puissance deux et demie — plutôt que l'article, qui ne l'amincit pas :
    /// deux brins aussi gros que le tronc font un arbre gonflé.
    fn fork(&mut self, s: &Shoot, from: Knot, m: usize) {
        let lv = self.tree.level[s.level];
        let decl = from.dir.z.clamp(-1.0, 1.0).acos().to_degrees();
        let thin = (m as f32).powf(-1.0 / 2.5);
        let opening = (lv.split_angle + self.rng.spread() * lv.split_angle_var - decl).max(0.0);
        let spin = self.rng.unit() * TAU;
        let spread = (20.0 + 0.75 * (30.0 + (decl - 90.0).abs()) * self.rng.unit().powi(2)).to_radians();
        for c in 0..m {
            // Chaque brin s'écarte de la direction dans un azimut à lui…
            let axis = turn(from.side, from.dir, spin + TAU * c as f32 / m as f32);
            let q = Quat::from_axis_angle(axis, opening.to_radians());
            let mut dir = q * from.dir;
            let mut side = q * from.side;
            // … puis les brins s'écartent les uns des autres autour de la
            // verticale, de part et d'autre de la direction d'origine.
            let around = if m > 1 { (c as f32 / (m - 1) as f32 - 0.5) * 2.0 * spread } else { 0.0 };
            dir = turn(dir, Vec3::Z, around).normalize_or(Vec3::Z);
            side = turn(side, Vec3::Z, around)
                .reject_from_normalized(dir)
                .normalize_or(dir.any_orthonormal_vector());
            self.shoot(Shoot {
                start: from.at,
                dir,
                side,
                thin: s.thin * thin,
                // Le brin part du rayon du bois qu'il continue.
                thin_from: s.thin,
                z0: from.z,
                share: s.share / m as f32,
                ..*s
            });
        }
    }

    /// Le point de la tige à cette fraction de sa longueur, interpolé entre
    /// deux nœuds ; la direction et le côté sont ceux du segment.
    fn along(knots: &[Knot], z: f32) -> Knot {
        let last = knots.len() - 1;
        for k in 0..last {
            let (a, b) = (knots[k], knots[k + 1]);
            if z <= b.z || k + 1 == last {
                let t = ((z - a.z) / (b.z - a.z).max(1e-6)).clamp(0.0, 1.0);
                return Knot {
                    z,
                    at: a.at.lerp(b.at, t),
                    radius: a.radius + (b.radius - a.radius) * t,
                    dir: b.dir,
                    side: b.side,
                };
            }
        }
        knots[last]
    }

    /// Les tiges du niveau suivant, posées le long de ce morceau.
    fn children(&mut self, s: &Shoot, knots: &[Knot], z_end: f32) {
        let tree = self.tree;
        let next = s.level + 1;
        if next >= self.levels() || knots.len() < 2 {
            return;
        }
        let child = tree.level[next];
        let lv = tree.level[s.level];
        let base_z = if s.level == 0 { tree.base.clamp(0.0, 0.95) } else { 0.0 };
        let z_lo = s.z0.max(base_z);
        if z_end <= z_lo + 1e-4 {
            return;
        }
        // La part de la zone qui porte que ce morceau couvre : une tige
        // coupée en trois par des fourches porte ses enfants en trois fois.
        let cover = (z_end - z_lo) / (1.0 - base_z).max(1e-3);
        let nominal = match s.level {
            0 => child.count as f32,
            1 => {
                child.count as f32
                    * (0.2 + 0.8 * (s.length / s.parent_len.max(1e-3)) / lv.length.max(1e-3))
            }
            _ => child.count as f32 * (1.0 - 0.5 * s.offset / s.parent_len.max(1e-3)),
        };
        let n = self.rng.count(nominal.max(0.0) * cover * s.share);
        if n == 0 {
            return;
        }
        let mut rot = self.rng.unit() * 360.0;
        let base_len = base_z * s.length;
        for j in 0..n {
            let jitter = self.rng.spread() * 0.3;
            let z = z_lo + (z_end - z_lo) * ((j as f32 + 0.5 + jitter) / n as f32).clamp(0.0, 1.0);
            let here = Self::along(knots, z);
            rot += child.rotate + self.rng.spread() * child.rotate_var;
            let offset = z * s.length;
            let ratio_arg = (s.length - offset) / (s.length - base_len).max(1e-3);
            let down = if child.down_var >= 0.0 {
                child.down + self.rng.spread() * child.down_var
            } else {
                child.down + child.down_var * (1.0 - 2.0 * Shape::Conical.ratio(ratio_arg))
            };
            let axis = turn(here.side, here.dir, rot.to_radians());
            let dir = turn(here.dir, axis, down.to_radians()).normalize_or(Vec3::Z);
            let length_max = (child.length + self.rng.spread() * child.length_var).max(0.0);
            let length = if s.level == 0 {
                s.length * length_max * tree.shape.ratio(ratio_arg)
            } else {
                length_max * (s.length - 0.6 * offset)
            };
            if length < 0.02 {
                continue;
            }
            let radius = (s.radius * s.thin * (length / s.length).powf(tree.ratio_power))
                .min(here.radius * 0.9);
            if radius < THINNEST {
                continue;
            }
            self.shoot(Shoot {
                level: next,
                start: here.at,
                dir,
                // L'axe de l'écart : c'est autour de lui que l'enfant se
                // courbera, donc dans le plan qui le contient avec sa porteuse.
                side: axis,
                length,
                radius,
                thin: 1.0,
                thin_from: 1.0,
                z0: 0.0,
                parent_len: s.length,
                offset,
                share: 1.0,
            });
        }
    }

    /// Les feuilles de ce morceau, s'il est du dernier niveau.
    fn leaves(&mut self, s: &Shoot, knots: &[Knot], z_end: f32, tip: bool) {
        let tree = self.tree;
        // La flèche du tronc porte une feuille à son bout, dans l'axe, même
        // quand ce n'est pas le tronc qui porte les feuilles. Tout en haut
        // d'une couronne en pointe, les branches sont trop courtes pour en
        // porter : sans elle, la cime d'un sapin est un bâton nu, et le trou
        // s'agrandit à mesure qu'on pose moins d'images, plus grandes.
        if s.level == 0 && self.levels() > 1 && tip && tree.leaves > 0 && knots.len() >= 2 {
            let end = knots[knots.len() - 1];
            self.leaf(end.at, end.radius, end.dir, end.side);
        }
        if s.level + 1 != self.levels() || tree.leaves == 0 || knots.len() < 2 {
            return;
        }
        let base_z = if s.level == 0 { tree.base.clamp(0.0, 0.95) } else { 0.0 };
        let z_lo = s.z0.max(base_z);
        if z_end <= z_lo + 1e-4 {
            return;
        }
        let cover = (z_end - z_lo) / (1.0 - base_z).max(1e-3);
        let where_on_parent = (s.offset / s.parent_len.max(1e-3)).clamp(0.0, 1.0);
        let nominal = tree.leaves as f32 * Shape::TaperedCylindrical.ratio(where_on_parent);
        let n = self.rng.count(nominal * cover * s.share);
        let mut rot = self.rng.unit() * 360.0;
        for j in 0..n {
            let z = z_lo + (z_end - z_lo) * (j as f32 + 0.5) / n as f32;
            let here = Self::along(knots, z);
            rot += tree.leaf_rotate + self.rng.spread() * 20.0;
            let down = tree.leaf_down + self.rng.spread() * tree.leaf_down_var;
            let axis = turn(here.side, here.dir, rot.to_radians());
            let dir = turn(here.dir, axis, down.to_radians()).normalize_or(Vec3::Z);
            self.leaf(here.at, here.radius, dir, axis);
        }
        // Une feuille au bout, dans l'axe : c'est ce qui finit une brindille,
        // sans quoi elle pointe nue.
        if tip {
            let end = knots[knots.len() - 1];
            self.leaf(end.at, end.radius, end.dir, end.side);
        }
    }

    /// Une feuille qui part de ce point de brindille dans cette direction.
    ///
    /// La face est d'abord la plus tournée vers le ciel qui reste
    /// perpendiculaire à la pointe, puis couchée vers l'horizontale de
    /// `leaf_bend`, puis roulée d'un peu de hasard autour de la pointe pour que
    /// deux voisines ne soient pas parallèles. La rotation vers le ciel se fait
    /// autour de l'axe qui va de la normale à la verticale, donc elle emmène
    /// la pointe avec elle et les deux restent perpendiculaires.
    fn leaf(&mut self, from: Vec3, radius: f32, dir: Vec3, fallback: Vec3) {
        let tree = self.tree;
        let mut dir = dir;
        let mut normal = skyward(dir, fallback);
        let bend = tree.leaf_bend.clamp(0.0, 1.0);
        if bend > 0.0 && normal.z < 0.9999 {
            let to_sky = Quat::from_rotation_arc(normal, Vec3::Z);
            let part = Quat::IDENTITY.slerp(to_sky, bend);
            dir = (part * dir).normalize_or(dir);
            normal = (part * normal).normalize_or(normal);
        }
        let roll = self.rng.spread() * 15.0_f32.to_radians();
        normal = turn(normal, dir, roll);
        // Après le roulis la normale peut piquer vers le sol d'un cheveu ; on
        // la garde du côté du ciel, c'est la règle de la maison.
        if normal.z < 0.0 {
            normal = turn(normal, dir, -2.0 * roll);
        }
        let scale = 1.0 + self.rng.spread() * 0.2;
        let length = (tree.leaf_length * scale).max(0.005);
        let width = (length * tree.leaf_width.max(0.05)).max(0.003);
        let at = from + dir * (radius + tree.petiole.max(0.0));
        let shed = self.rng.unit();
        self.out.leaves.push(Leaf { from, at, dir, normal, length, width, shed });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn every_tree() -> Vec<Tree> {
        (0..Tree::PRESETS.len()).map(Tree::preset).collect()
    }

    /// Une même graine donne le même arbre : c'est ce qui permet d'en poser
    /// cent dans une rue sans en garder cent en mémoire.
    #[test]
    fn la_meme_graine_donne_le_meme_arbre() {
        for tree in every_tree() {
            let a = grow(&tree);
            let b = grow(&tree);
            assert_eq!(a, b, "{}", tree.name);
            let mut other = tree.clone();
            other.seed += 1;
            assert_ne!(grow(&other), a, "{} : deux graines, un seul arbre", tree.name);
        }
    }

    /// L'arbre part du sol, monte à peu près à la hauteur demandée, et ne
    /// contient aucun nombre qui ne soit pas un nombre.
    #[test]
    fn l_arbre_a_la_hauteur_demandee() {
        for tree in every_tree() {
            let s = grow(&tree);
            let trunk = &s.stems[0];
            assert_eq!(trunk.level, 0);
            assert_eq!(trunk.nodes[0].at, Vec3::ZERO);
            let h = s.height();
            let want = tree.height * tree.level[0].length;
            assert!(
                h > want * 0.5 && h < want * 1.5 + tree.height_var,
                "{} : {h:.1} m pour {want:.1} m demandés",
                tree.name
            );
            for n in s.stems.iter().flat_map(|s| s.nodes.iter()) {
                assert!(n.at.is_finite() && n.radius.is_finite(), "{}", tree.name);
                assert!(n.radius >= THINNEST, "{}", tree.name);
            }
            assert!(!s.leaves.is_empty(), "{} : pas de feuilles", tree.name);
        }
    }

    /// Le bois s'amincit du pied à la pointe : nulle part une tige n'est plus
    /// grosse plus loin qu'au nœud d'avant, l'évasement du pied mis à part.
    #[test]
    fn le_bois_s_amincit_vers_la_pointe() {
        for tree in every_tree() {
            for stem in grow(&tree).stems {
                let from = if stem.level == 0 { 2 } else { 1 };
                for w in stem.nodes.windows(2).skip(from) {
                    assert!(
                        w[1].radius <= w[0].radius + 1e-5,
                        "{} : {} puis {}",
                        tree.name,
                        w[0].radius,
                        w[1].radius
                    );
                }
            }
        }
    }

    /// Ce que le banc est là pour ne pas rater : chaque feuille **part** de sa
    /// brindille et s'en éloigne, sa face est perpendiculaire à sa pointe, et
    /// elle ne regarde jamais le sol.
    #[test]
    fn chaque_feuille_part_de_sa_brindille_et_regarde_le_ciel() {
        for tree in every_tree() {
            let s = grow(&tree);
            for l in &s.leaves {
                assert!((l.dir.length() - 1.0).abs() < 1e-3, "{} : pointe non unitaire", tree.name);
                assert!((l.normal.length() - 1.0).abs() < 1e-3, "{} : face non unitaire", tree.name);
                assert!(
                    l.dir.dot(l.normal).abs() < 1e-3,
                    "{} : la face n'est pas perpendiculaire à la pointe",
                    tree.name
                );
                assert!(l.normal.z >= -1e-4, "{} : une feuille regarde le sol : {}", tree.name, l.normal);
                // Le pied est sur la demi-droite qui part de la brindille dans
                // la direction de la pointe : la feuille ne rentre pas dans le
                // bois.
                let stalk = l.at - l.from;
                assert!(stalk.length() > 0.0, "{} : le pied est sur l'axe", tree.name);
                assert!(
                    stalk.normalize().dot(l.dir) > 0.999,
                    "{} : la feuille repart vers sa brindille",
                    tree.name
                );
                assert!(l.length > 0.0 && l.width > 0.0);
            }
        }
    }

    /// Couchée à fond, une feuille est à plat face au ciel ; pas couchée du
    /// tout, sa face est la plus haute qui reste perpendiculaire à la pointe.
    #[test]
    fn le_couchage_amene_la_face_au_ciel() {
        let mut tree = Tree::oak();
        tree.leaf_bend = 1.0;
        let flat = grow(&tree);
        for l in &flat.leaves {
            // Au roulis près, qui est de quinze degrés au plus.
            assert!(l.normal.z > 15.0_f32.to_radians().cos() - 1e-3, "{}", l.normal);
        }
        tree.leaf_bend = 0.0;
        let raised = grow(&tree);
        for l in &raised.leaves {
            let want = skyward(l.dir, Vec3::X);
            // Idem : le roulis seul les sépare.
            assert!(l.normal.dot(want) > 15.0_f32.to_radians().cos() - 1e-3);
        }
    }

    /// Une porteuse horizontale : ses enfants s'écartent bien de l'angle
    /// demandé, et les tiges du dernier niveau portent des feuilles.
    #[test]
    fn les_enfants_s_ecartent_de_l_angle_demande() {
        let mut tree = Tree::birch();
        tree.levels = 2;
        tree.base_splits = 0;
        tree.attraction = 0.0;
        tree.level[0].curve_var = 0.0;
        tree.level[0].splits = 0.0;
        tree.level[1].down = 60.0;
        tree.level[1].down_var = 0.0;
        tree.level[1].curve = 0.0;
        tree.level[1].curve_var = 0.0;
        let s = grow(&tree);
        let branches: Vec<&Stem> = s.stems.iter().filter(|s| s.level == 1).collect();
        assert!(branches.len() > 10);
        for b in branches {
            let first = (b.nodes[1].at - b.nodes[0].at).normalize();
            let angle = first.dot(Vec3::Z).clamp(-1.0, 1.0).acos().to_degrees();
            assert!((angle - 60.0).abs() < 1.0, "{angle}° au lieu de 60");
        }
    }

    /// Une fourche fait des brins plus fins que la tige, et qui repartent du
    /// même point.
    #[test]
    fn une_fourche_fait_des_brins_plus_fins() {
        let mut tree = Tree::oak();
        tree.levels = 1;
        tree.leaves = 0;
        tree.level[0].splits = 0.0;
        tree.level[0].curve_var = 0.0;
        tree.level[0].split_angle = 30.0;
        tree.level[0].split_angle_var = 0.0;
        tree.base_splits = 1;
        tree.base = 0.3;
        let s = grow(&tree);
        assert_eq!(s.stems.len(), 3, "un tronc et deux brins");
        assert!(!s.stems[0].tip, "le tronc fourchu a été pris pour une pointe");
        let end = *s.stems[0].nodes.last().unwrap();
        for brin in &s.stems[1..] {
            assert!(brin.tip, "un brin de fourche ne finit pas en l'air");
            assert_eq!(brin.nodes[0].at, end.at);
            // Le brin part du rayon du tronc — c'est la couture, voir
            // [`SPLICE`] — et s'affine juste après.
            assert!(
                (brin.nodes[0].radius - end.radius).abs() < 1e-5,
                "le brin saute de {} à {}",
                end.radius,
                brin.nodes[0].radius,
            );
            assert!(brin.nodes[1].radius < end.radius, "le brin ne s'affine pas");
        }
        assert!(s.stems[1].nodes.last().unwrap().at.distance(s.stems[2].nodes.last().unwrap().at) > 0.5);
    }

    /// Sans le bois des rameaux, l'arbre garde ses branches et toutes ses
    /// feuilles, là où elles étaient.
    #[test]
    fn sans_rameaux_les_feuilles_restent() {
        let tree = Tree::oak();
        let full = grow(&tree);
        let bare = grow(&Tree { twigless: true, ..tree });
        assert!(full.stems.iter().any(|s| s.level >= TWIGS), "le chêne n'a pas de rameaux");
        assert!(bare.stems.iter().all(|s| s.level < TWIGS), "un rameau est resté");
        assert!(bare.stems.iter().any(|s| s.level == 1), "les branches sont parties avec");
        assert_eq!(full.leaves.len(), bare.leaves.len());
        for (a, b) in full.leaves.iter().zip(&bare.leaves) {
            assert_eq!(a.at, b.at, "une feuille a bougé");
        }
    }
}
