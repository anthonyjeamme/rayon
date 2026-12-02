//! La COLLISION du personnage : une capsule contre une soupe de
//! triangles.
//!
//! Ce module ne connaît ni le raytracer, ni le monde, ni le viewer : il
//! reçoit des triangles en espace monde et répond « de combien faut-il te
//! pousser pour que tu ne sois plus dans la matière ». C'est délibéré —
//! la GÉOMÉTRIE DE COLLISION est une géométrie à part, jamais celle du
//! rendu. Le rendu choisit son niveau de détail par distance et par
//! frame ; une collision qui suivrait ces choix ferait traverser les murs
//! selon l'endroit d'où on les regarde.
//!
//! Ce qu'il fait : capsule verticale contre triangles, résolution par
//! poussée itérative, grille XZ en filtre large. Ce qu'il ne fait pas :
//! les corps dynamiques, les contacts persistants, les pentes glissantes,
//! le balayage continu (à grande vitesse et petit obstacle, on peut
//! passer au travers entre deux frames — voir `MAX_STEP`).

use glam::Vec3;

/// Le volume du personnage : un cylindre à bouts ronds, debout.
///
/// Une capsule plutôt qu'une boîte parce qu'elle n'a ni arête ni coin :
/// elle glisse le long des murs et par-dessus les petits reliefs au lieu
/// de s'y accrocher, et son contact avec un triangle se calcule sans cas
/// particulier.
#[derive(Clone, Copy, Debug)]
pub struct Capsule {
    /// Le point le plus bas, au sol — la position du personnage.
    pub foot: Vec3,
    /// Hauteur totale, bouts ronds compris.
    pub height: f32,
    pub radius: f32,
}

impl Capsule {
    /// Le SEGMENT intérieur : les deux centres des bouts ronds. Toute la
    /// géométrie se ramène à « distance d'un triangle à ce segment ».
    pub fn axis(&self) -> (Vec3, Vec3) {
        let r = self.radius.min(self.height * 0.5);
        (
            self.foot + Vec3::Y * r,
            self.foot + Vec3::Y * (self.height - r),
        )
    }

    fn bounds(&self) -> (Vec3, Vec3) {
        let r = Vec3::splat(self.radius);
        (
            self.foot - r,
            self.foot + Vec3::Y * self.height + r,
        )
    }
}

/// Au-delà de cette inclinaison, une surface est un MUR : sa poussée
/// reste horizontale. Sans ce garde-fou, un pan raide est une rampe et le
/// personnage grimpe les façades en marchant dedans (cos 45° ≈ 0,7).
const WALKABLE: f32 = 0.7;

/// La peau : on repousse d'un poil plus que la pénétration mesurée, sinon
/// le contact se re-déclenche à la frame suivante et le personnage
/// vibre.
const SKIN: f32 = 1e-3;

/// Combien de fois on repousse par appel. Un seul contact traité par
/// passe (le plus profond), donc il en faut plusieurs pour un coin — mais
/// pas beaucoup : chaque passe supprime une pénétration.
const PASSES: usize = 4;

/// Le pas maximal qu'une résolution accepte de faire d'un coup. Un
/// garde-fou, pas une fonctionnalité : si la géométrie est retournée ou
/// le personnage profondément enfoncé, mieux vaut le pousser lentement
/// qu'à l'autre bout de la carte.
pub const MAX_STEP: f32 = 1.0;

/// La soupe de collision d'une RÉGION : des triangles en espace monde,
/// plus une grille XZ pour ne pas tous les tester.
///
/// On la reconstruit quand le personnage change de secteur, pas à chaque
/// frame — c'est pour ça qu'elle possède ses triangles au lieu de les
/// emprunter.
pub struct CollisionWorld {
    tris: Vec<[Vec3; 3]>,
    /// L'origine XZ de la grille et la taille d'une cellule.
    origin: (f32, f32),
    cell: f32,
    dim: (usize, usize),
    /// Les indices de triangles par cellule (un triangle à cheval est
    /// dans plusieurs cellules).
    buckets: Vec<Vec<u32>>,
}

impl CollisionWorld {
    /// Vide : tout traverse. C'est l'état d'un monde sans obstacle
    /// déclaré, et le repli quand rien n'est chargé.
    pub fn empty() -> Self {
        Self {
            tris: Vec::new(),
            origin: (0.0, 0.0),
            cell: 1.0,
            dim: (0, 0),
            buckets: Vec::new(),
        }
    }

    /// Range les triangles dans une grille XZ de `cell` mètres. La taille
    /// de cellule s'agrandit d'office si la région est vaste : une grille
    /// de plusieurs millions de cases coûterait plus cher que le balayage
    /// qu'elle évite.
    pub fn new(tris: Vec<[Vec3; 3]>, cell: f32) -> Self {
        if tris.is_empty() {
            return Self::empty();
        }
        let (mut lo, mut hi) = ([f32::MAX; 2], [f32::MIN; 2]);
        for t in &tris {
            for v in t {
                lo[0] = lo[0].min(v.x);
                lo[1] = lo[1].min(v.z);
                hi[0] = hi[0].max(v.x);
                hi[1] = hi[1].max(v.z);
            }
        }
        const MAX_CELLS: usize = 1 << 18;
        let mut cell = cell.max(0.05);
        let (mut nx, mut nz);
        loop {
            nx = ((hi[0] - lo[0]) / cell).ceil() as usize + 1;
            nz = ((hi[1] - lo[1]) / cell).ceil() as usize + 1;
            if nx.saturating_mul(nz) <= MAX_CELLS {
                break;
            }
            cell *= 2.0;
        }
        let mut buckets = vec![Vec::new(); nx * nz];
        let origin = (lo[0], lo[1]);
        for (i, t) in tris.iter().enumerate() {
            let (x0, x1) = (
                t.iter().fold(f32::MAX, |a, v| a.min(v.x)),
                t.iter().fold(f32::MIN, |a, v| a.max(v.x)),
            );
            let (z0, z1) = (
                t.iter().fold(f32::MAX, |a, v| a.min(v.z)),
                t.iter().fold(f32::MIN, |a, v| a.max(v.z)),
            );
            let ix0 = ((x0 - origin.0) / cell) as usize;
            let ix1 = (((x1 - origin.0) / cell) as usize).min(nx - 1);
            let iz0 = ((z0 - origin.1) / cell) as usize;
            let iz1 = (((z1 - origin.1) / cell) as usize).min(nz - 1);
            for iz in iz0..=iz1 {
                for ix in ix0..=ix1 {
                    buckets[iz * nx + ix].push(i as u32);
                }
            }
        }
        Self {
            tris,
            origin,
            cell,
            dim: (nx, nz),
            buckets,
        }
    }

    pub fn is_empty(&self) -> bool {
        self.tris.is_empty()
    }

    pub fn triangle_count(&self) -> usize {
        self.tris.len()
    }

    /// Les indices candidats sous l'empreinte XZ d'une boîte. Un triangle
    /// à cheval sur plusieurs cellules revient plusieurs fois : le tester
    /// deux fois coûte moins cher que de dédupliquer.
    fn candidates(&self, lo: Vec3, hi: Vec3, out: &mut Vec<u32>) {
        out.clear();
        if self.dim.0 == 0 {
            return;
        }
        let clamp = |v: f32, origin: f32, n: usize| -> usize {
            (((v - origin) / self.cell).floor().max(0.0) as usize).min(n - 1)
        };
        let (ix0, ix1) = (
            clamp(lo.x, self.origin.0, self.dim.0),
            clamp(hi.x, self.origin.0, self.dim.0),
        );
        let (iz0, iz1) = (
            clamp(lo.z, self.origin.1, self.dim.1),
            clamp(hi.z, self.origin.1, self.dim.1),
        );
        for iz in iz0..=iz1 {
            for ix in ix0..=ix1 {
                out.extend_from_slice(&self.buckets[iz * self.dim.0 + ix]);
            }
        }
    }

    /// De combien faut-il déplacer la capsule pour qu'elle ne soit plus
    /// dans la matière ? `Vec3::ZERO` si elle est déjà libre.
    ///
    /// On traite UN contact par passe — le plus profond — et on
    /// recommence : c'est ce qui fait qu'un coin (deux murs) se résout,
    /// alors que sommer les poussées d'un coup les ferait se combattre et
    /// laisserait le personnage dedans.
    pub fn resolve(&self, capsule: &Capsule) -> Vec3 {
        if self.tris.is_empty() {
            return Vec3::ZERO;
        }
        let mut offset = Vec3::ZERO;
        let mut cands = Vec::new();
        for _ in 0..PASSES {
            let moved = Capsule {
                foot: capsule.foot + offset,
                ..*capsule
            };
            let (lo, hi) = moved.bounds();
            self.candidates(lo, hi, &mut cands);
            let (a, b) = moved.axis();
            let mut best: Option<(Vec3, f32)> = None;
            for &i in &cands {
                let t = &self.tris[i as usize];
                if let Some((n, d)) = contact(a, b, moved.radius, t) {
                    if best.is_none_or(|(_, bd)| d > bd) {
                        best = Some((n, d));
                    }
                }
            }
            let Some((n, depth)) = best else { break };
            // Un mur ne se grimpe pas : sa poussée reste dans le plan.
            let push = if n.y.abs() < WALKABLE {
                Vec3::new(n.x, 0.0, n.z).normalize_or_zero() * (depth + SKIN)
            } else {
                n * (depth + SKIN)
            };
            if push.length_squared() < 1e-10 {
                break;
            }
            offset += push;
            if offset.length() > MAX_STEP {
                offset = offset.normalize_or_zero() * MAX_STEP;
                break;
            }
        }
        offset
    }
}

/// Le contact entre le segment d'une capsule et un triangle : la
/// direction dans laquelle pousser, et de combien.
///
/// On cherche le couple de points les plus proches entre le segment et le
/// triangle. Pas de formule fermée simple : on part du point où l'axe
/// traverse le plan du triangle (le bon candidat dans l'écrasante
/// majorité des cas) et on alterne deux fois « point du triangle le plus
/// proche du segment » / « point du segment le plus proche du triangle ».
/// Ça converge en une ou deux itérations sur des triangles de la taille
/// d'un personnage.
fn contact(a: Vec3, b: Vec3, radius: f32, t: &[Vec3; 3]) -> Option<(Vec3, f32)> {
    let n = (t[1] - t[0]).cross(t[2] - t[0]);
    let n2 = n.length_squared();
    // Triangle dégénéré (arête nulle) : pas de plan, pas de contact.
    if n2 < 1e-16 {
        return None;
    }
    let n = n / n2.sqrt();
    let denom = n.dot(b - a);
    let mut p = if denom.abs() > 1e-6 {
        a.lerp(b, (n.dot(t[0] - a) / denom).clamp(0.0, 1.0))
    } else {
        // Axe parallèle au plan : n'importe quel point de l'axe est à la
        // même distance du plan, on part du milieu.
        (a + b) * 0.5
    };
    let mut q = closest_on_triangle(p, t);
    for _ in 0..2 {
        p = closest_on_segment(q, a, b);
        q = closest_on_triangle(p, t);
    }
    let d = p - q;
    let len = d.length();
    if len >= radius {
        return None;
    }
    // Pile sur la surface : la direction n'est plus définie, on prend la
    // normale du triangle (et l'orientation de l'axe décide du côté).
    let dir = if len > 1e-5 {
        d / len
    } else if n.dot((a + b) * 0.5 - t[0]) >= 0.0 {
        n
    } else {
        -n
    };
    Some((dir, radius - len))
}

/// Le point du segment [a, b] le plus proche de `p`.
fn closest_on_segment(p: Vec3, a: Vec3, b: Vec3) -> Vec3 {
    let ab = b - a;
    let t = (p - a).dot(ab) / ab.length_squared().max(1e-12);
    a + ab * t.clamp(0.0, 1.0)
}

/// Le point du triangle le plus proche de `p` — les régions de Voronoï
/// du triangle (trois sommets, trois arêtes, l'intérieur), méthode
/// classique d'Ericson. Aucune racine carrée, aucune division tant qu'on
/// tombe sur un sommet ou une arête.
fn closest_on_triangle(p: Vec3, t: &[Vec3; 3]) -> Vec3 {
    let (a, b, c) = (t[0], t[1], t[2]);
    let (ab, ac) = (b - a, c - a);
    let ap = p - a;
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return a;
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return b;
    }
    let vc = d1 * d4 - d3 * d2;
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return a + ab * (d1 / (d1 - d3));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return c;
    }
    let vb = d5 * d2 - d1 * d6;
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return a + ac * (d2 / (d2 - d6));
    }
    let va = d3 * d6 - d5 * d4;
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        return b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
    }
    let denom = 1.0 / (va + vb + vc);
    a + ab * (vb * denom) + ac * (vc * denom)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Un quadrilatère vertical (un mur) dans le plan x = 0, de z = −5 à
    /// z = 5 et de y = 0 à y = 4.
    fn mur() -> Vec<[Vec3; 3]> {
        let p = |y: f32, z: f32| Vec3::new(0.0, y, z);
        vec![
            [p(0.0, -5.0), p(4.0, -5.0), p(4.0, 5.0)],
            [p(0.0, -5.0), p(4.0, 5.0), p(0.0, 5.0)],
        ]
    }

    /// Une dalle horizontale à y = 0,5, de −2 à 2 dans les deux sens.
    fn dalle(y: f32) -> Vec<[Vec3; 3]> {
        let p = |x: f32, z: f32| Vec3::new(x, y, z);
        vec![
            [p(-2.0, -2.0), p(2.0, -2.0), p(2.0, 2.0)],
            [p(-2.0, -2.0), p(2.0, 2.0), p(-2.0, 2.0)],
        ]
    }

    fn perso(x: f32, y: f32, z: f32) -> Capsule {
        Capsule {
            foot: Vec3::new(x, y, z),
            height: 1.8,
            radius: 0.35,
        }
    }

    /// Loin du mur : rien ne bouge. Une collision qui déplace un
    /// personnage libre est pire qu'une collision absente.
    #[test]
    fn libre_ne_bouge_pas() {
        let w = CollisionWorld::new(mur(), 1.0);
        assert_eq!(w.resolve(&perso(3.0, 0.0, 0.0)), Vec3::ZERO);
        assert_eq!(w.resolve(&perso(-3.0, 0.0, 0.0)), Vec3::ZERO);
        // Au-delà du bout du mur, même à x = 0.
        assert_eq!(w.resolve(&perso(0.0, 0.0, 9.0)), Vec3::ZERO);
    }

    /// Enfoncé dans le mur : on ressort DU CÔTÉ D'OÙ ON VIENT, et juste
    /// assez pour que le rayon passe.
    #[test]
    fn le_mur_repousse_du_bon_cote() {
        let w = CollisionWorld::new(mur(), 1.0);
        for &x in &[0.2f32, 0.34, -0.2, -0.34] {
            let c = perso(x, 0.0, 0.0);
            let push = w.resolve(&c);
            assert_eq!(
                push.x.signum(),
                x.signum(),
                "x = {x} : repoussé du mauvais côté ({push:?})"
            );
            let apres = (x + push.x).abs();
            assert!(
                (0.35..0.36).contains(&apres),
                "x = {x} : sorti à {apres} au lieu de ~0,35"
            );
            // Un mur ne soulève pas : la poussée reste horizontale.
            assert!(push.y.abs() < 1e-6, "le mur a soulevé de {}", push.y);
        }
    }

    /// Le mur ARRÊTE, il ne glisse pas de côté : marcher dedans de face
    /// annule l'avance et ne dévie pas le long du mur.
    #[test]
    fn le_mur_ne_devie_pas() {
        let w = CollisionWorld::new(mur(), 1.0);
        let c = perso(0.1, 0.0, 1.0);
        let push = w.resolve(&c);
        assert!(push.z.abs() < 1e-6, "dévié de {} en z", push.z);
    }

    /// Une DALLE basse se monte : la poussée est verticale, le personnage
    /// se retrouve dessus. C'est la marche d'escalier gratuite qu'offre
    /// une capsule.
    #[test]
    fn on_monte_sur_une_dalle() {
        let w = CollisionWorld::new(dalle(0.5), 1.0);
        let c = perso(0.0, 0.0, 0.0);
        let push = w.resolve(&c);
        assert!(push.y > 0.0, "pas soulevé : {push:?}");
        let pieds = c.foot.y + push.y;
        assert!(
            (0.5..0.52).contains(&pieds),
            "pieds à {pieds} au lieu de ~0,5"
        );
    }

    /// Un COIN (deux murs perpendiculaires) : les deux pénétrations sont
    /// résolues, pas seulement la plus profonde. C'est ce que les passes
    /// achètent — une seule laisserait le personnage dans le second mur.
    #[test]
    fn le_coin_se_resout_entierement() {
        let mut tris = mur();
        // Le second mur, dans le plan z = 0.
        let p = |y: f32, x: f32| Vec3::new(x, y, 0.0);
        tris.push([p(0.0, -5.0), p(4.0, 5.0), p(4.0, -5.0)]);
        tris.push([p(0.0, -5.0), p(0.0, 5.0), p(4.0, 5.0)]);
        let w = CollisionWorld::new(tris, 1.0);
        let c = perso(0.15, 0.0, 0.15);
        let push = w.resolve(&c);
        let apres = Capsule {
            foot: c.foot + push,
            ..c
        };
        assert!(
            w.resolve(&apres).length() < 1e-4,
            "encore dans la matière après résolution : {:?}",
            w.resolve(&apres)
        );
    }

    /// Un monde vide ne coûte rien et ne fait rien.
    #[test]
    fn un_monde_vide_laisse_passer() {
        let w = CollisionWorld::empty();
        assert!(w.is_empty());
        assert_eq!(w.resolve(&perso(0.0, 0.0, 0.0)), Vec3::ZERO);
    }

    /// La grille est un FILTRE, pas une réponse : elle doit donner
    /// exactement le même résultat que le balayage complet, quelle que
    /// soit la taille des cellules — y compris minuscules devant les
    /// triangles (un triangle occupe alors des dizaines de cases).
    #[test]
    fn la_grille_ne_change_pas_le_verdict() {
        let reference = CollisionWorld::new(mur(), 1000.0); // une seule case
        for cell in [0.1f32, 0.5, 2.0, 50.0] {
            let w = CollisionWorld::new(mur(), cell);
            for x in [-0.3f32, -0.1, 0.1, 0.3, 2.0] {
                let c = perso(x, 0.0, 0.0);
                let (a, b) = (reference.resolve(&c), w.resolve(&c));
                assert!(
                    (a - b).length() < 1e-5,
                    "cell={cell} x={x} : {a:?} vs {b:?}"
                );
            }
        }
    }

    /// Un triangle dégénéré (deux sommets confondus) n'a pas de plan :
    /// il doit être ignoré, pas produire une normale NaN qui téléporte le
    /// personnage.
    #[test]
    fn un_triangle_degenere_est_ignore() {
        let p = Vec3::ZERO;
        let w = CollisionWorld::new(vec![[p, p, p], [p, Vec3::X, Vec3::X]], 1.0);
        let push = w.resolve(&perso(0.0, 0.0, 0.0));
        assert!(push.is_finite(), "poussée non finie : {push:?}");
    }

    /// Le garde-fou : même très enfoncé, une résolution ne téléporte pas.
    #[test]
    fn la_poussee_reste_bornee() {
        let w = CollisionWorld::new(mur(), 1.0);
        let mut c = perso(0.0, 0.0, 0.0);
        c.radius = 5.0; // une capsule absurde : pénétration énorme
        assert!(w.resolve(&c).length() <= MAX_STEP + 1e-5);
    }
}
