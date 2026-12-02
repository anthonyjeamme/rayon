//! Ce que l'année fait à un feuillage.
//!
//! Un arbre n'est pas le même en juillet et en janvier, et c'est la chose la
//! plus visible qu'une année puisse faire voir. Trois nombres suffisent à le
//! dire : ce qu'il **garde** de ses feuilles, de combien celles-ci ont
//! **séché**, et ce qui **reste au sol** de celles qui sont tombées.
//!
//! ## Une feuille est quelque part, jamais nulle part
//!
//! C'est la règle qui tient tout le reste. Chaque feuille du squelette porte
//! son rang dans la chute — voir [`crate::Leaf::shed`] —, et ce rang la place :
//! sur sa brindille tant qu'il est sous `keep`, au sol ensuite, et plus rien
//! quand elle a pourri. Le maillage n'en crée donc aucune et n'en jette
//! aucune : il les dessine là où elles sont. Un chêne d'hiver coûte exactement
//! ce que coûtait le même chêne d'été, et c'est ce qui permet de passer les
//! quatre saisons sans budget de triangles à tenir.
//!
//! ## Pourquoi ce n'est pas une date
//!
//! [`Season`] ne porte ni jour ni heure : trois fractions, et c'est tout. Un
//! arbre ne sait pas quel jour on est — il sait ce qu'il a perdu. C'est ce qui
//! permet de montrer un feuillage à demi tombé dans un banc d'essai sans
//! inventer une horloge, et de donner à un persistant un état qui n'existe
//! dans aucun mois — voir [`Season::EVERGREEN`].
//!
//! ## Chaque espèce a son année
//!
//! Le jour où un arbre lâche n'est pas le même pour tous, et c'est ce qui
//! fait qu'une rue d'octobre n'est pas d'une seule couleur : le bouleau est
//! nu quand le chêne roussit encore, et le chêne garde ses feuilles mortes
//! jusqu'au printemps. [`Shed`] porte ces quatre nombres-là, et il est écrit
//! dans le fichier de l'arbre — voir [`crate::Tree::shed`]. [`Season::of`]
//! reste le calendrier commun, celui de [`Shed::COMMON`].

use serde::{Deserialize, Serialize};

/// L'état d'un feuillage : trois fractions, de zéro à un.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Season {
    /// La part des feuilles encore sur l'arbre. Un l'été, zéro sur un arbre
    /// nu.
    pub keep: f32,
    /// La part de celles-ci qui a séché. Ce sont les prochaines à tomber :
    /// une feuille sèche avant de lâcher, et non au hasard dans la couronne.
    pub dry: f32,
    /// De ce qui est tombé, ce qui est encore au sol. Un sous un arbre qui
    /// vient de se dénuder, zéro au printemps quand le tapis est retourné à
    /// la terre.
    pub fallen: f32,
}

impl Season {
    /// Le plein été : tout le feuillage, vert, et rien au sol.
    ///
    /// C'est aussi l'état d'un **persistant** — un pin, un buisson de buis —,
    /// qui n'est l'état d'aucun mois en particulier : il ne jaunit pas et ne se
    /// dénude pas, donc l'année ne lui fait rien.
    pub const EVERGREEN: Season = Season { keep: 1.0, dry: 0.0, fallen: 0.0 };

    /// Le feuillage tel que l'année le fait, sur le calendrier **commun**.
    ///
    /// `year` va de zéro — le premier jour de l'été — à un, comme
    /// `pz2_core::Clock::year`. Les quatre saisons sont donc les quatre
    /// quarts, dans l'ordre été, automne, hiver, printemps.
    ///
    /// Pour l'année d'une espèce en particulier, voir [`Shed::season`] : c'est
    /// la même chose, avec ses quatre nombres au lieu de ceux de
    /// [`Shed::COMMON`].
    pub fn of(year: f32) -> Season {
        Shed::COMMON.season(year)
    }

    /// Le même feuillage, si la plante est persistante. Voir
    /// [`Season::EVERGREEN`].
    pub fn kept(self, evergreen: bool) -> Season {
        match evergreen {
            true => Season::EVERGREEN,
            false => self,
        }
    }

    /// La part des feuilles qui gît au sol : celles qui sont tombées, moins
    /// celles que la terre a reprises.
    pub fn ground(self) -> f32 {
        (1.0 - self.keep) * self.fallen.clamp(0.0, 1.0)
    }

    /// Vrai quand l'arbre est nu — rien sur ses brindilles.
    pub fn bare(self) -> bool {
        self.keep <= 0.01
    }

    /// Où en est le rang d'une feuille : sur sa brindille, au sol, ou plus
    /// nulle part. Voir [`crate::Leaf::shed`].
    pub fn place(self, shed: f32) -> Where {
        if shed < self.keep {
            return Where::Held;
        }
        match shed < self.keep + self.ground() {
            true => Where::Down,
            false => Where::Gone,
        }
    }

    /// Vrai quand cette feuille-là a séché sur sa brindille.
    ///
    /// Les plus sèches sont celles qui sont le plus près de tomber, et non des
    /// feuilles tirées au sort dans la couronne : une branche qui roussit le
    /// fait par plaques, et ces plaques sont celles qui partiront ensemble.
    pub fn dried(self, shed: f32) -> bool {
        self.keep > 1e-4 && shed / self.keep > 1.0 - self.dry
    }
}

impl Default for Season {
    /// Le plein été. C'est ce qu'un banc d'essai veut voir sans rien demander,
    /// et c'est l'arbre que le jeu montrait avant qu'il y ait des saisons.
    fn default() -> Self {
        Season::EVERGREEN
    }
}

/// Ce qu'une espèce fait de son année : quand elle roussit, à quelle vitesse
/// elle lâche, ce qu'elle garde de feuilles mortes l'hiver, et combien de
/// temps son tapis tient au sol.
///
/// Quatre nombres et non un calendrier écrit : le calendrier est le même pour
/// tous — [`Shed::COMMON`] —, et ceux-là ne font que le décaler, le resserrer
/// ou le retenir. C'est ce qui garantit qu'aucune espèce ne se dénude au mois
/// de juin, et ce qui permet de régler un arbre avec quatre curseurs plutôt
/// qu'avec douze dates.
///
/// Écrit dans le fichier de l'arbre — voir [`crate::Tree::shed`]. Absent, on
/// lit [`Shed::COMMON`] : un fichier écrit avant que les espèces aient leur
/// année décrit l'arbre qu'il décrivait.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Shed {
    /// De combien son automne est en avance sur le calendrier commun, en
    /// fraction d'année. Positif : il roussit et tombe plus tôt — un bouleau,
    /// un frêne. Négatif : il s'attarde — un chêne.
    pub early: f32,
    /// À quelle vitesse il se dépouille, un étant le calendrier commun. Deux :
    /// il met deux fois moins de temps. Un frêne se déshabille en une nuit de
    /// gel, un chêne y met six semaines.
    pub brisk: f32,
    /// La part de ses feuilles qu'il garde **mortes** tout l'hiver, de zéro à
    /// un — la marcescence du chêne, du charme et du hêtre.
    ///
    /// Elles ne tombent pas au froid : elles lâchent au débourrement, poussées
    /// par les neuves. C'est ce qui fait qu'une haie de charmes reste rousse
    /// et opaque en janvier alors que le bouleau d'à côté est nu.
    pub hold: f32,
    /// Ce que son tapis tient, de zéro à un. À un il est encore là au
    /// printemps — une feuille de chêne est épaisse et met l'hiver à
    /// disparaître. À zéro il est repris avant Noël.
    pub litter: f32,
}

impl Default for Shed {
    fn default() -> Self {
        Shed::COMMON
    }
}

impl Shed {
    /// Le calendrier commun : l'arbre de feuillus moyen, celui que
    /// [`Season::of`] donne.
    pub const COMMON: Shed = Shed { early: 0.0, brisk: 1.0, hold: 0.0, litter: 1.0 };

    /// De combien une espèce a le droit d'avancer ou de retarder son automne.
    const EARLIEST: f32 = 0.08;
    /// Les deux bouts de la vitesse de chute.
    const SLOWEST: f32 = 0.7;
    const QUICKEST: f32 = 3.0;
    /// Le dernier moment de l'année où un automne a le droit de finir.
    ///
    /// Au-delà il marcherait sur le débourrement, et un arbre qui perd ses
    /// feuilles pendant qu'il en refait ne ressemble à rien. C'est la borne
    /// qui rattrape un `brisk` très lent posé sur un `early` très négatif.
    const LAST: f32 = 0.70;

    /// Le feuillage de cette espèce-là à ce moment-là de l'année.
    ///
    /// Les trois courbes **se rejoignent au tour de l'année** quels que soient
    /// les quatre nombres : à `year = 1` elles valent ce qu'elles valent à
    /// zéro. Sans ça un arbre sauterait d'un état à l'autre entre le dernier
    /// jour du printemps et le premier de l'été, et c'est le seul jour de
    /// l'année où on l'aurait vu.
    pub fn season(self, year: f32) -> Season {
        let y = year.rem_euclid(1.0);
        let early = self.early.clamp(-Self::EARLIEST, Self::EARLIEST);
        let brisk = self.brisk.clamp(Self::SLOWEST, Self::QUICKEST);
        let hold = self.hold.clamp(0.0, 1.0);
        let litter = self.litter.clamp(0.0, 1.0);

        // Les deux courbes de l'automne : avancées de `early`, resserrées de
        // `brisk` autour de leur début, et arrêtées au plus tard à [`LAST`].
        let autumn = |from: f32, to: f32| {
            let from = from - early;
            let to = (from + (to - from) / brisk).clamp(from + 0.02, Self::LAST.max(from + 0.02));
            ramp(from, to, y)
        };
        // La chute est en retard sur le jaunissement : une feuille sèche
        // d'abord, et c'est ce qui fait qu'une couronne rousse tient trois
        // semaines avant de partir.
        let turn = autumn(0.27, 0.46);
        let fall = autumn(0.34, 0.60);
        // Le débourrement, au printemps : les feuilles neuves sont vertes,
        // donc il défait le jaunissement en même temps qu'il regarnit.
        let out = ramp(0.80, 0.93, y);
        // La chute des marcescentes, **juste avant** le débourrement et non
        // pendant : si l'arbre verdissait avec ses feuilles mortes encore aux
        // branches, le jaunissement qui s'en va les reverdirait sur place.
        let bud = ramp(0.70, 0.80, y);
        // Le tapis s'en va plus tôt que les feuilles ne reviennent : la terre
        // a l'hiver pour le reprendre, et un printemps qui verdit sur un
        // tapis intact se lit comme un automne.
        let gone = 0.60 + 0.16 * litter;
        let rot = ramp(gone, gone + 0.21, y);

        // Ce qui tient : ce qui n'est pas tombé, ou ce qu'il retient de mort.
        let held = (1.0 - fall).max(hold * (1.0 - bud));
        Season {
            keep: (held + out).clamp(0.0, 1.0),
            dry: (turn - out).clamp(0.0, 1.0),
            fallen: 1.0 - rot,
        }
    }
}

/// Où une feuille se trouve.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Where {
    /// Sur sa brindille.
    Held,
    /// Au sol, sous l'arbre.
    Down,
    /// Retournée à la terre : plus rien à dessiner.
    Gone,
}

/// La saison qu'on nomme, pour qui l'écrit à l'écran. Même découpage que
/// `pz2_core::clock::Season`, qu'on ne peut pas nommer d'ici — cette caisse ne
/// connaît pas l'horloge du monde.
pub fn told(year: f32) -> &'static str {
    match (year.rem_euclid(1.0) * 4.0) as u32 {
        0 => "ÉTÉ",
        1 => "AUTOMNE",
        2 => "HIVER",
        _ => "PRINTEMPS",
    }
}

/// La montée douce de zéro à un entre deux moments de l'année. La même courbe
/// que celle des nuanceurs : plate aux deux bouts, donc un feuillage ne se met
/// pas à tomber d'un coup le jour dit.
fn ramp(from: f32, to: f32, at: f32) -> f32 {
    let t = ((at - from) / (to - from)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::params::Tree;

    /// L'été plein, l'hiver nu, et l'automne entre les deux.
    #[test]
    fn lannee_denude_larbre_puis_le_regarnit() {
        // `fallen` ne dit rien l'été — il n'est rien tombé —, donc on juge
        // sur ce qui se voit : tout aux branches, rien de sec, rien au sol.
        let summer = Season::of(0.1);
        assert_eq!(summer.keep, 1.0, "l'été n'est pas plein : {summer:?}");
        assert_eq!(summer.dry, 0.0, "l'été a séché : {summer:?}");
        assert_eq!(summer.ground(), 0.0, "l'été a un tapis : {summer:?}");

        let autumn = Season::of(0.40);
        assert!(autumn.keep > 0.2 && autumn.keep < 0.9, "{autumn:?}");
        assert!(autumn.dry > 0.5, "l'automne ne roussit pas : {autumn:?}");
        assert!(autumn.ground() > 0.05, "rien au sol en automne : {autumn:?}");

        let winter = Season::of(0.62);
        assert!(winter.bare(), "l'hiver garde des feuilles : {winter:?}");
        assert!(winter.ground() > 0.9, "le tapis n'y est pas : {winter:?}");

        let spring = Season::of(0.90);
        assert!(spring.keep > 0.3, "le printemps ne regarnit pas : {spring:?}");
        assert!(spring.dry < 0.5, "les feuilles neuves sont sèches : {spring:?}");
        assert!(spring.ground() < 0.3, "le tapis traîne au printemps : {spring:?}");
    }

    /// Le tour de l'année ne se voit pas : les trois courbes se rejoignent.
    #[test]
    fn le_tour_de_lannee_ne_saute_pas() {
        let end = Season::of(0.999);
        let start = Season::of(0.0);
        assert!((end.keep - start.keep).abs() < 0.02, "{end:?} puis {start:?}");
        assert!((end.dry - start.dry).abs() < 0.02, "{end:?} puis {start:?}");
        assert!((end.ground() - start.ground()).abs() < 0.02, "{end:?} puis {start:?}");
    }

    /// Une feuille est quelque part et à un seul endroit : sur l'arbre, au
    /// sol, ou partie. Et ce qui est parti ne revient pas avant le printemps.
    #[test]
    fn une_feuille_est_a_un_seul_endroit() {
        for k in 0..=40 {
            let season = Season::of(k as f32 / 40.0);
            let mut held = 0;
            let mut down = 0;
            let mut gone = 0;
            const MANY: usize = 1000;
            for i in 0..MANY {
                let shed = (i as f32 + 0.5) / MANY as f32;
                match season.place(shed) {
                    Where::Held => held += 1,
                    Where::Down => down += 1,
                    Where::Gone => gone += 1,
                }
            }
            assert_eq!(held + down + gone, MANY, "{season:?}");
            let part = |n: usize| n as f32 / MANY as f32;
            assert!((part(held) - season.keep).abs() < 0.01, "{season:?} : {held} tenues");
            assert!((part(down) - season.ground()).abs() < 0.01, "{season:?} : {down} au sol");
        }
    }

    /// Un persistant ne connaît pas l'année.
    #[test]
    fn un_persistant_garde_tout() {
        for k in 0..12 {
            let season = Season::of(k as f32 / 12.0).kept(true);
            assert_eq!(season, Season::EVERGREEN, "au douzième {k}");
        }
    }

    /// Ce qui a séché est ce qui va tomber, et la part qui a séché est bien
    /// celle que la saison dit.
    #[test]
    fn ce_qui_seche_est_ce_qui_va_tomber() {
        let season = Season { keep: 0.8, dry: 0.25, fallen: 1.0 };
        const MANY: usize = 1000;
        let mut dried = 0;
        for i in 0..MANY {
            let shed = (i as f32 + 0.5) / MANY as f32;
            if season.place(shed) != Where::Held {
                continue;
            }
            if season.dried(shed) {
                dried += 1;
                // Et c'est bien dans le haut du rang de chute.
                assert!(shed > season.keep * 0.7, "{shed} a séché trop tôt");
            }
        }
        let part = dried as f32 / (MANY as f32 * season.keep);
        assert!((part - season.dry).abs() < 0.02, "{part} au lieu de {}", season.dry);
    }

    /// Un arbre nu ne fait pas sécher de feuilles qu'il n'a plus : la division
    /// par `keep` ne doit pas rendre n'importe quoi.
    #[test]
    fn un_arbre_nu_ne_seche_rien() {
        let winter = Season { keep: 0.0, dry: 1.0, fallen: 1.0 };
        assert!(!winter.dried(0.0), "une feuille sèche sur un arbre nu");
        assert_eq!(winter.place(0.0), Where::Down);
    }
    /// Les quelques années d'espèce qu'on veut pouvoir décrire, et les deux
    /// bouts de chaque réglage : c'est là que les courbes se marcheraient
    /// dessus.
    fn sheds() -> Vec<Shed> {
        let mut out = vec![Shed::COMMON, Tree::oak().shed, Tree::birch().shed, Tree::shrub().shed];
        for early in [-0.2, -0.08, 0.0, 0.08, 0.2] {
            for brisk in [0.3, 0.7, 1.0, 3.0, 9.0] {
                for hold in [0.0, 0.35, 1.0] {
                    for litter in [0.0, 0.5, 1.0] {
                        out.push(Shed { early, brisk, hold, litter });
                    }
                }
            }
        }
        out
    }

    /// Le tour de l'année ne saute pour **aucune** espèce, y compris celles
    /// dont les réglages sont hors des bornes : c'est ce que les `clamp` de
    /// [`Shed::season`] tiennent.
    #[test]
    fn aucune_espece_ne_saute_au_tour_de_lannee() {
        for shed in sheds() {
            let end = shed.season(0.999);
            let start = shed.season(0.0);
            assert!((end.keep - start.keep).abs() < 0.02, "{shed:?} : {end:?} puis {start:?}");
            assert!((end.dry - start.dry).abs() < 0.02, "{shed:?} : {end:?} puis {start:?}");
            let gap = (end.ground() - start.ground()).abs();
            assert!(gap < 0.02, "{shed:?} : {end:?} puis {start:?}");
        }
    }

    /// Et une feuille reste à un seul endroit quelle que soit l'espèce.
    #[test]
    fn une_espece_ne_perd_ni_ne_double_ses_feuilles() {
        for shed in sheds() {
            for k in 0..=40 {
                let season = shed.season(k as f32 / 40.0);
                for part in [season.keep, season.dry, season.fallen, season.ground()] {
                    assert!((0.0..=1.0).contains(&part), "{shed:?} au quarantième {k} : {season:?}");
                }
                assert!(season.keep + season.ground() <= 1.001, "{shed:?} : {season:?}");
            }
        }
    }

    /// Aucune espèce ne se dénude en été ni ne reste nue au printemps : les
    /// bornes de [`Shed`] tiennent son automne dans l'automne.
    #[test]
    fn aucune_espece_ne_se_denude_hors_saison() {
        for shed in sheds() {
            let summer = shed.season(0.15);
            assert!(summer.keep > 0.98, "{shed:?} se dénude en été : {summer:?}");
            let spring = shed.season(0.97);
            assert!(spring.keep > 0.9, "{shed:?} est encore nue au printemps : {spring:?}");
        }
    }

    /// Le calendrier commun est bien celui d'avant : [`Season::of`] n'est que
    /// [`Shed::COMMON`], au bit près.
    #[test]
    fn le_calendrier_commun_est_celui_de_tout_le_monde() {
        for k in 0..=100 {
            let year = k as f32 / 100.0;
            assert_eq!(Season::of(year), Shed::COMMON.season(year), "à {year}");
        }
    }

    /// Un chêne garde ses feuilles mortes tout l'hiver, et il les lâche au
    /// débourrement — pas au froid. C'est la marcescence, et c'est ce que
    /// `hold` décrit.
    #[test]
    fn un_chene_garde_ses_mortes_jusquau_printemps() {
        let oak = Tree::oak().shed;
        let winter = oak.season(0.65);
        assert!(!winter.bare(), "le chêne est nu en janvier : {winter:?}");
        assert!((winter.keep - oak.hold).abs() < 0.05, "il ne garde pas sa part : {winter:?}");
        // Et ce qu'il garde est mort : pas une feuille verte en janvier.
        assert!(winter.dry > 0.99, "ce qu'il garde est vert : {winter:?}");
        for i in 0..100 {
            let shed = (i as f32 + 0.5) / 100.0;
            if winter.place(shed) == Where::Held {
                assert!(winter.dried(shed), "{shed} tient encore en vert en janvier");
            }
        }
        // Il les lâche juste avant de refaire les neuves.
        let bud = oak.season(0.80);
        assert!(bud.bare(), "il verdit sans avoir lâché ses mortes : {bud:?}");
    }

    /// Le bouleau est nu quand le chêne roussit encore : c'est tout l'intérêt
    /// d'avoir une année par espèce plutôt qu'une pour toutes.
    #[test]
    fn le_bouleau_est_nu_avant_le_chene() {
        let birch = Tree::birch().shed.season(0.50);
        let oak = Tree::oak().shed.season(0.50);
        assert!(birch.bare(), "le bouleau tient encore à la mi-automne : {birch:?}");
        assert!(oak.keep > 0.5, "le chêne a déjà tout lâché : {oak:?}");
    }

    /// Et son tapis part le premier : une feuille fine ne passe pas l'hiver.
    #[test]
    fn le_tapis_du_bouleau_part_avant_celui_du_chene() {
        let birch = Tree::birch().shed.season(0.85);
        let oak = Tree::oak().shed.season(0.85);
        assert!(oak.ground() > birch.ground() * 3.0, "{oak:?} contre {birch:?}");
    }

    /// Un fichier qui ne dit rien de son année décrit le calendrier commun, et
    /// un fichier qui n'en dit qu'un bout garde le reste : c'est ce qui permet
    /// d'écrire `shed: (hold: 0.3)` à la main.
    #[test]
    fn une_annee_absente_est_lannee_commune() {
        assert_eq!(Shed::default(), Shed::COMMON);
        let bare: Shed = ron::from_str("()").expect("elle se relit");
        assert_eq!(bare, Shed::COMMON);
        let some: Shed = ron::from_str("(hold: 0.3)").expect("elle se relit");
        assert_eq!(some, Shed { hold: 0.3, ..Shed::COMMON });
    }
}
