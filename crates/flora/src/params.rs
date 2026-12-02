//! Les nombres qui font un arbre.
//!
//! Le modèle est celui de Weber et Penn — *Creation and Rendering of
//! Realistic Trees*, SIGGRAPH 1995 —, tel qu'Arbaro, le *Sapling* de Blender
//! et la plupart des générateurs d'arbres l'ont repris depuis. Un arbre y est
//! un tronc qui porte des branches, qui portent des rameaux, qui portent des
//! brindilles, et chaque **niveau** se règle avec la même poignée de nombres :
//! combien de tiges, quelle longueur par rapport à la porteuse, quel angle
//! avec elle, comment elles tournent autour, comment elles se courbent.
//!
//! On a gardé de l'article ce qui se voit à la distance où le jeu regarde ses
//! arbres, et pas plus : ni les lobes du tronc, ni la taille par élagage, ni
//! la courbure en S. Les noms sont traduits mais la doc de chaque champ donne
//! celui de l'article, pour qu'on puisse recopier les tables de ses annexes.
//!
//! Tout est en **mètres et en degrés**, sauf ce qui est dit fraction.

use serde::{Deserialize, Serialize};

use crate::season::Shed;

/// La silhouette de la couronne : elle décide de la longueur des branches
/// selon leur hauteur sur le tronc. C'est le `Shape` de l'article.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Shape {
    Conical,
    Spherical,
    Hemispherical,
    Cylindrical,
    TaperedCylindrical,
    Flame,
    InverseConical,
    TendFlame,
}

impl Shape {
    pub const ALL: [Shape; 8] = [
        Shape::Conical,
        Shape::Spherical,
        Shape::Hemispherical,
        Shape::Cylindrical,
        Shape::TaperedCylindrical,
        Shape::Flame,
        Shape::InverseConical,
        Shape::TendFlame,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Shape::Conical => "CÔNE",
            Shape::Spherical => "BOULE",
            Shape::Hemispherical => "DEMI-BOULE",
            Shape::Cylindrical => "CYLINDRE",
            Shape::TaperedCylindrical => "CYLINDRE EFFILÉ",
            Shape::Flame => "FLAMME",
            Shape::InverseConical => "CÔNE RENVERSÉ",
            Shape::TendFlame => "FLAMME DOUCE",
        }
    }

    /// Le `ShapeRatio` de l'article : de combien une branche est longue selon
    /// sa place sur le tronc. `r` va de zéro à la cime à un au pied de la
    /// couronne ; le résultat est une fraction de la longueur maximale.
    pub fn ratio(self, r: f32) -> f32 {
        let r = r.clamp(0.0, 1.0);
        match self {
            Shape::Conical => 0.2 + 0.8 * r,
            Shape::Spherical => 0.2 + 0.8 * (std::f32::consts::PI * r).sin(),
            Shape::Hemispherical => 0.2 + 0.8 * (0.5 * std::f32::consts::PI * r).sin(),
            Shape::Cylindrical => 1.0,
            Shape::TaperedCylindrical => 0.5 + 0.5 * r,
            Shape::Flame => {
                if r <= 0.7 {
                    r / 0.7
                } else {
                    (1.0 - r) / 0.3
                }
            }
            Shape::InverseConical => 1.0 - 0.8 * r,
            Shape::TendFlame => {
                if r <= 0.7 {
                    0.5 + 0.5 * r / 0.7
                } else {
                    0.5 + 0.5 * (1.0 - r) / 0.3
                }
            }
        }
    }
}

/// Un niveau de l'arbre : le tronc est le niveau 0, les branches le 1, les
/// rameaux le 2, les brindilles le 3. Les mêmes nombres à chaque niveau, et
/// c'est ce qui fait qu'un arbre se règle avec quatre lignes qui se lisent
/// pareil.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Level {
    /// Combien de tiges de ce niveau chaque porteuse porte au plus
    /// (`nBranches`). Ignoré au niveau 0 : il n'y a qu'un tronc.
    pub count: u32,
    /// La longueur, en fraction de la porteuse (`nLength`). Au niveau 0, en
    /// fraction de la hauteur de l'arbre.
    pub length: f32,
    /// Ce qu'on tire au sort autour (`nLengthV`), même unité.
    pub length_var: f32,
    /// L'angle avec la porteuse, en degrés (`nDownAngle`). Zéro : dans son
    /// axe ; quatre-vingt-dix : perpendiculaire. Ignoré au niveau 0.
    pub down: f32,
    /// Ce qu'on tire au sort autour (`nDownAngleV`). **Négatif**, ce n'est
    /// plus un hasard mais une pente : les tiges du pied de la porteuse
    /// retombent et celles de sa cime se dressent, comme sur un peuplier.
    pub down_var: f32,
    /// De combien chaque tige tourne autour de la porteuse par rapport à la
    /// précédente, en degrés (`nRotate`). L'angle d'or, 137,5, est ce que la
    /// nature fait le plus souvent.
    pub rotate: f32,
    pub rotate_var: f32,
    /// De combien la tige se courbe sur toute sa longueur, en degrés
    /// (`nCurve`). Positif : elle s'écarte de la porteuse ; négatif : elle se
    /// redresse vers elle — vers le ciel, pour une branche.
    pub curve: f32,
    /// Ce qu'on tire au sort autour, réparti sur les segments (`nCurveV`).
    pub curve_var: f32,
    /// En combien de segments la tige est dessinée (`nCurveRes`). C'est la
    /// résolution de la courbe et des tubes du maillage.
    pub segments: u32,
    /// De combien la tige s'amincit de son pied à sa pointe (`nTaper`), de
    /// zéro — un tube — à un — une pointe.
    pub taper: f32,
    /// Combien de fourches par segment, en moyenne (`nSegSplits`). Un demi :
    /// la tige se dédouble un segment sur deux. Zéro pour la plupart des
    /// arbres ; c'est ce qui fait la ramure d'un chêne.
    pub splits: f32,
    /// L'angle entre les deux brins d'une fourche, en degrés (`nSplitAngle`).
    pub split_angle: f32,
    pub split_angle_var: f32,
}

impl Level {
    /// Un niveau qui ne fait rien : de quoi remplir les cases inutilisées d'un
    /// arbre à deux niveaux sans y écrire n'importe quoi.
    pub const NONE: Level = Level {
        count: 0,
        length: 0.0,
        length_var: 0.0,
        down: 0.0,
        down_var: 0.0,
        rotate: 0.0,
        rotate_var: 0.0,
        curve: 0.0,
        curve_var: 0.0,
        segments: 1,
        taper: 1.0,
        splits: 0.0,
        split_angle: 0.0,
        split_angle_var: 0.0,
    };
}

/// Combien de niveaux un arbre peut avoir au plus. Quatre suffit à tout ce
/// que l'article montre, et un cinquième ferait des brindilles de deux
/// centimètres qu'aucune caméra du jeu ne verrait.
pub const LEVELS: usize = 4;

/// Un arbre entier, tel qu'on l'écrit dans un fichier de contenu.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Tree {
    pub name: String,
    pub shape: Shape,
    /// La hauteur nominale, en mètres (`Scale`). Le tronc en fait
    /// `level[0].length` fois.
    pub height: f32,
    pub height_var: f32,
    /// Combien de niveaux sont dessinés, de un à [`LEVELS`].
    pub levels: u32,
    /// La part du tronc qui ne porte rien, en fraction de sa longueur
    /// (`BaseSize`). C'est la hauteur sous laquelle on passe.
    pub base: f32,
    /// Combien de brins de plus le tronc fait au pied de la couronne
    /// (`BaseSplits`) : un, il se fend en deux. Zéro presque toujours.
    pub base_splits: u32,
    /// Le rayon du tronc à sa base, en fraction de sa longueur (`Ratio`).
    pub ratio: f32,
    /// De combien une tige est plus fine que sa porteuse quand elle est plus
    /// courte (`RatioPower`) : le rayon suit la longueur à cette puissance.
    pub ratio_power: f32,
    /// L'évasement du pied du tronc (`Flare`) : à un, le pied fait deux fois
    /// le rayon du tronc.
    pub flare: f32,
    /// De combien les branches se redressent vers le ciel en poussant
    /// (`AttractionUp`). Négatif, elles retombent : un saule pleureur.
    pub attraction: f32,
    /// Ce qui fait qu'un tronc n'est pas un cône tourné : les contreforts du
    /// pied et les irrégularités de l'écorce — voir [`Foot`].
    ///
    /// Absent d'un fichier, le tronc reste rond : un arbre écrit avant ne
    /// change pas de silhouette.
    #[serde(default)]
    pub foot: Foot,
    pub level: [Level; LEVELS],

    /// Combien de feuilles chaque tige du dernier niveau porte au plus
    /// (`Leaves`).
    pub leaves: u32,
    /// La longueur d'une feuille, en mètres.
    pub leaf_length: f32,
    /// Sa largeur, en fraction de sa longueur.
    pub leaf_width: f32,
    /// L'angle entre la feuille et sa brindille, en degrés. La feuille
    /// **part** de la brindille et s'en écarte de cet angle.
    pub leaf_down: f32,
    pub leaf_down_var: f32,
    /// De combien chaque feuille tourne autour de la brindille par rapport à
    /// la précédente, en degrés.
    pub leaf_rotate: f32,
    /// De combien la feuille se tourne vers le ciel, de zéro à un. À zéro sa
    /// face regarde le plus haut qu'elle peut sans quitter l'axe de son
    /// pétiole ; à un elle est à plat, face au ciel.
    pub leaf_bend: f32,
    /// Vers quoi la normale d'éclairage d'une feuille est tirée, de zéro à un.
    /// À zéro c'est la face du plan ; à un c'est la direction qui va du
    /// milieu de la couronne à la feuille, comme si le feuillage était une
    /// boule pleine. C'est ce qui fait qu'un feuillage de rectangles s'éclaire
    /// comme un volume et non comme un tas de cartes. Voir `crate::mesh`.
    pub leaf_shade: f32,
    /// Le bout de tige entre la brindille et la feuille, en mètres.
    ///
    /// À zéro quand l'image de la feuille porte déjà son pétiole : sinon la
    /// feuille est posée dans le vide, à un centimètre de sa brindille.
    pub petiole: f32,
    /// Le nom du fichier de l'image des feuilles, dans `assets/flora/`. Vide :
    /// le feuillage sort en rectangles pleins de la couleur du feuillage.
    ///
    /// Un nom et non des pixels : un arbre est un document de contenu, et deux
    /// arbres qui partagent une image ne la chargent qu'une fois. Ce que
    /// l'image doit respecter — la tige en bas, le fond magenta — est dans
    /// [`crate::art`].
    pub leaf_image: String,
    /// Le nom du fichier de l'écorce, dans `assets/flora/`. Vide : le bois
    /// sort de sa couleur.
    ///
    /// Un carrelage qui se raccorde à lui-même : il est répété sur toute la
    /// longueur d'une tige, et il fait une fois le tour du bois quel que soit
    /// son rayon.
    pub bark_image: String,

    /// La couleur de l'écorce et celle du feuillage, rouge vert bleu.
    pub bark: [f32; 3],
    pub foliage: [f32; 3],
    /// La couleur d'une feuille sèche : celle de l'automne, et celle du tapis
    /// au sol — voir [`crate::Season`].
    ///
    /// `None` : tirée du feuillage par [`dried`], et c'est ce qu'on veut la
    /// plupart du temps — un vert clair donne un automne jaune, un vert sombre
    /// un automne brun, et rien n'a eu à être choisi. On l'écrit quand une
    /// espèce a un automne qui n'est pas celui de son été : un érable rouge
    /// vif, un ginkgo jaune d'or.
    #[serde(default)]
    pub dry: Option<[f32; 3]>,
    /// Vrai pour un persistant : il ne jaunit pas et ne se dénude pas, quelle
    /// que soit la saison — voir [`crate::Season::EVERGREEN`].
    ///
    /// Le sapin, et tout ce qui porte des aiguilles. Faux par défaut, donc un
    /// fichier écrit avant les saisons décrit un arbre qui les suit.
    #[serde(default)]
    pub evergreen: bool,
    /// Vrai : les rameaux n'ont pas de bois, seulement leurs feuilles — voir
    /// [`crate::skeleton::grow`].
    ///
    /// Pour un arbre dont l'image de feuille porte déjà son rameau, comme le
    /// cerisier : vu d'en haut, le bois des rameaux est sous le feuillage, et
    /// il n'y a que le tronc et les branches qui se lisent. Ce qu'on retire,
    /// ce sont des triangles qui ne se voient pas. Faux par défaut, donc un
    /// fichier écrit avant garde son bois.
    #[serde(default)]
    pub twigless: bool,
    /// Son année à lui : quand il roussit, à quelle vitesse il lâche, ce qu'il
    /// garde de feuilles mortes l'hiver, ce que son tapis tient — voir
    /// [`Shed`].
    ///
    /// Ignoré par un persistant, qui n'a pas d'année. Absent d'un fichier, on
    /// lit le calendrier commun : un arbre écrit avant que les espèces aient
    /// la leur ne change pas de silhouette.
    #[serde(default)]
    pub shed: Shed,
    /// De combien le vent le penche — voir `pz2_render::props::Piece::sway`.
    pub sway: f32,
    /// La graine du tirage : deux arbres de mêmes nombres et de même graine
    /// sont le même arbre, au sommet près.
    pub seed: u32,
}

/// Le tronc hors du cercle : des contreforts au pied, des bosses le long.
///
/// Un vrai tronc n'est jamais rond au sol. Il se prolonge en quatre, cinq, six
/// renflements qui plongent vers les racines et s'effacent à hauteur d'homme ;
/// plus haut il reste bosselé, sans que ça se voie autrement qu'en lumière
/// rasante. Rien de ça n'ajoute de triangle au tube : ce sont ses sommets qui
/// s'écartent du cercle — voir `crate::mesh::tube`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Foot {
    /// Combien de contreforts. Zéro : le pied est rond.
    pub lobes: u32,
    /// De combien un contrefort sort du tronc, en fraction de son rayon.
    pub depth: f32,
    /// La hauteur sur laquelle ils s'effacent, en mètres.
    pub rise: f32,
    /// Les bosses de tout le tronc, en fraction de son rayon. Quelques
    /// centièmes suffisent : au-delà, le tronc ondule.
    pub gnarl: f32,
}

/// Les deux matières d'une plante, et rien de la façon dont elle a poussé.
///
/// Ce que le maillage regarde, et ce que le disque lit. Séparé de [`Tree`]
/// parce qu'un buisson taillé — voir [`crate::bush`] — n'a pas poussé du tout
/// et s'habille pourtant exactement pareil : même image de feuille, même
/// écorce, même normale d'éclairage, même vent.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Look {
    pub bark: [f32; 3],
    pub foliage: [f32; 3],
    /// Voir [`Tree::dry`], déjà tranchée : le maillage ne se demande pas d'où
    /// la couleur vient.
    #[serde(default)]
    pub dry: [f32; 3],
    /// Voir [`Tree::leaf_shade`].
    pub leaf_shade: f32,
    /// Voir [`Tree::sway`].
    pub sway: f32,
    /// Voir [`Tree::leaf_image`].
    pub leaf_image: String,
    /// Voir [`Tree::bark_image`].
    pub bark_image: String,
    /// Le carrelage du fond d'un buisson taillé — voir [`crate::bush`]. Vide
    /// pour un arbre, qui n'a pas de fond : on voit à travers son feuillage,
    /// et c'est ce qu'on veut d'un arbre.
    pub core_image: String,
}

/// La couleur d'une feuille sèche, tirée de celle du feuillage vert.
///
/// Une feuille qui meurt perd sa chlorophylle et laisse ce qu'il y avait
/// dessous : des caroténoïdes, qui vont du jaune au brun-rouge. Donc du vert
/// on ne garde que sa **clarté** — un feuillage clair donne un automne jaune,
/// un feuillage sombre un automne brun —, et on la repose sur le roux.
///
/// Une règle et non une couleur fixe, parce qu'une couleur fixe aurait donné
/// le même automne au bouleau et au chêne, et qu'une rue d'octobre n'est
/// justement pas d'une seule couleur. Voir [`Tree::dry`] pour l'écraser.
pub fn dried(foliage: [f32; 3]) -> [f32; 3] {
    let light = 0.3 * foliage[0] + 0.6 * foliage[1] + 0.1 * foliage[2];
    [(light * 1.15 + 0.20).min(1.0), light * 0.62, light * 0.20]
}

impl Tree {
    /// Les arbres qu'on sait faire, dans l'ordre du panneau.
    pub const PRESETS: [&'static str; 4] = ["CHÊNE", "BOULEAU", "SAPIN", "ARBUSTE"];

    pub fn preset(k: usize) -> Tree {
        match k % Self::PRESETS.len() {
            0 => Self::oak(),
            1 => Self::birch(),
            2 => Self::pine(),
            _ => Self::shrub(),
        }
    }

    /// Ses deux matières, pour le maillage et pour le disque.
    pub fn look(&self) -> Look {
        Look {
            bark: self.bark,
            foliage: self.foliage,
            dry: self.dry.unwrap_or_else(|| dried(self.foliage)),
            leaf_shade: self.leaf_shade,
            sway: self.sway,
            leaf_image: self.leaf_image.clone(),
            bark_image: self.bark_image.clone(),
            core_image: String::new(),
        }
    }

    /// Le rang de cet arbre dans [`Tree::PRESETS`], par son nom.
    pub fn rank(&self) -> Option<usize> {
        Self::PRESETS.iter().position(|n| *n == self.name)
    }

    /// Son nom réduit à ce qui tient dans un nom de fichier et dans un
    /// identifiant : en minuscules, sans accent, sans espace.
    ///
    /// C'est ce qui suit `tree:` dans un niveau écrit, et ce qui nomme son
    /// `.ron` quand on l'enregistre. Un identifiant ne doit pas changer parce
    /// qu'on a écrit CHÊNE au lieu de CHENE.
    pub fn slug(name: &str) -> String {
        name.chars()
            .map(|c| match c.to_lowercase().next().unwrap_or(c) {
                'é' | 'è' | 'ê' | 'ë' => 'e',
                'à' | 'â' => 'a',
                'ô' => 'o',
                'î' | 'ï' => 'i',
                'û' | 'ù' => 'u',
                'ç' => 'c',
                ' ' => '_',
                c => c,
            })
            .collect()
    }

    /// Un chêne : la table *Black Oak* de l'article, à l'élagage près. Une
    /// couronne en demi-boule, un tronc court qui se fend en deux, des
    /// branches qui fourchent.
    pub fn oak() -> Tree {
        Tree {
            name: "CHÊNE".into(),
            shape: Shape::Hemispherical,
            height: 10.0,
            height_var: 1.0,
            levels: 3,
            base: 0.05,
            base_splits: 1,
            ratio: 0.018,
            ratio_power: 1.3,
            flare: 1.2,
            attraction: 0.8,
            foot: Foot { lobes: 5, depth: 0.45, rise: 1.4, gnarl: 0.06 },
            level: [
                Level {
                    count: 1,
                    length: 1.0,
                    length_var: 0.0,
                    down: 0.0,
                    down_var: 0.0,
                    rotate: 0.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 90.0,
                    segments: 8,
                    taper: 0.95,
                    splits: 0.4,
                    split_angle: 10.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 25,
                    length: 0.8,
                    length_var: 0.1,
                    down: 30.0,
                    down_var: -30.0,
                    rotate: 80.0,
                    rotate_var: 0.0,
                    curve: 40.0,
                    curve_var: 150.0,
                    segments: 10,
                    taper: 1.0,
                    splits: 0.2,
                    split_angle: 10.0,
                    split_angle_var: 10.0,
                },
                Level {
                    count: 42,
                    length: 0.2,
                    length_var: 0.05,
                    down: 45.0,
                    down_var: 10.0,
                    rotate: 140.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 30.0,
                    segments: 3,
                    taper: 1.0,
                    splits: 0.1,
                    split_angle: 10.0,
                    split_angle_var: 10.0,
                },
                Level {
                    count: 30,
                    length: 0.4,
                    length_var: 0.0,
                    down: 45.0,
                    down_var: 10.0,
                    rotate: 140.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 40.0,
                    segments: 2,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
            ],
            leaves: 26,
            leaf_length: 0.35,
            leaf_width: 0.52,
            leaf_down: 40.0,
            leaf_down_var: 15.0,
            leaf_rotate: 137.5,
            leaf_bend: 0.5,
            leaf_shade: 0.6,
            petiole: 0.0,
            leaf_image: "leaf.png".into(),
            bark_image: "bark.png".into(),
            bark: [0.72, 0.63, 0.55],
            foliage: [0.36, 0.56, 0.30],
            // Son automne est tiré de son vert — voir `dried`.
            dry: None,
            evergreen: false,
            twigless: false,
            // Le chêne s'attarde : il roussit après les autres, met six
            // semaines à lâcher, et garde un tiers de ses feuilles
            // mortes jusqu'au printemps. Sa feuille est épaisse, donc son
            // tapis passe l'hiver.
            shed: Shed { early: -0.04, brisk: 0.85, hold: 0.30, litter: 1.0 },
            sway: 0.02,
            seed: 1,
        }
    }

    /// Un bouleau : la table *Quaking Aspen* de l'article, l'arbre qu'il
    /// prend pour exemple. Un tronc droit et long, des branches fines qui
    /// retombent en bas et se dressent en haut.
    pub fn birch() -> Tree {
        Tree {
            name: "BOULEAU".into(),
            shape: Shape::TendFlame,
            height: 13.0,
            height_var: 3.0,
            levels: 3,
            base: 0.4,
            base_splits: 0,
            ratio: 0.015,
            ratio_power: 1.2,
            flare: 0.6,
            attraction: 0.5,
            foot: Foot { lobes: 3, depth: 0.15, rise: 0.6, gnarl: 0.03 },
            level: [
                Level {
                    count: 1,
                    length: 1.0,
                    length_var: 0.0,
                    down: 0.0,
                    down_var: 0.0,
                    rotate: 0.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 20.0,
                    segments: 3,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 30,
                    length: 0.3,
                    length_var: 0.0,
                    down: 60.0,
                    down_var: -50.0,
                    rotate: 140.0,
                    rotate_var: 0.0,
                    curve: -40.0,
                    curve_var: 50.0,
                    segments: 5,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 26,
                    length: 0.6,
                    length_var: 0.0,
                    down: 45.0,
                    down_var: 10.0,
                    rotate: 140.0,
                    rotate_var: 0.0,
                    curve: -40.0,
                    curve_var: 75.0,
                    segments: 3,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 10,
                    length: 0.4,
                    length_var: 0.0,
                    down: 45.0,
                    down_var: 10.0,
                    rotate: 77.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 0.0,
                    segments: 1,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
            ],
            leaves: 26,
            leaf_length: 0.30,
            leaf_width: 0.73,
            leaf_down: 45.0,
            leaf_down_var: 15.0,
            leaf_rotate: 137.5,
            leaf_bend: 0.4,
            leaf_shade: 0.6,
            petiole: 0.0,
            leaf_image: "birch.png".into(),
            // La sienne, et non celle du chêne : un bouleau est lisse et blanc
            // marqué de noir en travers, là où le chêne est crevassé en long.
            bark_image: "birch_bark.png".into(),
            bark: [0.90, 0.89, 0.86],
            foliage: [0.66, 0.89, 0.47],
            dry: None,
            evergreen: false,
            twigless: false,
            // Le bouleau est le premier à jaunir et le plus rapide à se
            // dénuder : il est nu quand le chêne roussit encore. Il ne
            // retient rien, et sa feuille fine part du sol avant Noël.
            shed: Shed { early: 0.05, brisk: 1.8, hold: 0.0, litter: 0.45 },
            sway: 0.03,
            seed: 1,
        }
    }

    /// Un sapin : une couronne en cône, des étages de branches presque
    /// horizontales qui pendent un peu, et des aiguilles courtes en guise de
    /// feuilles. Pas dans l'article ; les nombres sont les nôtres.
    pub fn pine() -> Tree {
        Tree {
            name: "SAPIN".into(),
            shape: Shape::Conical,
            height: 14.0,
            height_var: 2.0,
            levels: 3,
            base: 0.1,
            base_splits: 0,
            ratio: 0.018,
            ratio_power: 1.6,
            flare: 0.4,
            attraction: -0.2,
            foot: Foot { lobes: 4, depth: 0.3, rise: 0.9, gnarl: 0.04 },
            level: [
                Level {
                    count: 1,
                    length: 1.0,
                    length_var: 0.0,
                    down: 0.0,
                    down_var: 0.0,
                    rotate: 0.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 5.0,
                    segments: 6,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 50,
                    length: 0.35,
                    length_var: 0.05,
                    down: 80.0,
                    down_var: 8.0,
                    rotate: 137.5,
                    rotate_var: 10.0,
                    curve: 15.0,
                    curve_var: 10.0,
                    segments: 4,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 18,
                    length: 0.35,
                    length_var: 0.05,
                    down: 65.0,
                    down_var: 10.0,
                    rotate: 180.0,
                    rotate_var: 20.0,
                    curve: 10.0,
                    curve_var: 10.0,
                    segments: 2,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level::NONE,
            ],
            // Six et non trente : l'image n'est pas une aiguille mais un
            // rameau entier, et un rectangle en porte donc une poignée d'un
            // coup. C'est tout l'intérêt — le sapin coûte moins cher que le
            // chêne pour un feuillage plus fourni.
            leaves: 16,
            leaf_length: 0.70,
            leaf_width: 0.46,
            leaf_down: 50.0,
            leaf_down_var: 20.0,
            leaf_rotate: 137.5,
            leaf_bend: 0.1,
            leaf_shade: 0.6,
            petiole: 0.0,
            // Un rameau d'aiguilles et non une feuille : la feuille large du
            // chêne ferait un sapin qui n'en est pas un.
            leaf_image: "needles.png".into(),
            bark_image: "bark.png".into(),
            bark: [0.67, 0.52, 0.43],
            foliage: [0.33, 0.63, 0.44],
            dry: None,
            // Un persistant : l'année ne lui prend pas ses aiguilles.
            evergreen: true,
            twigless: false,
            // Le calendrier commun, et il ne s'en sert pas : un
            // persistant n'a pas d'année — voir [`crate::Season::kept`].
            shed: Shed::COMMON,
            sway: 0.012,
            seed: 1,
        }
    }

    /// Un arbuste : un buisson d'un mètre et demi, qui se fend dès le sol.
    pub fn shrub() -> Tree {
        Tree {
            name: "ARBUSTE".into(),
            shape: Shape::Spherical,
            height: 1.6,
            height_var: 0.3,
            levels: 3,
            base: 0.0,
            base_splits: 2,
            ratio: 0.012,
            ratio_power: 1.2,
            flare: 0.3,
            attraction: 0.4,
            foot: Foot::default(),
            level: [
                Level {
                    count: 1,
                    length: 1.0,
                    length_var: 0.0,
                    down: 0.0,
                    down_var: 0.0,
                    rotate: 0.0,
                    rotate_var: 0.0,
                    curve: 0.0,
                    curve_var: 40.0,
                    segments: 5,
                    taper: 1.0,
                    splits: 0.3,
                    split_angle: 25.0,
                    split_angle_var: 10.0,
                },
                Level {
                    count: 18,
                    length: 0.7,
                    length_var: 0.1,
                    down: 50.0,
                    down_var: 15.0,
                    rotate: 137.5,
                    rotate_var: 20.0,
                    curve: -20.0,
                    curve_var: 60.0,
                    segments: 4,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level {
                    count: 18,
                    length: 0.5,
                    length_var: 0.1,
                    down: 45.0,
                    down_var: 15.0,
                    rotate: 137.5,
                    rotate_var: 20.0,
                    curve: 0.0,
                    curve_var: 40.0,
                    segments: 2,
                    taper: 1.0,
                    splits: 0.0,
                    split_angle: 0.0,
                    split_angle_var: 0.0,
                },
                Level::NONE,
            ],
            leaves: 26,
            leaf_length: 0.15,
            leaf_width: 0.52,
            leaf_down: 45.0,
            leaf_down_var: 15.0,
            leaf_rotate: 137.5,
            leaf_bend: 0.5,
            leaf_shade: 0.6,
            petiole: 0.0,
            leaf_image: "leaf.png".into(),
            bark_image: "bark.png".into(),
            bark: [0.84, 0.78, 0.63],
            foliage: [0.42, 0.67, 0.34],
            dry: None,
            evergreen: false,
            twigless: false,
            // L'arbuste est entre les deux, un peu en avance : il est bas,
            // donc il prend le froid avant la cime des grands.
            shed: Shed { early: 0.02, brisk: 1.2, hold: 0.10, litter: 0.7 },
            sway: 0.03,
            seed: 1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// La silhouette est une fraction : hors de zéro à un, une branche
    /// serait plus longue que la longueur maximale qu'on lui donne.
    #[test]
    fn la_silhouette_reste_une_fraction() {
        for shape in Shape::ALL {
            for k in 0..=20 {
                let r = k as f32 / 20.0;
                let v = shape.ratio(r);
                assert!((0.0..=1.0).contains(&v), "{shape:?}({r}) = {v}");
            }
        }
    }

    /// Ce qui se règle au banc se relit tel quel : l'arbre passe en `.ron`
    /// et en revient égal à lui-même.
    #[test]
    fn un_arbre_se_relit_tel_quel() {
        for k in 0..Tree::PRESETS.len() {
            let tree = Tree::preset(k);
            let text = ron::ser::to_string_pretty(&tree, Default::default()).expect("écrire");
            let back: Tree = ron::from_str(&text).expect("relire");
            assert_eq!(tree, back);
        }
    }

    /// Chaque préréglage porte le nom sous lequel le panneau le liste.
    #[test]
    fn les_prereglages_portent_leur_nom() {
        for (k, name) in Tree::PRESETS.iter().enumerate() {
            let tree = Tree::preset(k);
            assert_eq!(tree.name, *name);
            assert_eq!(tree.rank(), Some(k));
            assert!(tree.levels as usize <= LEVELS);
        }
    }
}
