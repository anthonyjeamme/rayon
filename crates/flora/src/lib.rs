//! La végétation qu'on ne dessine pas — le générateur d'arbres de pz2.
//!
//! Un arbre est une poignée de nombres — voir [`Tree`] — dont on tire un
//! squelette — voir [`skeleton`] — qu'on habille d'un maillage — voir
//! [`mesh`]. Deux arbres de mêmes nombres et de même graine sont le même
//! arbre.
//!
//! Repris de `pz2/crates/flora` : les arbres seulement (pas de buissons ni de
//! cultures), et les types de maillage de `pz2_render` recopiés dans
//! [`props`]. Les sources et le détail du modèle (Weber et Penn 1995, repères
//! de Wang et al. 2008, modèle des tuyaux) sont dans `RECHERCHE.md`.
//!
//! Le repère est celui de pz2 : **Z vers le haut**, en mètres, pied à
//! l'origine. À qui l'utilise de le tourner.

pub mod art;
pub mod mesh;
pub mod params;
pub mod props;
pub mod season;
pub mod skeleton;

pub use art::Art;
pub use mesh::{mesh, Show};
pub use params::{Foot, Level, Look, Shape, Tree, LEVELS};
pub use props::{Part, Picture, Piece, PropVertex};
pub use season::{Season, Shed, Where};
pub use skeleton::{grow, Leaf, Node, Skeleton, Stem};

use serde::Deserialize;

/// L'arbre entier, en une fois : le squelette et le maillage qui l'habille.
pub fn build(tree: &Tree, show: Show, art: &Art) -> (Skeleton, Piece) {
    let skeleton = grow(tree);
    let show = Show { season: show.season.kept(tree.evergreen), ..show };
    let piece = mesh(&skeleton, &tree.look(), show, art);
    (skeleton, piece)
}

/// Le fichier `.ron` d'une plante tel que le banc de pz2 l'écrit —
/// `Tree((...))`. Seuls les arbres sont repris ici.
#[derive(Deserialize)]
enum Plant {
    Tree(Tree),
}

/// Lit un arbre écrit par le banc de pz2.
pub fn read_tree(text: &str) -> Result<Tree, ron::error::SpannedError> {
    ron::from_str::<Plant>(text).map(|Plant::Tree(tree)| tree)
}
