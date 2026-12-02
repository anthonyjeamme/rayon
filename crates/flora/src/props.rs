//! Les quelques types de maillage que le générateur remplit — repris de
//! `pz2_render::props`, sans rien de ce qui touche au GPU.

use std::sync::Arc;

/// Une image déjà décodée, en RGBA8.
#[derive(Clone, Debug, Default)]
pub struct Picture {
    pub rgba: Vec<u8>,
    pub width: u32,
    pub height: u32,
}

/// Un sommet : position, normale, coordonnées de texture.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct PropVertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

/// Les triangles d'une seule matière, et de quoi les colorer.
#[derive(Clone)]
pub struct Part {
    /// Dans les sommets du modèle, communs à toutes ses matières.
    pub indices: Vec<u32>,
    pub texture: Option<Arc<Picture>>,
    /// Multipliée par l'image.
    pub colour: [f32; 4],
    /// En dessous de cette opacité, le pixel n'existe pas (feuillage).
    pub cutout: f32,
    pub blend: bool,
    pub rough: f32,
    pub metal: f32,
    /// Une feuille qui tombe (pz2 l'anime au nuanceur ; rayon l'ignore).
    pub flight: [f32; 3],
}

impl Default for Part {
    fn default() -> Self {
        Self {
            indices: Vec::new(),
            texture: None,
            colour: [1.0; 4],
            cutout: 0.0,
            blend: false,
            rough: 0.82,
            metal: 0.0,
            flight: [0.0; 3],
        }
    }
}

/// Un modèle : des sommets partagés, une liste d'indices par matière.
#[derive(Clone, Default)]
pub struct Piece {
    pub vertices: Vec<PropVertex>,
    pub parts: Vec<Part>,
    pub sway: f32,
}

impl Piece {
    pub fn triangles(&self) -> usize {
        self.parts.iter().map(|p| p.indices.len() / 3).sum()
    }
}
