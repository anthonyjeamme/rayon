//! La caméra : d'où on regarde, et comment le monde 3D se projette en 2D.
//!
//! Deux transformations s'enchaînent, chacune une matrice 4×4 :
//!
//! 1. La matrice de **vue** : déplace le monde entier pour que la caméra se
//!    retrouve à l'origine, regardant vers -Z. (Bouger la caméra à droite,
//!    c'est bouger tout le monde à gauche — même chose, plus simple à
//!    calculer.)
//! 2. La matrice de **projection** (perspective) : écrase la pyramide de
//!    vision en un cube. C'est elle qui rend les objets lointains petits :
//!    elle divise x et y par la profondeur.
//!
//! Multipliées ensemble (`proj * view`), elles transforment un point du
//! monde en coordonnées d'écran en une seule opération. C'est LA matrice
//! qu'on envoie au vertex shader.

use glam::{Mat4, Vec3};

#[derive(Clone, Copy)]
pub struct Camera {
    /// Position de la caméra dans le monde.
    pub eye: Vec3,
    /// Le point qu'elle regarde.
    pub target: Vec3,
    /// La direction « vers le haut » (permet de pencher la caméra).
    pub up: Vec3,
    /// Angle d'ouverture vertical, en degrés. Grand angle = fisheye.
    pub fov_y_deg: f32,
    /// Distances de coupe : rien n'est dessiné plus près que `near`
    /// ni plus loin que `far`.
    pub near: f32,
    pub far: f32,
}

impl Camera {
    /// Une caméra posée en hauteur, qui regarde l'origine.
    pub fn default_orbit() -> Self {
        Self {
            eye: Vec3::new(0.0, 1.8, 4.5),
            target: Vec3::ZERO,
            up: Vec3::Y,
            fov_y_deg: 50.0,
            near: 0.1,
            far: 100.0,
        }
    }

    /// La matrice vue+projection, prête pour le shader.
    ///
    /// `aspect` = largeur/hauteur de l'image : la projection en a besoin
    /// pour que les cubes restent carrés quelle que soit la fenêtre.
    pub fn view_projection(&self, aspect: f32) -> Mat4 {
        let view = Mat4::look_at_rh(self.eye, self.target, self.up);
        // `_rh` : convention main droite, profondeur écran dans [0, 1] —
        // exactement ce qu'attend wgpu.
        let proj = Mat4::perspective_rh(self.fov_y_deg.to_radians(), aspect, self.near, self.far);
        proj * view
    }
}
