//! Le moteur « rayon ».
//!
//! Ses morceaux, dans l'ordre où une image se fabrique :
//! - [`gpu::GpuContext`] : la connexion à la carte graphique ;
//! - [`mesh`] : la géométrie (sommets, triangles) ;
//! - [`camera::Camera`] : le point de vue et la projection en 2D ;
//! - [`raytracer::RayTracer`] : le path tracer, qui dessine dans une
//!   texture cible.
//!
//! Le moteur ne connaît ni les fenêtres ni le clavier : c'est le rôle de
//! l'application qui l'utilise (le viewer aujourd'hui, un éditeur demain).
//! Cette séparation permet aussi de rendre « hors écran », par exemple pour
//! les captures automatiques et les futurs tests de rendu.

pub mod bvh;
pub mod camera;
pub mod collide;
pub mod displace;
pub mod ggx;
pub mod gpu;
pub mod mesh;
pub mod offscreen;
pub mod raytracer;
pub mod skinned;
pub mod world;
