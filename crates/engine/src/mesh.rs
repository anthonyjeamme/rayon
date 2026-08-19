//! Les données géométriques : sommets et triangles.
//!
//! Fini les positions écrites en dur dans le shader : la géométrie vit
//! maintenant dans des buffers GPU. Deux buffers par maillage :
//! - le **vertex buffer** : la liste des sommets (position, couleur…) ;
//! - l'**index buffer** : les triangles, comme des triplets d'indices dans
//!   la liste des sommets. Un coin de cube est partagé par plusieurs
//!   triangles : l'indexation évite de dupliquer les données.

use bytemuck::{Pod, Zeroable};

/// Un sommet tel que le GPU le recevra, octet par octet.
///
/// `#[repr(C)]` fige l'ordre des champs en mémoire, et `Pod` (« plain old
/// data », via bytemuck) atteste que la struct peut se copier telle quelle
/// dans un buffer GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

impl Vertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

    /// Décrit au pipeline comment lire le vertex buffer : la taille d'un
    /// sommet, et où trouver chaque attribut dedans.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// Un cube de côté 2, centré sur l'origine, une couleur par face.
///
/// 24 sommets et non 8 : chaque face a sa couleur, donc un coin ne peut pas
/// être partagé entre faces (il porterait trois couleurs à la fois). On
/// duplique donc chaque coin pour chacune de ses trois faces.
///
/// L'ordre des sommets de chaque triangle est anti-horaire vu de
/// l'extérieur : c'est ce qui permet au GPU d'éliminer les faces arrière
/// (le « back-face culling » — inutile de dessiner l'intérieur du cube).
pub fn cube() -> (Vec<Vertex>, Vec<u16>) {
    // (normale de face, couleur, les 4 coins dans l'ordre anti-horaire)
    #[rustfmt::skip]
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +Z avant, rouge brique
        ([0.86, 0.30, 0.25], [[-1.,-1., 1.], [ 1.,-1., 1.], [ 1., 1., 1.], [-1., 1., 1.]]),
        // -Z arrière, turquoise
        ([0.20, 0.70, 0.65], [[ 1.,-1.,-1.], [-1.,-1.,-1.], [-1., 1.,-1.], [ 1., 1.,-1.]]),
        // +X droite, ambre
        ([0.90, 0.65, 0.20], [[ 1.,-1., 1.], [ 1.,-1.,-1.], [ 1., 1.,-1.], [ 1., 1., 1.]]),
        // -X gauche, violet
        ([0.55, 0.35, 0.75], [[-1.,-1.,-1.], [-1.,-1., 1.], [-1., 1., 1.], [-1., 1.,-1.]]),
        // +Y dessus, presque blanc
        ([0.92, 0.92, 0.88], [[-1., 1., 1.], [ 1., 1., 1.], [ 1., 1.,-1.], [-1., 1.,-1.]]),
        // -Y dessous, bleu ardoise
        ([0.25, 0.35, 0.55], [[-1.,-1.,-1.], [ 1.,-1.,-1.], [ 1.,-1., 1.], [-1.,-1., 1.]]),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (color, corners) in faces {
        let base = vertices.len() as u16;
        for position in corners {
            vertices.push(Vertex { position, color });
        }
        // Deux triangles par face : (0,1,2) et (0,2,3).
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}
