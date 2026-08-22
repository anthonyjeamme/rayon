//! Le raytracer v0 — brute force, en compute shader.
//!
//! Là où le [`Renderer`](crate::renderer::Renderer) donne des triangles au
//! GPU et le laisse les projeter, le raytracer fait l'inverse : pour chaque
//! pixel, un programme ([`shaders/raytrace.wgsl`]) lance un rayon dans la
//! scène et calcule ce qu'il voit. Aucune structure d'accélération encore :
//! chaque rayon teste TOUS les objets. Lent, mais correct — c'est notre
//! référence, celle que le BVH puis les cœurs RT devront battre.
//!
//! Le trajet d'une image : compute shader → texture de travail → recopie
//! plein écran vers la cible ([`shaders/blit.wgsl`]).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::camera::Camera;

/// Une sphère de la scène, telle que le shader la lit.

/// Un triangle de la scène, tel que le shader le lit.
/// Miroir exact du `struct Triangle` de raytrace.wgsl (un vec3 occupe
/// 16 octets : chaque sommet traîne un f32 de rembourrage).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct Triangle {
    pub v0: [f32; 3],
    _pad0: f32,
    pub v1: [f32; 3],
    /// Un `vec3` occupe 16 octets sur GPU : les 4 qui suivent chaque
    /// sommet seraient perdus. On y loge les deux cartes restantes plutôt
    /// que d'allonger un struct que la traversée lit des millions de fois.
    /// Couche du RELIEF (normal map) + 1 ; 0 = surface lisse.
    pub normal_tex: f32,
    pub v2: [f32; 3],
    /// Couche de la carte de RUGOSITÉ + 1 ; 0 = `roughness` uniforme.
    pub rough_tex: f32,
    /// Normales PAR SOMMET : le shader les interpole sur la surface du
    /// triangle (« smooth shading »). C'est ce qui fait paraître ronde
    /// une surface faite de facettes plates — sans ça, chaque facette a
    /// sa normale et l'éclairage saute d'une facette à l'autre.
    pub n0: [f32; 3],
    /// 0 = diélectrique (plastique, pierre, peau : reflet blanc et faible,
    /// couleur portée par la couche diffuse), 1 = MÉTAL (aucune couche
    /// diffuse, et un reflet TEINTÉ — c'est ce qui fait qu'on distingue
    /// l'or du chrome). Encore un rembourrage de vec3 recyclé.
    pub metallic: f32,
    pub n1: [f32; 3],
    /// 1 = VERRE : le rayon traverse en se pliant (Snell) au lieu de
    /// rebondir. `albedo` devient la teinte du verre, la couche diffuse
    /// disparaît. Encore un rembourrage de vec3 recyclé.
    pub transmission: f32,
    pub n2: [f32; 3],
    /// 1 = DÉCOUPE alpha : le canal alpha de la texture de base perce la
    /// surface (les mèches de poils sont des cartons troués). Dernier
    /// rembourrage de vec3 recyclé.
    pub alpha_mask: f32,
    pub albedo: [f32; 3],
    /// F0 : la part de lumière réfléchie en miroir sous incidence
    /// normale (Fresnel). ~0.04 pour un plastique, ~1.0 pour un métal.
    pub reflectivity: f32,
    /// Lumière émise par la surface (les lampes). Zéro = surface ordinaire.
    pub emission: [f32; 3],
    /// Rugosité de la couche spéculaire : 0 = miroir poli, 1 = dépoli.
    /// SÉPARÉE de l'intensité (F0) — un reflet peut être faible ET net.
    pub roughness: f32,
    /// UV de texture par sommet + emplacements dans le tableau de
    /// textures : `textured` = couche base color + 1 (0 = couleur unie),
    /// `emissive_tex` = couche émissive + 1 (0 = pas de glow).
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub uv2: [f32; 2],
    pub textured: f32,
    pub emissive_tex: f32,
}

impl Triangle {
    /// Triangle « lisse » : une normale par sommet (surfaces courbes).
    #[allow(clippy::too_many_arguments)]
    pub fn smooth(
        v0: Vec3,
        v1: Vec3,
        v2: Vec3,
        n0: Vec3,
        n1: Vec3,
        n2: Vec3,
        albedo: [f32; 3],
        reflectivity: f32,
    ) -> Self {
        Self {
            v0: v0.to_array(),
            _pad0: 0.0,
            v1: v1.to_array(),
            normal_tex: 0.0,
            v2: v2.to_array(),
            rough_tex: 0.0,
            n0: n0.to_array(),
            metallic: 0.0,
            n1: n1.to_array(),
            transmission: 0.0,
            n2: n2.to_array(),
            alpha_mask: 0.0,
            albedo,
            reflectivity,
            emission: [0.0; 3],
            roughness: 1.0,
            uv0: [0.0; 2],
            uv1: [0.0; 2],
            uv2: [0.0; 2],
            textured: 0.0,
            emissive_tex: 0.0,
        }
    }

    /// Triangle « plat » : la normale de la face aux trois sommets
    /// (arêtes vives voulues, comme un cube).
    pub fn flat(v0: Vec3, v1: Vec3, v2: Vec3, albedo: [f32; 3], reflectivity: f32) -> Self {
        let n = (v1 - v0).cross(v2 - v0).normalize();
        Self::smooth(v0, v1, v2, n, n, n, albedo, reflectivity)
    }

    pub fn with_emission(mut self, emission: [f32; 3]) -> Self {
        self.emission = emission;
        self
    }

    pub fn with_roughness(mut self, roughness: f32) -> Self {
        self.roughness = roughness;
        self
    }

    /// En fait un métal : `albedo` cesse d'être la couleur diffuse pour
    /// devenir celle du REFLET, et la couche diffuse disparaît.
    pub fn metal(mut self, roughness: f32) -> Self {
        self.metallic = 1.0;
        self.roughness = roughness;
        self
    }

    /// En fait du verre : le rayon traverse (réfraction de Snell) ou se
    /// reflète, au choix du Fresnel. `albedo` teinte ce qui traverse.
    pub fn glass(mut self) -> Self {
        self.transmission = 1.0;
        self.reflectivity = 0.04; // F0 du verre ordinaire (IOR 1,5)
        self
    }

    /// En fait de l'EAU : du verre dont la normale ONDULE (le shader
    /// reconnaît le marqueur transmission = 2 et ajoute des ridules
    /// analytiques animées par le temps de la scène — la géométrie
    /// reste plate, reflets et caustiques dansent).
    pub fn water(mut self) -> Self {
        self.transmission = 2.0;
        self.reflectivity = 0.02; // F0 de l'eau (IOR 1,33)
        // Le chemin verre ignore la rugosité (surface delta), mais le
        // G-buffer la publie : DLSS doit traiter l'eau en MIROIR.
        self.roughness = 0.05;
        self
    }

    pub fn with_uvs(mut self, uv0: [f32; 2], uv1: [f32; 2], uv2: [f32; 2]) -> Self {
        self.uv0 = uv0;
        self.uv1 = uv1;
        self.uv2 = uv2;
        self
    }
}

/// Les positions SEULES d'un triangle (48 octets au lieu de 144) : c'est
/// tout ce que la traversée du BVH a besoin de lire, et elle en lit des
/// millions par frame — la bande passante mémoire est le nerf de la guerre.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct TrianglePos {
    pub v0: [f32; 3],
    _pad0: f32,
    pub v1: [f32; 3],
    _pad1: f32,
    pub v2: [f32; 3],
    _pad2: f32,
}

impl From<&Triangle> for TrianglePos {
    fn from(t: &Triangle) -> Self {
        Self {
            v0: t.v0,
            _pad0: 0.0,
            v1: t.v1,
            _pad1: 0.0,
            v2: t.v2,
            _pad2: 0.0,
        }
    }
}

/// Une lampe rectangulaire : un coin, deux arêtes, une émission.
/// Miroir exact du `struct QuadLight` de raytrace.wgsl.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct QuadLight {
    pub corner: [f32; 3],
    /// L'aire du panneau, précalculée : la sélection pondérée la lit pour
    /// CHAQUE lampe à CHAQUE rebond — pas question de refaire un produit
    /// vectoriel à chaque fois. Logée dans le rembourrage du vec3.
    pub area: f32,
    pub edge1: [f32; 3],
    _pad1: f32,
    pub edge2: [f32; 3],
    _pad2: f32,
    pub emission: [f32; 3],
    _pad3: f32,
}

impl QuadLight {
    pub fn new(corner: Vec3, edge1: Vec3, edge2: Vec3, emission: [f32; 3]) -> Self {
        Self {
            corner: corner.to_array(),
            area: edge1.cross(edge2).length(),
            edge1: edge1.to_array(),
            _pad1: 0.0,
            edge2: edge2.to_array(),
            _pad2: 0.0,
            emission,
            _pad3: 0.0,
        }
    }

    /// Les deux triangles visibles de la lampe (pour qu'elle brille quand
    /// on la regarde — l'éclairage, lui, passe par l'échantillonnage).
    ///
    /// Chacun transporte deux méta-données dans des champs inutilisés
    /// pour une lampe (le chemin s'y arrête) : l'AIRE du panneau dans
    /// `roughness`, et l'INDEX de la lampe dans `reflectivity`. Le MIS en
    /// a besoin au moment où un rayon BRDF touche la lampe : reconstruire
    /// la probabilité que la sélection pondérée avait de viser ce même
    /// point exige de savoir QUELLE lampe c'est.
    pub(crate) fn as_triangles(&self, index: usize) -> [Triangle; 2] {
        let c = Vec3::from(self.corner);
        let e1 = Vec3::from(self.edge1);
        let e2 = Vec3::from(self.edge2);
        let (a, b, d, e) = (c, c + e1, c + e1 + e2, c + e2);
        [
            Triangle::flat(a, b, d, [0.0; 3], index as f32)
                .with_emission(self.emission)
                .with_roughness(self.area),
            Triangle::flat(a, d, e, [0.0; 3], index as f32)
                .with_emission(self.emission)
                .with_roughness(self.area),
        ]
    }
}

/// L'intensité du ciel est un choix de SCÈNE : l'image est 8 bits [0,1],
/// sa vraie radiance n'y est pas. Le CRÉPUSCULE (demande d'Anthony,
/// 2026-08-22 : « il fait nuit ») : le ciel éclaire vraiment le sol et
/// les faces hautes, les lanternes gardent leurs flaques chaudes.
/// L'ancienne nuit : 0.05 — un souffle qui silhouettait sans éclairer.
const NIGHT_SKY_INTENSITY: f32 = 0.25;

/// Les couches du mur de briques dans le tableau de textures
/// (numéro + 1, 0 = carte absente). Un vrai matériau PBR : la couleur
/// ne fait qu'un tiers du travail, relief et rugosité font le reste.
#[derive(Clone, Copy, Default)]
pub struct BrickMaps {
    pub base: f32,
    pub normal: f32,
    pub roughness: f32,
}

/// Miroir exact du `struct RtUniforms` de raytrace.wgsl (attention aux
/// alignements : un vec3 occupe 16 octets, le champ f32 suivant se loge
/// dans le trou).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct RtUniforms {
    eye: [f32; 3],
    time: f32,
    right: [f32; 3],
    half_w: f32,
    up: [f32; 3],
    half_h: f32,
    forward: [f32; 3],
    sky_intensity: f32,
    size: [u32; 2],
    triangle_count: u32,
    traversal: u32,
    frame_index: u32,
    samples_per_frame: u32,
    reset: u32,
    furnace: u32,
    jitter: [f32; 2],
    near: f32,
    far: f32,
    jitter_fixed: u32,
    depth_linear: u32,
    light_count: u32,
    sun_enabled: u32,
    /// Nombre de triangles du décor : dans le buffer groupé (voie
    /// matérielle), les attributs de la première espèce commencent à
    /// cet offset, ceux de la seconde à static + char0.
    static_tri_count: u32,
    char0_tri_count: u32,
    debug_view: u32,
    sky_textured: u32,
    // La caméra de la frame précédente (motion vectors).
    prev_eye: [f32; 3],
    prev_half_w: f32,
    prev_right: [f32; 3],
    prev_half_h: f32,
    prev_up: [f32; 3],
    /// ReSTIR : bit 0 = réutilisation temporelle, bit 1 = jeter
    /// l'historique (lampes renumérotées par la résidence).
    restir: u32,
    prev_forward: [f32; 3],
    _pad7: f32,
}

/// Les ressources qui dépendent de la résolution de RENDU : recréées à
/// chaque changement de taille ou de mode DLSS.
struct SizeDependent {
    compute_bind_group: wgpu::BindGroup,
    blit_bind_group: wgpu::BindGroup,
    hdr_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    mv_view: wgpu::TextureView,
    normal_rough_view: wgpu::TextureView,
    diffuse_view: wgpu::TextureView,
    specular_view: wgpu::TextureView,
    /// Distance entre le point vu et ce que son reflet touche : le guide
    /// qui empêche DLSS de traîner les reflets.
    spec_mv_view: wgpu::TextureView,
}

/// Comment les rayons trouvent leurs intersections.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Traversal {
    /// Chaque triangle, un par un. L'oracle absolu.
    BruteForce,
    /// Notre BVH maison, parcouru en compute. L'oracle du matériel.
    SoftwareBvh,
    /// Les cœurs RT de la carte (ray queries) : le même test, en silicium.
    Hardware,
}

/// Le test du four : une scène plongée dans un ciel blanc uniforme, sans
/// autre source. Une surface qui ne perd ni n'invente d'énergie doit y
/// devenir INVISIBLE — l'image entière est un blanc parfait. C'est la
/// seule assertion chiffrée qu'on ait sur la justesse du transport de
/// lumière, et le genre de bug qu'elle attrape produit des images belles
/// et fausses.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
#[repr(u32)]
pub enum Furnace {
    #[default]
    Off = 0,
    /// Tout blanc, Fresnel forcé à zéro : ne teste QUE la couche diffuse.
    Diffuse = 1,
    /// L'inverse : aucune couche diffuse, miroir parfait (F0 = 1) à la
    /// rugosité de chaque matériau. Teste le lobe GGX, que le four
    /// diffus ne touche jamais puisqu'il annule le Fresnel.
    Specular = 2,
    /// Le NOIR total : toutes les sources éteintes (ciel, lampes, glow),
    /// matériaux et transport RÉELS. L'image doit être un zéro exact —
    /// par linéarité, même un estimateur à la pdf fausse rend zéro sans
    /// source. Ce que ce four attrape, c'est tout le reste : une lecture
    /// hors bornes qui ramasse une émission, un buffer mal remis à zéro,
    /// un NaN avalé par le tone mapping. Le pendant du four blanc :
    /// lui traque l'énergie perdue, celui-ci l'énergie inventée.
    Black = 3,
}

/// Ce que l'image montre. Les vues autres que `Off` court-circuitent
/// l'éclairage pour montrer la géométrie ou les matériaux tels quels.
///
/// Elles ne servent pas qu'à regarder : elles sont DÉTERMINISTES (aucun
/// échantillonnage), donc capturables hors écran et comparables dans un
/// test — une image de référence du maillage attrape un changement de
/// tessellation qu'une image ordinaire, bruitée, ne montrerait pas.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u32)]
pub enum DebugView {
    Off = 0,
    /// Le maillage, arêtes tracées à épaisseur constante à l'écran.
    Wireframe = 1,
    /// La taille des triangles : bleu = grands, rouge = fins. Montre où
    /// la subdivision adaptative a dépensé son budget.
    Density = 2,
    /// Une couleur par triangle. Deviendra une couleur par AMAS le jour
    /// où les triangles seront regroupés pour un LOD à la Nanite.
    Clusters = 3,
    Normals = 4,
    Uvs = 5,
    Albedo = 6,
    Roughness = 7,
    /// Le mouvement de ce qui se REFLÈTE, distinct de celui de la
    /// surface. Vert là où le reflet bouge — un miroir immobile devant
    /// une scène animée doit y apparaître vert, alors que son propre
    /// motion vector est nul.
    SpecularMotion = 8,
}

impl DebugView {
    pub const ALL: [DebugView; 9] = [
        DebugView::Off,
        DebugView::Wireframe,
        DebugView::Density,
        DebugView::Clusters,
        DebugView::Normals,
        DebugView::Uvs,
        DebugView::Albedo,
        DebugView::Roughness,
        DebugView::SpecularMotion,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DebugView::Off => "rendu",
            DebugView::Wireframe => "maillage",
            DebugView::Density => "densité",
            DebugView::Clusters => "groupes",
            DebugView::Normals => "normales",
            DebugView::Uvs => "UV",
            DebugView::Albedo => "albédo",
            DebugView::Roughness => "rugosité",
            DebugView::SpecularMotion => "reflets",
        }
    }

    /// La vue suivante, en boucle.
    pub fn next(self) -> Self {
        let i = Self::ALL.iter().position(|v| *v == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }
}

/// Le mode DLSS demandé/actif.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum DlssMode {
    Off,
    /// Upscaling seul (pour du rendu PROPRE — sur du bruit Monte-Carlo,
    /// il cristallise : c'est RayReconstruction qu'il faut).
    SuperResolution,
    /// Upscaling + DÉBRUITAGE par IA, conçu pour le path tracing.
    RayReconstruction,
}

enum DlssKind {
    SuperResolution(dlss_wgpu::super_resolution::DlssSuperResolution),
    RayReconstruction(dlss_wgpu::ray_reconstruction::DlssRayReconstruction),
}

/// Une espèce de la horde : le modèle animé, sa pose de la frame (espace
/// LOCAL, pieds à l'origine — le TLAS place les instances), et son BLAS.
struct CharacterSlot {
    model: crate::skinned::SkinnedModel,
    local: Vec<Triangle>,
    local_prev: Vec<Triangle>,
    tri_count: usize,
    blas_vertex_buffer: wgpu::Buffer,
    blas_index_buffer: wgpu::Buffer,
    blas_size: wgpu::BlasTriangleGeometrySizeDescriptor,
    blas: wgpu::Blas,
}

/// Capacité du buffer de lampes : fixe, pour ne jamais rattacher les
/// bind groups au passage d'une frontière de chunk. 25 chunks résidents
/// × ~3 lampes laissent une marge confortable.
const LIGHT_CAPACITY: usize = 256;

/// Plafond d'instances du TLAS : 25 chunks résidents + la horde + marge.
// La flore instanciée peuple le TLAS : ~36 bouquets par chunk d'herbe
// (anneaux ≤ 2 de la démo), plus les 81 chunks et les personnages.
const MAX_TLAS_INSTANCES: u32 = 4096;

/// Où le personnage contrôlé apparaît (le viewer part du même point —
/// à l'écart des pylônes, jamais à moins de 1,5 m du bord d'un chunk).
pub const CHARACTER_SPAWN: [f32; 3] = [0.6, -1.0, 0.6];

/// L'allure du personnage contrôlé — chacune a son clip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gait {
    Idle,
    Walk,
    Run,
    /// En l'air (saut, chute) : le clip falling_idle.
    Fall,
}

/// Une matrice glam → les 12 flottants (3×4, lignes) d'une instance TLAS.
fn to_rows_4x3(m: &glam::Mat4) -> [f32; 12] {
    let t = m.transpose().to_cols_array();
    t[..12].try_into().unwrap()
}

/// La fabrique de BLAS : buffers de sommets/indices identité + la
/// structure du pilote, prête à construire. Partagée entre la horde
/// (à la création) et les chunks (à chaque changement de résidence).
fn make_blas_raw(
    device: &wgpu::Device,
    label: &str,
    count: usize,
    fast_build: bool,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::BlasTriangleGeometrySizeDescriptor,
    wgpu::Blas,
) {
    let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (count * 3 * 12) as u64, // 3 sommets × vec3<f32>
        usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let identity_indices: Vec<u32> = (0..(count * 3) as u32).collect();
    let index_buffer = wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&identity_indices),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        },
    );
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: (count * 3) as u32,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some((count * 3) as u32),
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let blas = device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some(label),
            flags: if fast_build {
                wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
            } else {
                wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
            },
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size.clone()],
        },
    );
    (vertex_buffer, index_buffer, size, blas)
}

/// Le GPU d'un chunk résident : sa géométrie porte son propre BLAS,
/// référencé par le TLAS tant que le chunk est dans la résidence.
struct ChunkGpu {
    chunk: std::sync::Arc<crate::world::Chunk>,
    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
    blas: wgpu::Blas,
    tri_count: usize,
    /// Les GROUPES de terrain : un BLAS par niveau de détail,
    /// préconstruits — la sélection par distance ne fait que choisir
    /// lequel le TLAS pose, chaque frame, sans rien reconstruire.
    terrain: [TerrainLodGpu; 3],
}

/// Un niveau de terrain d'un chunk : son BLAS, prêt. Les triangles
/// vivent dans le Chunk (assemblage des attributs + cuisson oracle).
struct TerrainLodGpu {
    _vertex_buffer: wgpu::Buffer,
    _index_buffer: wgpu::Buffer,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
    blas: wgpu::Blas,
    tri_count: usize,
}

/// Les MURS : les poses des instances du bâtiment — (x, z, cap), le
/// pied recalé sur le terrain. Plusieurs exemplaires : chacun élit SON
/// niveau de détail par sa propre distance, et la mixité se voit.
fn building_transforms() -> Vec<glam::Mat4> {
    [
        (3.0f32, -6.5f32, 0.35f32), // l'historique, face au spawn
        (-16.0, 9.0, 1.2),
        (22.0, 14.0, 2.4),
        (-24.0, -18.0, 4.0),
        (14.0, -30.0, 5.5),
        (38.0, -44.0, 0.9), // sur les pentes : le niveau lointain
    ]
    .into_iter()
    .map(|(x, z, yaw)| {
        let y = -1.0 + crate::world::terrain_height(x, z);
        glam::Mat4::from_translation(Vec3::new(x, y, z)) * glam::Mat4::from_rotation_y(yaw)
    })
    .collect()
}

/// Le niveau d'un bâtiment, par distance à son pied.
fn building_lod_for(eye: Vec3, m: &glam::Mat4) -> usize {
    let p = m.w_axis;
    let d = ((eye.x - p.x).powi(2) + (eye.z - p.z).powi(2)).sqrt();
    if d < 20.0 {
        0
    } else if d < 45.0 {
        1
    } else {
        2
    }
}

/// Quel niveau de terrain pour ce chunk, vu de cet œil ? Des paliers
/// nets — le BLAS étant préconstruit, le swap est gratuit ; le petit
/// « pop » à la frontière est couvert par les jupes et la distance.
fn terrain_lod_for(key: (i32, i32), eye: Vec3) -> usize {
    let cx = (key.0 as f32 + 0.5) * crate::world::CHUNK_SIZE;
    let cz = (key.1 as f32 + 0.5) * crate::world::CHUNK_SIZE;
    let d = ((eye.x - cx).powi(2) + (eye.z - cz).powi(2)).sqrt();
    if d < 30.0 {
        0
    } else if d < 60.0 {
        1
    } else {
        2
    }
}

/// Une VARIANTE de flore : le maillage LOCAL (attributs du groupé +
/// cuisson des oracles) et son BLAS — construit UNE fois à la création,
/// posé par le TLAS dans chaque chunk résident. C'est l'architecture du
/// personnage étendue au décor : la densité ne coûte plus que des
/// matrices.
struct FloraGpu {
    tris: Vec<Triangle>,
    /// Gardés vivants par symétrie avec ChunkGpu (le BLAS est déjà
    /// construit, ils ne servent plus qu'à d'éventuels rebuilds).
    _vertex_buffer: wgpu::Buffer,
    _index_buffer: wgpu::Buffer,
    size: wgpu::BlasTriangleGeometrySizeDescriptor,
    blas: wgpu::Blas,
    tri_count: usize,
}

/// DLSS actif : le path tracer rend en basse résolution, DLSS reconstruit
/// (et, en Ray Reconstruction, débruite) à la résolution d'affichage.
struct DlssState {
    kind: DlssKind,
    output_view: wgpu::TextureView,
    output_blit_bind_group: wgpu::BindGroup,
    /// Première image après (ré)activation : DLSS doit oublier son
    /// historique temporel.
    reset_history: bool,
}

/// Capacité de départ des buffers d'oracle (positions chaudes, BVH,
/// ordre) : un bouchon. La validation wgpu exige qu'un binding couvre au
/// moins un élément de son tableau — au-delà, ces buffers ne coûtent
/// rien tant qu'aucune voie logicielle n'a tourné.
const ORACLE_MIN_CAPACITY: usize = 64;

/// Les CHRONOS GPU par passe — l'instrument du « pourquoi 42 fps ».
/// Cinq paires de timestamps (début/fin) : duplication ReSTIR,
/// résolution du cache, megakernel, étage spatial, DLSS. Résolues dans
/// un buffer chaque frame, lues à la demande (bloquant — parcimonie).
/// Absent si la carte n'offre pas TIMESTAMP_QUERY.
struct GpuTimer {
    query_set: wgpu::QuerySet,
    /// La destination de resolve_query_set : une paire par tranche de
    /// 256 octets (l'alignement qu'exige l'API).
    resolve: wgpu::Buffer,
    staging: wgpu::Buffer,
    /// Nanosecondes par tick d'horloge GPU.
    period_ns: f32,
    /// Les paires réellement écrites à la dernière frame (les passes
    /// conditionnelles ne le sont pas toujours) — bitmask.
    written: u32,
    /// Le device sait-il timestamper HORS passe ? (l'encadrement DLSS)
    inside_encoders: bool,
    /// Dernières mesures, en millisecondes, dans l'ordre de PASS_NAMES.
    ms: [f32; 5],
}

/// Les noms des passes chronométrées, dans l'ordre des paires.
pub const PASS_NAMES: [&str; 5] = ["dedup", "cache", "noyau", "spatial", "dlss"];

pub struct RayTracer {
    compute_pipeline: wgpu::ComputePipeline,
    /// La passe de duplication ReSTIR (avant le rendu, quand le
    /// temporel est actif).
    dedup_pipeline: wgpu::ComputePipeline,
    /// L'étage spatial ReSTIR (après le rendu, paires réciproques).
    spatial_pipeline: wgpu::ComputePipeline,
    /// La résolution du cache de radiance (avant le rendu).
    cache_resolve_pipeline: wgpu::ComputePipeline,
    /// Le cache de radiance (table de hachage monde, persistante).
    cache_buffer: wgpu::Buffer,
    blit_pipeline: wgpu::RenderPipeline,
    /// Blit avec tone mapping : pour la sortie HDR de DLSS.
    tonemap_blit_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    light_count: u32,
    triangle_buffer: wgpu::Buffer,
    /// Les positions seules (buffer « chaud » de la traversée logicielle).
    tri_pos_buffer: wgpu::Buffer,
    tlas: wgpu::Tlas,
    /// Les triangles de la frame précédente (même ordre, stable) : la
    /// matière première des motion vectors.
    prev_triangle_buffer: wgpu::Buffer,
    /// La table d'indices du BVH (l'ordre de parcours, par frame).
    order_buffer: wgpu::Buffer,
    bvh_buffer: wgpu::Buffer,
    /// Capacité (en triangles) des buffers d'ATTRIBUTS (triangle_buffer,
    /// prev_triangle_buffer) — dimensionnée sur la scène rendue, grandit
    /// si un oracle cuit plus gros.
    attr_capacity: usize,
    /// Capacité (en triangles) des buffers d'ORACLE (positions, BVH,
    /// ordre) — de simples bouchons tant qu'aucune voie logicielle n'a
    /// tourné.
    oracle_capacity: usize,
    /// Le chargeur de chunks : la recette du monde + son thread de
    /// cuisson + la mémoïse des chunks livrés.
    loader: crate::world::ChunkLoader,
    /// Cuisson des chunks en ARRIÈRE-PLAN (le viewer l'active) : la
    /// frame assemble les chunks prêts, les manquants arrivent plus
    /// tard. Éteint (défaut : tests, captures), tout se cuit sur place —
    /// une image = le monde complet, déterministe.
    pub async_chunks: bool,
    /// Le tap SPATIAL de ReSTIR (bit 2 de l'uniform + passe de
    /// duplication). ÉTEINT par défaut : mesuré à +5,2 % de biais même
    /// avec la carte de duplication — il attend la sélection réciproque
    /// de voisins (ReSTIR PT Enhanced §3). Le flag garde l'A/B à chaud
    /// pour l'instrument.
    pub restir_spatial: bool,
    /// INSTRUMENT : forcer « jeter l'historique » chaque frame (bit 1).
    /// Le mode « spatial seul » qui isole la fusion par paires des
    /// corrélations héritées du temporel — deux réservoirs frais sont
    /// réellement indépendants, la théorie GRIS s'applique sans excuse.
    pub restir_drop_history: bool,
    /// Le CACHE DE RADIANCE (bit 3 + passe de résolution) : les chemins
    /// se terminent au 2ᵉ rebond diffus dans la table de hachage monde.
    /// ÉTEINT par défaut tant que son biais n'est pas mesuré propre.
    pub radiance_cache: bool,
    /// Le rayon de résidence des chunks (défaut : celui du monde). Les
    /// tests d'oracle le réduisent — voir resident_around_radius.
    pub resident_radius: i32,
    /// Les chunks ASSEMBLÉS (prêts ∩ désirés), dans l'ordre déterministe.
    resident: Vec<(i32, i32)>,
    /// Le GPU de chaque chunk résident : son BLAS et ses buffers.
    chunks_gpu: std::collections::HashMap<(i32, i32), ChunkGpu>,
    /// L'assemblage des chunks résidents : la « partie statique » de la
    /// frame, reconstruite au passage d'une frontière de chunk.
    static_region: Vec<Triangle>,
    /// Les espèces de la horde : un modèle skinné + son BLAS chacun.
    slots: Vec<CharacterSlot>,
    /// Les variantes de FLORE : maillage local + BLAS partagé chacune —
    /// instanciées par le TLAS dans chaque chunk résident.
    flora_slots: Vec<FloraGpu>,
    /// Le BÂTIMENT en trois niveaux (plein, décimé 12 cm, décimé
    /// 30 cm) — chaque instance élit son niveau par distance, chaque
    /// frame. Vide si l'asset manque.
    building_slots: Vec<FloraGpu>,
    /// Les poses des murs (figées à la création).
    building_instances: Vec<glam::Mat4>,
    /// L'HORIZON : les tuiles de terrain lointain (clipmap statique,
    /// espace monde). Posées seulement en résidence pleine (< 0) —
    /// jamais dans les tests.
    far_terrain: Vec<FloraGpu>,
    /// La base d'attributs de chaque tuile d'horizon dans static_region
    /// (vide tant que l'assemblage ne les a pas incluses).
    far_bases: Vec<usize>,
    /// La fin de la région [chunks | flore] du TLAS : le terrain puis
    /// les personnages commencent là (réécrits chaque frame).
    tlas_flora_end: usize,
    /// Le DÉCOUPAGE de static_region par chunk : (clé, plage des props,
    /// plages des trois niveaux de terrain). Le TLAS pointe le niveau
    /// choisi ; la cuisson oracle recopie props + niveau choisi.
    chunk_regions: Vec<((i32, i32), std::ops::Range<usize>, [std::ops::Range<usize>; 3])>,
    /// Les instances de la horde : (espèce, transformation monde).
    instances: Vec<(u32, glam::Mat4)>,
    /// Les transformations de la frame PRÉCÉDENTE — les motion vectors
    /// d'une instance qui bouge en dépendent.
    instances_prev: Vec<(u32, glam::Mat4)>,
    /// Les clips du personnage contrôlé : [repos, marche, course, chute].
    character_clips: Option<[usize; 4]>,
    /// Le nombre d'emplacements du TLAS occupés par les CHUNKS — les
    /// instances de personnages commencent juste après.
    tlas_chunk_slots: usize,
    /// La partie STATIQUE du buffer de triangles est-elle déjà sur le
    /// GPU ? La voie matérielle ne ré-envoie que la tranche des
    /// personnages — le statique ne repart qu'à l'invalidation :
    /// résidence changée, buffer recréé (capacité), ou passage par la
    /// voie cuite qui écrase tout.
    hw_static_valid: bool,
    /// La géométrie envoyée au GPU cette frame. En mode matériel : la
    /// TRANCHE des personnages seulement (le statique vit déjà sur le
    /// GPU). En mode logiciel/brute : la scène CUITE (chaque instance
    /// dupliquée en espace monde) — l'oracle.
    current_triangles: Vec<Triangle>,
    /// La géométrie de la frame précédente (motion vectors), même schéma.
    prev_triangles: Vec<Triangle>,
    /// L'arbre : rebuild complet 1 frame sur 4, refit sinon.
    nodes: Vec<crate::bvh::BvhNode>,
    /// La table d'indices qui va avec (stable entre deux rebuilds).
    order: Vec<u32>,
    triangle_count: u32,
    /// L'intensité du ciel — un choix de scène (1.2 = jour, 0.05 = nuit).
    /// L'image équirectangulaire est 8 bits : sa radiance vient d'ici.
    pub sky_intensity: f32,
    /// Matériel par défaut ; les deux voies logicielles restent les
    /// oracles — les trois doivent produire la même image, c'est testé.
    pub traversal: Traversal,
    /// Échantillons par pixel et par image. 1 en temps réel ; plus pour
    /// les captures et les tests (image plus propre, plus lente).
    pub samples_per_frame: u32,
    /// Le test du four blanc — voir [`Furnace`].
    pub furnace: Furnace,
    /// Ce que l'image montre : le rendu, ou une vue de diagnostic.
    pub debug_view: DebugView,
    /// Le soleil. Éteint par défaut : la scène est une pièce dont le
    /// plafond le bloque — chaque rayon d'ombre vers lui serait payé
    /// pour rien.
    pub sun_enabled: bool,
    /// ReSTIR : la réutilisation TEMPORELLE des réservoirs de lumière
    /// directe. Éteinte par défaut (tests et captures restent purs et
    /// déterministes) ; le viewer et le banc l'allument. Ne s'applique
    /// qu'à 1 échantillon/frame, hors accumulation.
    pub restir_temporal: bool,
    /// Numéro d'image : la graine du hasard (déterministe).
    frame_index: u32,
    /// Dernier temps de scène préparé : évite de re-skinner et de
    /// reconstruire le BVH quand le temps est figé (pause).
    last_scene_time: Option<f32>,
    /// Mode de traversée de la dernière préparation : le contenu des
    /// buffers en dépend (groupé vs cuit).
    last_scene_traversal: Option<Traversal>,
    /// La caméra de la frame précédente : (œil, droite, haut, avant,
    /// demi-largeur, demi-hauteur) — pour les motion vectors.
    prev_camera: Option<(Vec3, Vec3, Vec3, Vec3, f32, f32)>,
    sampler: wgpu::Sampler,
    base_color_view: wgpu::TextureView,
    /// La même texture, lue en linéaire : relief et rugosité.
    data_view: wgpu::TextureView,
    /// L'albédo directionnel GGX (table de Kulla-Conty).
    energy_lut_view: wgpu::TextureView,
    sky_view: wgpu::TextureView,
    /// 1 = ciel texturé chargé, 0 = repli en dégradé.
    sky_textured: bool,
    base_sampler: wgpu::Sampler,
    compute_layout: wgpu::BindGroupLayout,
    blit_layout: wgpu::BindGroupLayout,
    size_dep: SizeDependent,
    /// Résolution de RENDU du path tracer (= l'affichage, sauf en DLSS
    /// où elle est plus basse — c'est tout l'intérêt).
    width: u32,
    height: u32,
    /// Résolution d'affichage (la fenêtre ou la capture).
    display_width: u32,
    display_height: u32,
    dlss: Option<DlssState>,
    /// Les chronos GPU par passe (None : carte sans TIMESTAMP_QUERY).
    timer: Option<GpuTimer>,
}

impl RayTracer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
        let compute_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("raytrace.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/raytrace.wgsl").into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/blit.wgsl").into()),
        });

        // --- Les données de la scène ------------------------------------
        // Les lampes viennent des CHUNKS résidents : le buffer est à
        // capacité fixe (rempli par update_residency), pour ne jamais
        // avoir à rattacher les bind groups au passage d'une frontière.
        let light_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("lampes"),
            size: (LIGHT_CAPACITY * std::mem::size_of::<QuadLight>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // (le décor est construit plus bas, une fois les cartes chargées)
        // Les modèles de l'utilisateur, trop lourds pour git : chargés
        // depuis le disque s'ils sont là, ignorés (en le disant) sinon.
        // Espace LOCAL (pieds à l'origine) : ce sont les instances du
        // TLAS qui posent chaque personnage dans la pièce.
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
        let load = |file: &str, height: f32, albedo: [f32; 3]| {
            match std::fs::read(format!("{root}{file}")) {
                Ok(bytes) => match crate::skinned::SkinnedModel::from_glb(
                    &bytes,
                    height,
                    albedo,
                    glam::Vec3::ZERO,
                    0.0, // les exports Mixamo regardent déjà +Z
                ) {
                    Ok(model) => Some(model),
                    Err(err) => {
                        log::warn!("{file} illisible : {err:#}");
                        None
                    }
                },
                Err(_) => {
                    log::warn!("assets/{file} absent — scène sans lui");
                    None
                }
            }
        };
        let mut models = Vec::new();
        let mut character_clips = None;
        if let Some(mut m) = load("Alien.glb", 2.4, [0.55, 0.80, 0.50]) {
            // Les clips du PERSONNAGE : téléchargés pour le rig de
            // l'alien (mixamorig1), un fichier par mouvement, recalés
            // par le nom des os. La playlist repos → marche → course
            // reste le défaut DÉTERMINISTE (tests, captures) ; le
            // contrôleur du viewer la remplace au premier drive_character.
            let mut clips = Vec::new();
            for file in ["idle.glb", "walking.glb", "running.glb", "falling_idle.glb"] {
                match std::fs::read(format!("{root}character/{file}")) {
                    Ok(bytes) => match m.add_clip_from_glb(&bytes) {
                        Ok(id) => clips.push(id),
                        Err(err) => log::warn!("character/{file} : {err:#}"),
                    },
                    Err(_) => log::warn!("assets/character/{file} absent"),
                }
            }
            if let [idle, walk, run, fall] = clips[..] {
                m.set_playlist(vec![(idle, 5.0), (walk, 4.0), (run, 3.0)], 0.4);
                character_clips = Some([idle, walk, run, fall]);
            }
            models.push(m);
        }
        // Le tableau de textures de la scène : TOUTES les images de tous
        // les modèles (base color ET émissives), redimensionnées à une
        // taille commune (contrainte d'un texture array — et 4096² ×
        // RGBA8 = 64 Mo la couche, 2048² en coûte 16). Chaque matériau
        // apprend ses couches, que ses triangles annonceront au shader.
        const TEXTURE_DIM: u32 = 2048;
        let mut layers: Vec<Vec<u8>> = Vec::new();
        for m in models.iter_mut() {
            let mut image_layer: Vec<f32> = Vec::with_capacity(m.images.len());
            for (w, h, data) in &m.images {
                let img = image::RgbaImage::from_raw(*w, *h, data.clone())
                    .expect("image décodée incohérente");
                let resized = if (*w, *h) == (TEXTURE_DIM, TEXTURE_DIM) {
                    img
                } else {
                    image::imageops::resize(
                        &img,
                        TEXTURE_DIM,
                        TEXTURE_DIM,
                        image::imageops::FilterType::Triangle,
                    )
                };
                layers.push(resized.into_raw());
                image_layer.push(layers.len() as f32); // couche + 1
            }
            m.material_layers = m
                .materials
                .iter()
                .map(|mat| {
                    (
                        mat.base_image.map_or(0.0, |i| image_layer[i]),
                        mat.emissive_image.map_or(0.0, |i| image_layer[i]),
                        mat.normal_image.map_or(0.0, |i| image_layer[i]),
                        mat.rough_image.map_or(0.0, |i| image_layer[i]),
                    )
                })
                .collect();
        }

        // Les cartes du mur de briques : couleur, RELIEF (normal map) et
        // rugosité. Les deux dernières ne sont PAS des couleurs mais des
        // données — d'où la seconde vue linéaire du tableau, plus bas.
        let mut load_map = |file: &str| -> f32 {
            let path = format!("{root}bricks_wall/bricks_wall_07_{file}_2k.png");
            match image::open(&path) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    let (w, h) = rgba.dimensions();
                    let resized = if (w, h) == (TEXTURE_DIM, TEXTURE_DIM) {
                        rgba
                    } else {
                        image::imageops::resize(
                            &rgba,
                            TEXTURE_DIM,
                            TEXTURE_DIM,
                            image::imageops::FilterType::Triangle,
                        )
                    };
                    layers.push(resized.into_raw());
                    layers.len() as f32
                }
                Err(_) => {
                    log::warn!("carte {file} du mur de briques absente — mur uni");
                    0.0
                }
            }
        };
        // normal_gl : convention OpenGL (Y vers le haut), celle du shader.
        let brick = BrickMaps {
            base: load_map("baseColor"),
            normal: load_map("normal_gl"),
            roughness: load_map("roughness"),
        };
        // La géométrie du mur porte déjà les briques (displacement) : sa
        // carte de relief ne doit garder que le grain plus fin que la
        // maille, sinon le relief compte double. L'atténuation est CUITE
        // dans la couche (interpolation vers la normale plate) — le
        // shader, lui, applique toutes les cartes à pleine force, celle
        // qu'attendent les normal maps des personnages.
        if brick.normal > 0.0 {
            const BRICK_NORMAL_STRENGTH: f32 = 0.4;
            let layer = &mut layers[brick.normal as usize - 1];
            for px in layer.chunks_exact_mut(4) {
                px[0] = (128.0 + (px[0] as f32 - 128.0) * BRICK_NORMAL_STRENGTH) as u8;
                px[1] = (128.0 + (px[1] as f32 - 128.0) * BRICK_NORMAL_STRENGTH) as u8;
                px[2] = (255.0 + (px[2] as f32 - 255.0) * BRICK_NORMAL_STRENGTH) as u8;
            }
        }
        // La carte de HAUTEURS, elle, reste côté CPU : c'est nous qui
        // plaçons les sommets du mur, le GPU n'en voit que le résultat.
        let brick_height = match image::open(format!(
            "{root}bricks_wall/bricks_wall_07_height_2k.png"
        )) {
            Ok(img) => crate::displace::HeightMap::from_image(&img),
            Err(_) => {
                log::warn!("carte de hauteurs absente — mur du fond plat");
                crate::displace::HeightMap::flat()
            }
        };

        // La RUINE INDUSTRIELLE (Megascans, assets/buildings) : un
        // maillage glTF statique + ses cartes Base/Normal/ORM. Les
        // textures rejoignent le tableau commun ; l'ORM ne livre que sa
        // rugosité (canal G) répliquée en niveaux de gris — le format
        // que le shader lit déjà pour le mur de briques.
        let building = {
            let dir = format!("{root}buildings/industrial_brickruin");
            let mut tex = |file: &str, gray_from_g: bool| -> f32 {
                match image::open(format!("{dir}/Textures/{file}")) {
                    Ok(img) => {
                        let mut rgba = img.to_rgba8();
                        if gray_from_g {
                            for px in rgba.pixels_mut() {
                                let g = px.0[1];
                                px.0 = [g, g, g, 255];
                            }
                        }
                        let resized = image::imageops::resize(
                            &rgba,
                            TEXTURE_DIM,
                            TEXTURE_DIM,
                            image::imageops::FilterType::Triangle,
                        );
                        layers.push(resized.into_raw());
                        layers.len() as f32
                    }
                    Err(_) => {
                        log::warn!("buildings : {file} absente");
                        0.0
                    }
                }
            };
            let base = tex("T_vdcjcfx_2k_B.png", false);
            let normal = tex("T_vdcjcfx_2k_N.png", false);
            let rough = tex("T_vdcjcfx_2k_ORM.png", true);
            match crate::mesh::load_gltf_static(
                &format!("{dir}/SM_vdcjcfx_tier_2.gltf"),
                base,
                normal,
                rough,
            ) {
                Ok(tris) => {
                    log::info!("ruine industrielle : {} triangles", tris.len());
                    tris
                }
                Err(err) => {
                    log::warn!("ruine industrielle non chargée : {err:#}");
                    Vec::new()
                }
            }
        };

        // L'HERBE (Megascans, assets/nature) : 8 variantes de bouquets,
        // niveau de détail LOD2 (~800 triangles le bouquet — le budget
        // qui laisse vivre l'oracle brute force). La couleur B-O porte
        // l'OPACITÉ des brins en alpha ; la rugosité vient du canal G
        // de l'ORT.
        let flora = {
            let dir = format!("{root}nature/grass");
            let mut tex = |file: &str, gray_from_g: bool| -> f32 {
                match image::open(format!("{dir}/Textures/{file}")) {
                    Ok(img) => {
                        let mut rgba = img.to_rgba8();
                        if gray_from_g {
                            for px in rgba.pixels_mut() {
                                let g = px.0[1];
                                px.0 = [g, g, g, 255];
                            }
                        }
                        let resized = image::imageops::resize(
                            &rgba,
                            TEXTURE_DIM,
                            TEXTURE_DIM,
                            image::imageops::FilterType::Triangle,
                        );
                        layers.push(resized.into_raw());
                        layers.len() as f32
                    }
                    Err(_) => {
                        log::warn!("nature : {file} absente");
                        0.0
                    }
                }
            };
            let base = tex("T_vlkhcbxia_4K_B-O.png", false);
            let normal = tex("T_vlkhcbxia_4K_N.png", false);
            let rough = tex("T_vlkhcbxia_4K_ORT.png", true);
            match crate::mesh::load_gltf_variants(
                &format!("{dir}/vlkhcbxia_tier_1.gltf"),
                "_LOD2",
                base,
                normal,
                rough,
            ) {
                Ok(mut vars) => {
                    // Le pack est en CENTIMÈTRES et en Z-UP (export
                    // Houdini/UE) : posé tel quel, l'herbe de six mètres
                    // puis l'herbe COUCHÉE qui traverse le damier — vus
                    // sur captures. Redressement (x, y, z) → (x, −z, y),
                    // échelle ×0,01, et la base se recale à y = 0 APRÈS
                    // la rotation (le recalage du chargeur portait sur le
                    // mauvais axe).
                    for var in &mut vars {
                        let mut min_y = f32::INFINITY;
                        for t in var.iter_mut() {
                            for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                                *v = [v[0] * 0.01, -v[2] * 0.01, v[1] * 0.01];
                                min_y = min_y.min(v[1]);
                            }
                            for n in [&mut t.n0, &mut t.n1, &mut t.n2] {
                                *n = [n[0], -n[2], n[1]];
                            }
                        }
                        for t in var.iter_mut() {
                            for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                                v[1] -= min_y;
                            }
                        }
                    }
                    log::info!(
                        "herbe : {} variantes, {} triangles au total",
                        vars.len(),
                        vars.iter().map(|v| v.len()).sum::<usize>()
                    );
                    vars
                }
                Err(err) => {
                    log::warn!("herbe non chargée : {err:#}");
                    Vec::new()
                }
            }
        };

        // LE personnage : une seule instance, posée à son point
        // d'apparition — le contrôleur du viewer la déplacera. (La horde
        // de silhouettes a vécu ; les oracles d'instanciation gardent de
        // quoi travailler avec cette instance-là.)
        let mut instances: Vec<(u32, glam::Mat4)> = Vec::new();
        if !models.is_empty() {
            instances.push((
                0,
                glam::Mat4::from_translation(glam::Vec3::from(CHARACTER_SPAWN)),
            ));
        }

        // Le générateur de monde : la ruine se déplace UNE fois ici, les
        // chunks viendront à la demande (update_residency, dans render).
        let mut world = crate::world::World::new(brick, &brick_height);
        // Le monde ne sème que des matrices : les maillages de flore
        // restent ici (BLAS partagés, attributs du groupé, cuisson des
        // oracles). Le BÂTIMENT aussi a quitté le monde : c'est une
        // instance locale à trois niveaux, posée par le raytracer.
        world.set_flora_variants(flora.len());
        let loader = crate::world::ChunkLoader::new(world);
        let models_count = models.iter().map(|c| c.triangle_count()).sum::<usize>();
        let flora_count: usize = flora.iter().map(|v| v.len()).sum();
        // Les buffers sont dimensionnés sur la scène RENDUE : la groupée
        // [statique | espèces locales], où la horde ne coûte qu'une fois
        // chaque espèce (le TLAS place les instances). La scène CUITE des
        // oracles logiciels — chaque instance dupliquée en espace monde —
        // peut être des dizaines de fois plus grosse : ses buffers ne
        // grandissent QUE si une voie logicielle est demandée (voir
        // ensure_scene_capacity). Le plafond de 128 Mo de wgpu ne
        // contraint donc plus que les oracles, jamais la scène rendue —
        // c'est la porte d'entrée de l'openworld.
        // Au départ, aucun chunk résident : la capacité initiale couvre
        // les espèces et la flore ; la première résidence fera grandir
        // les buffers.
        let grouped_count = (models_count + flora_count).max(64);
        let triangle_count = grouped_count;

        // Le tableau de textures : une couche par image, toutes à la même
        // taille. Sans modèle : une couche blanche 1×1 (le layout exige
        // que quelque chose soit lié).
        let (layer_dim, layer_count) = if layers.is_empty() {
            (1u32, 1u32)
        } else {
            (TEXTURE_DIM, layers.len() as u32)
        };
        let texture_array = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("textures personnages"),
            size: wgpu::Extent3d {
                width: layer_dim,
                height: layer_dim,
                depth_or_array_layers: layer_count,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Stockage LINÉAIRE, avec une seconde vue sRGB : les mêmes
            // octets se lisent des deux façons. Une couleur est encodée
            // sRGB (le GPU la décode en linéaire, gratuitement) ; une
            // normal map ou une carte de rugosité sont des DONNÉES —
            // les passer par le décodeur gamma tordrait le relief.
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
        });
        if layers.is_empty() {
            queue.write_texture(
                texture_array.as_image_copy(),
                &[255u8; 4],
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4),
                    rows_per_image: None,
                },
                wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 1,
                },
            );
        }
        for (i, data) in layers.iter().enumerate() {
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture_array,
                    mip_level: 0,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: i as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                data,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * layer_dim),
                    rows_per_image: Some(layer_dim),
                },
                wgpu::Extent3d {
                    width: layer_dim,
                    height: layer_dim,
                    depth_or_array_layers: 1,
                },
            );
        }
        drop(layers);
        // Deux lectures des mêmes octets : sRGB pour les couleurs,
        // linéaire pour les cartes de données (relief, rugosité).
        let base_color_view = texture_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
            ..Default::default()
        });
        let data_view = texture_array.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            format: Some(wgpu::TextureFormat::Rgba8Unorm),
            ..Default::default()
        });
        let base_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sampler base color"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        // La table de Kulla-Conty : l'albédo directionnel du lobe GGX,
        // précalculé par Monte-Carlo au démarrage (~10 ms). Le shader la
        // lit pour réinjecter l'énergie que le mono-rebond perd — sans
        // elle, les surfaces rugueuses (et surtout les métaux rugueux)
        // sortent jusqu'à 40 % trop sombres.
        let lut = crate::ggx::energy_lut(2048);
        let lut_size = crate::ggx::LUT_SIZE as u32;
        let energy_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("albédo directionnel GGX"),
            size: wgpu::Extent3d {
                width: lut_size,
                height: lut_size,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R32Float,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            energy_lut_texture.as_image_copy(),
            bytemuck::cast_slice(&lut),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * lut_size),
                rows_per_image: None,
            },
            energy_lut_texture.size(),
        );
        let energy_lut_view = energy_lut_texture.create_view(&Default::default());

        // Le CIEL : une image équirectangulaire (longitude × latitude).
        // Chaque direction de rayon devient une coordonnée sur la sphère —
        // le dégradé codé en dur ne sert plus que de repli si le fichier
        // manque.
        let sky = image::open(format!("{root}skybox/sky_106_2k.png")).ok();
        let sky_textured = sky.is_some();
        if !sky_textured {
            log::warn!("assets/skybox/sky_106_2k.png absent — ciel en dégradé");
        }
        let (sky_w, sky_h, sky_data) = match &sky {
            Some(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                (w, h, rgba.into_raw())
            }
            None => (1, 1, vec![128u8, 160, 200, 255]),
        };
        let sky_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ciel équirectangulaire"),
            size: wgpu::Extent3d {
                width: sky_w,
                height: sky_h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8UnormSrgb,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            sky_texture.as_image_copy(),
            &sky_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * sky_w),
                rows_per_image: None,
            },
            sky_texture.size(),
        );
        let sky_view = sky_texture.create_view(&Default::default());

        // Géométrie et arbre changent à chaque image (pose du squelette +
        // rebuild) : buffers de taille fixe, remplis dans render().
        // Majorant du nombre de nœuds : un arbre binaire dont chaque
        // feuille tient au moins un triangle a au plus 2n - 1 nœuds.
        let triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("triangles"),
            size: (triangle_count * std::mem::size_of::<Triangle>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Les buffers RÉSERVÉS aux oracles logiciels (positions chaudes,
        // BVH, ordre) : de simples bouchons tant qu'aucune voie logicielle
        // n'a tourné — la validation wgpu exige qu'un binding existe, pas
        // qu'il soit rempli. Ils grandiront à la demande.
        let tri_pos_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("positions des triangles"),
            size: (ORACLE_MIN_CAPACITY * std::mem::size_of::<TrianglePos>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Les structures d'accélération du pilote (cœurs RT) ----------
        // Un BLAS pour le décor (espace monde, construit UNE fois) et un
        // par espèce (espace local, reconstruit à chaque pose). Le TLAS
        // place 1 instance de décor + N instances de personnages.
        // (Indices identité : le chemin non indexé de wgpu expérimental
        // passe un nombre de primitives faux au pilote — appris à la dure.)
        let make_blas =
            |label: &str, count: usize, fast_build: bool| make_blas_raw(device, label, count, fast_build);
        // Un BLAS par espèce de la horde. (Ceux des chunks se créent à la
        // résidence, avec la même fabrique.)
        let slots: Vec<CharacterSlot> = models
            .into_iter()
            .map(|model| {
                let tri_count = model.triangle_count();
                let (blas_vertex_buffer, blas_index_buffer, blas_size, blas) =
                    make_blas("BLAS personnage", tri_count.max(1), true);
                CharacterSlot {
                    model,
                    local: Vec::new(),
                    local_prev: Vec::new(),
                    tri_count,
                    blas_vertex_buffer,
                    blas_index_buffer,
                    blas_size,
                    blas,
                }
            })
            .collect();

        // Le BÂTIMENT en trois NIVEAUX : le plein (amas de 128 par coupe
        // médiane), puis deux décimations par grille de sommets (12 et
        // 30 cm) — le pack n'en livre qu'un, on fabrique les autres.
        // Chacun son BLAS ; la distance choisira, comme pour le terrain.
        let building_lods: Vec<Vec<Triangle>> = if building.is_empty() {
            Vec::new()
        } else {
            let mut l0 = building;
            crate::mesh::cluster_reorder(&mut l0);
            let mut l1 = crate::mesh::decimate_grid(&l0, 0.12);
            crate::mesh::cluster_reorder(&mut l1);
            let mut l2 = crate::mesh::decimate_grid(&l0, 0.30);
            crate::mesh::cluster_reorder(&mut l2);
            log::info!(
                "ruine industrielle en niveaux : {} / {} / {} triangles",
                l0.len(),
                l1.len(),
                l2.len()
            );
            vec![l0, l1, l2]
        };

        // Un BLAS par VARIANTE de flore, construit UNE fois : le TLAS
        // en posera des centaines d'instances — l'herbe ne se cuit plus
        // dans les chunks, elle ne coûte qu'une matrice par bouquet.
        let flora_slots: Vec<FloraGpu> = flora
            .into_iter()
            .map(|tris| {
                let tri_count = tris.len();
                let (vertex_buffer, index_buffer, size, blas) =
                    make_blas("BLAS flore", tri_count.max(1), false);
                let flat: Vec<[f32; 3]> =
                    tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                if !flat.is_empty() {
                    queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&flat));
                }
                FloraGpu {
                    tris,
                    _vertex_buffer: vertex_buffer,
                    _index_buffer: index_buffer,
                    size,
                    blas,
                    tri_count,
                }
            })
            .collect();

        // Les trois niveaux du bâtiment, le même moule que la flore :
        // maillage local + BLAS partagé.
        let building_slots: Vec<FloraGpu> = building_lods
            .into_iter()
            .map(|tris| {
                let tri_count = tris.len();
                let (vertex_buffer, index_buffer, size, blas) =
                    make_blas("BLAS bâtiment", tri_count.max(1), false);
                let flat: Vec<[f32; 3]> =
                    tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                if !flat.is_empty() {
                    queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&flat));
                }
                FloraGpu {
                    tris,
                    _vertex_buffer: vertex_buffer,
                    _index_buffer: index_buffer,
                    size,
                    blas,
                    tri_count,
                }
            })
            .collect();

        // L'HORIZON : le terrain au-delà de la démo, en trois COQUILLES
        // de tuiles de plus en plus grandes et grossières — la clipmap
        // STATIQUE d'un monde dont le joueur habite le centre. Grilles
        // alignées entre coquilles (384 = 8×48 = 2×192, 1536 = 8×192 =
        // 2×768) : aucune superposition entre elles ; seul un liseré de
        // 6 m chevauche les chunks de la démo (48→54 m), où les deux
        // maillages suivent la même fonction d'altitude à quelques
        // centimètres près. En espace MONDE (bit local 0), un BLAS par
        // tuile, posées une fois pour toutes — et JAMAIS dans les tests
        // (résidence ≥ 0) : le brute force n'y survivrait pas.
        let far_terrain: Vec<FloraGpu> = {
            let shells: [(f32, usize, i32, i32); 3] = [
                (48.0, 24, 1, 8),   // 96→384 m, cellules 2 m
                (192.0, 24, 2, 8),  // 384→1536 m, cellules 8 m
                (768.0, 16, 2, 4),  // 1536→3072 m, cellules 48 m
            ];
            let mut tiles = Vec::new();
            for (size, cells, hole, outer) in shells {
                for tz in -outer..outer {
                    for tx in -outer..outer {
                        if tx >= -hole && tx < hole && tz >= -hole && tz < hole {
                            continue; // couvert par la coquille plus fine
                        }
                        let origin = Vec3::new(tx as f32 * size, -1.0, tz as f32 * size);
                        let mut tris = crate::world::terrain_patch(origin, size, cells);
                        crate::mesh::cluster_reorder(&mut tris);
                        let tri_count = tris.len();
                        let (vb, ib, sz, blas) =
                            make_blas("BLAS horizon", tri_count.max(1), false);
                        let flat: Vec<[f32; 3]> =
                            tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                        if !flat.is_empty() {
                            queue.write_buffer(&vb, 0, bytemuck::cast_slice(&flat));
                        }
                        tiles.push(FloraGpu {
                            tris,
                            _vertex_buffer: vb,
                            _index_buffer: ib,
                            size: sz,
                            blas,
                            tri_count,
                        });
                    }
                }
            }
            log::info!(
                "horizon : {} tuiles, {} triangles",
                tiles.len(),
                tiles.iter().map(|t| t.tri_count).sum::<usize>()
            );
            tiles
        };
        // NOTE : la première coquille commence à 96 m (trou 1×48 aligné
        // sur sa grille = ±48) alors que la démo s'arrête à 54 m — le
        // trou 1 laisse [48, 96] à couvrir par elle-même : tuiles de
        // -8..8 avec trou -1..1, donc couverture dès ±48. Exact.

        // Les MURS : leurs poses, figées à la création.
        let building_instances = building_transforms();

        // Le TLAS : chunks résidents + horde, remplis par
        // update_residency (le décor N'EXISTE PAS encore à la création).
        let tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("TLAS scène"),
            max_instances: MAX_TLAS_INSTANCES,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        // Construction initiale des BLAS de la horde (poses vides, buffers
        // à zéro) puis du TLAS : le shader LIE toujours le TLAS, même en
        // voie logicielle — wgpu exige qu'il ait été construit une fois.
        {
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("construction initiale horde"),
                });
            let entries: Vec<wgpu::BlasBuildEntry> = slots
                .iter()
                .map(|s| wgpu::BlasBuildEntry {
                    blas: &s.blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                        wgpu::BlasTriangleGeometry {
                            size: &s.blas_size,
                            vertex_buffer: &s.blas_vertex_buffer,
                            first_vertex: 0,
                            vertex_stride: 12,
                            index_buffer: Some(&s.blas_index_buffer),
                            first_index: Some(0),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        },
                    ]),
                })
                // La flore, le bâtiment et l'horizon : sommets déjà
                // montés, BLAS construits ici une fois pour toutes.
                .chain(flora_slots.iter().chain(building_slots.iter()).chain(far_terrain.iter()).map(|f| wgpu::BlasBuildEntry {
                    blas: &f.blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                        wgpu::BlasTriangleGeometry {
                            size: &f.size,
                            vertex_buffer: &f._vertex_buffer,
                            first_vertex: 0,
                            vertex_stride: 12,
                            index_buffer: Some(&f._index_buffer),
                            first_index: Some(0),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        },
                    ]),
                }))
                .collect();
            encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
            queue.submit([encoder.finish()]);
            let mut tlas_encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("construction initiale TLAS"),
                });
            tlas_encoder
                .build_acceleration_structures(std::iter::empty(), std::iter::once(&tlas));
            queue.submit([tlas_encoder.finish()]);
        }
        let prev_triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("triangles précédents"),
            size: (triangle_count * std::mem::size_of::<Triangle>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let order_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ordre BVH"),
            size: (ORACLE_MIN_CAPACITY * std::mem::size_of::<u32>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let bvh_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("nœuds BVH"),
            size: (2 * ORACLE_MIN_CAPACITY * std::mem::size_of::<crate::bvh::BvhNode>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("uniforms raytracer"),
            size: std::mem::size_of::<RtUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // --- Le pipeline de calcul --------------------------------------
        let compute_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layout raytracer"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // L'accumulateur Monte-Carlo (lecture-écriture).
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // Les sorties pour DLSS : couleur HDR, profondeur, motion vectors.
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::R32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        // rg16float n'est pas un format de storage WebGPU.
                        format: wgpu::TextureFormat::Rg32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 9 : l'ordre de parcours du BVH ; 10 : triangles précédents.
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 11-13 : le G-buffer pour Ray Reconstruction.
                wgpu::BindGroupLayoutEntry {
                    binding: 11,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba16Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 12,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 13,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rgba8Unorm,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 20 : les motion vectors des reflets (guide spéculaire).
                wgpu::BindGroupLayoutEntry {
                    binding: 20,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format: wgpu::TextureFormat::Rg32Float,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
                // 14 : les lampes (échantillonnage direct des sources).
                wgpu::BindGroupLayoutEntry {
                    binding: 14,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 15 : les positions seules (traversée).
                wgpu::BindGroupLayoutEntry {
                    binding: 15,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 18 : la structure d'accélération matérielle (TLAS).
                wgpu::BindGroupLayoutEntry {
                    binding: 18,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::AccelerationStructure {
                        vertex_return: false,
                    },
                    count: None,
                },
                // 16-17 : le tableau de textures et son échantillonneur.
                wgpu::BindGroupLayoutEntry {
                    binding: 16,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 17,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                // 19 : les MÊMES octets, lus en linéaire (relief, rugosité).
                wgpu::BindGroupLayoutEntry {
                    binding: 19,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                // 21 : l'albédo directionnel GGX (R32Float : non filtrable,
                // le shader interpole lui-même).
                wgpu::BindGroupLayoutEntry {
                    binding: 21,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 22 : le ciel équirectangulaire.
                wgpu::BindGroupLayoutEntry {
                    binding: 22,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 23 : les réservoirs ReSTIR (deux pages ping-pong).
                wgpu::BindGroupLayoutEntry {
                    binding: 23,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 24 : la carte de duplication (un score par pixel de la
                // page d'hier — écrite par la passe dedup, lue par la
                // fusion pour son plafond de confiance adaptatif).
                wgpu::BindGroupLayoutEntry {
                    binding: 24,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                // 25 : le cache de radiance (table de hachage monde,
                // persistante à travers les redimensionnements).
                wgpu::BindGroupLayoutEntry {
                    binding: 25,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: false },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let compute_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("layout pipeline raytracer"),
                bind_group_layouts: &[&compute_layout],
                push_constant_ranges: &[],
            });
        let compute_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline raytracer"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // La passe de duplication ReSTIR : même module, même layout —
        // elle lit la page d'hier des réservoirs et écrit la carte que
        // la fusion du jour consulte pour son plafond adaptatif.
        let dedup_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline duplication ReSTIR"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("dedup_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // L'étage spatial : les paires réciproques sur la page du jour,
        // après le rendu.
        let spatial_pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("pipeline spatial ReSTIR"),
            layout: Some(&compute_pipeline_layout),
            module: &compute_shader,
            entry_point: Some("spatial_main"),
            compilation_options: Default::default(),
            cache: None,
        });
        // La résolution du cache de radiance (repli des accumulateurs,
        // vieillissement, éviction).
        let cache_resolve_pipeline =
            device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some("pipeline résolution cache"),
                layout: Some(&compute_pipeline_layout),
                module: &compute_shader,
                entry_point: Some("cache_resolve_main"),
                compilation_options: Default::default(),
                cache: None,
            });
        // Le cache de radiance : 2²⁰ cellules de 32 octets, en espace
        // MONDE — il survit aux redimensionnements de fenêtre (créé ici,
        // pas dans create_size_dependent) et démarre à zéro (tag 0 =
        // cellule vide).
        let cache_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("cache de radiance"),
            size: 1_048_576 * 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });

        // --- Le pipeline de recopie plein écran -------------------------
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sampler blit"),
            ..Default::default()
        });
        let blit_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("layout blit"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let blit_pipeline_layout =
            device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("layout pipeline blit"),
                bind_group_layouts: &[&blit_layout],
                push_constant_ranges: &[],
            });
        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pipeline blit"),
            layout: Some(&blit_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState::default(),
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        // Le même triangle plein écran, mais avec tone mapping (pour la
        // sortie HDR de DLSS).
        let tonemap_blit_pipeline =
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("pipeline blit tonemap"),
                layout: Some(&blit_pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &blit_shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                primitive: wgpu::PrimitiveState::default(),
                fragment: Some(wgpu::FragmentState {
                    module: &blit_shader,
                    entry_point: Some("fs_tonemap"),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: target_format,
                        blend: Some(wgpu::BlendState::REPLACE),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            });

        let size_dep = Self::create_size_dependent(
            device,
            &compute_layout,
            &blit_layout,
            &uniform_buffer,
            &light_buffer,
            &triangle_buffer,
            &tri_pos_buffer,
            &prev_triangle_buffer,
            &order_buffer,
            &bvh_buffer,
            &tlas,
            &base_color_view,
            &data_view,
            &energy_lut_view,
            &sky_view,
            &base_sampler,
            &sampler,
            &cache_buffer,
            width,
            height,
        );

        // Les chronos par passe, si la carte les offre. 5 paires ; le
        // buffer de résolution loge chaque paire à un multiple de 256
        // octets (l'alignement de resolve_query_set).
        let timer = device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("chronos par passe"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 10,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("chronos — résolution"),
                    size: 4 * 256 + 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                staging: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("chronos — lecture"),
                    size: 4 * 256 + 16,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
                written: 0,
                inside_encoders: device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
                ms: [0.0; 5],
            });

        Self {
            compute_pipeline,
            dedup_pipeline,
            spatial_pipeline,
            cache_resolve_pipeline,
            cache_buffer,
            blit_pipeline,
            tonemap_blit_pipeline,
            uniform_buffer,
            light_buffer,
            light_count: 0,
            triangle_buffer,
            tri_pos_buffer,
            prev_triangle_buffer,
            order_buffer,
            bvh_buffer,
            attr_capacity: triangle_count,
            oracle_capacity: ORACLE_MIN_CAPACITY,
            triangle_count: grouped_count as u32,
            tlas,
            loader,
            async_chunks: false,
            resident: Vec::new(),
            chunks_gpu: std::collections::HashMap::new(),
            static_region: Vec::new(),
            slots,
            flora_slots,
            building_slots,
            building_instances,
            far_terrain,
            far_bases: Vec::new(),
            tlas_flora_end: 0,
            chunk_regions: Vec::new(),
            instances_prev: instances.clone(),
            instances,
            character_clips,
            tlas_chunk_slots: 0,
            hw_static_valid: false,
            current_triangles: Vec::with_capacity(triangle_count),
            prev_triangles: Vec::new(),
            nodes: Vec::new(),
            order: Vec::new(),
            sky_intensity: NIGHT_SKY_INTENSITY,
            traversal: Traversal::Hardware,
            samples_per_frame: 1,
            furnace: Furnace::Off,
            debug_view: DebugView::Off,
            sun_enabled: false,
            restir_temporal: false,
            restir_spatial: false,
            restir_drop_history: false,
            radiance_cache: false,
            // −1 : le monde de démo ENTIER, résident en permanence —
            // plus aucun streaming. Les tests réduisent (0 ou 1).
            resident_radius: -1,
            frame_index: 0,
            last_scene_time: None,
            last_scene_traversal: None,
            prev_camera: None,
            sampler,
            base_color_view,
            data_view,
            energy_lut_view,
            sky_view,
            sky_textured,
            base_sampler,
            compute_layout,
            blit_layout,
            size_dep,
            width,
            height,
            display_width: width,
            display_height: height,
            dlss: None,
            timer,
        }
    }

    /// La texture de travail a la taille de l'image : (re)créée ici, avec
    /// les bind groups qui la référencent.
    #[allow(clippy::too_many_arguments)]
    fn create_size_dependent(
        device: &wgpu::Device,
        compute_layout: &wgpu::BindGroupLayout,
        blit_layout: &wgpu::BindGroupLayout,
        uniform_buffer: &wgpu::Buffer,
        light_buffer: &wgpu::Buffer,
        triangle_buffer: &wgpu::Buffer,
        tri_pos_buffer: &wgpu::Buffer,
        prev_triangle_buffer: &wgpu::Buffer,
        order_buffer: &wgpu::Buffer,
        bvh_buffer: &wgpu::Buffer,
        tlas: &wgpu::Tlas,
        base_color_view: &wgpu::TextureView,
        data_view: &wgpu::TextureView,
        energy_lut_view: &wgpu::TextureView,
        sky_view: &wgpu::TextureView,
        base_sampler: &wgpu::Sampler,
        sampler: &wgpu::Sampler,
        cache_buffer: &wgpu::Buffer,
        width: u32,
        height: u32,
    ) -> SizeDependent {
        // L'accumulateur : un vec4f par pixel (rgb = somme, a = compte).
        // Créé à zéro par wgpu — l'accumulation démarre proprement.
        let accum_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("accumulateur Monte-Carlo"),
            size: (width.max(1) as u64) * (height.max(1) as u64) * 16,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // Les réservoirs ReSTIR : deux pages ping-pong, 32 octets par
        // pixel et par page (l'échantillon + la normale et la distance
        // pour les heuristiques de similarité — le device demande les
        // vraies limites de la carte, les 128 Mo de WebGPU ne bornent
        // plus). Créés à zéro par wgpu : M = 0 partout, la première
        // fusion n'a naturellement pas d'historique — le
        // redimensionnement remet donc aussi l'historique à neuf.
        let reservoir_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("réservoirs ReSTIR"),
            size: (width.max(1) as u64) * (height.max(1) as u64) * 2 * 32,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        // La carte de duplication : un score f32 par pixel, créé à zéro
        // (carte inerte tant que la passe dedup n'a pas tourné).
        let dup_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("carte de duplication ReSTIR"),
            size: (width.max(1) as u64) * (height.max(1) as u64) * 4,
            usage: wgpu::BufferUsages::STORAGE,
            mapped_at_creation: false,
        });
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("image raytracée"),
            size: wgpu::Extent3d {
                width: width.max(1),
                height: height.max(1),
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            // Pas de sRGB ici : les formats sRGB n'acceptent pas l'écriture
            // directe par compute. On stocke du linéaire, la recopie vers la
            // cible sRGB fera la conversion.
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&Default::default());

        // Les sorties pour DLSS, à la résolution de rendu.
        let aux = |label: &str, format: wgpu::TextureFormat| {
            device
                .create_texture(&wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: width.max(1),
                        height: height.max(1),
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    usage: wgpu::TextureUsages::STORAGE_BINDING
                        | wgpu::TextureUsages::TEXTURE_BINDING,
                    view_formats: &[],
                })
                .create_view(&Default::default())
        };
        let hdr_view = aux("couleur HDR (entrée DLSS)", wgpu::TextureFormat::Rgba16Float);
        let depth_view = aux("profondeur (entrée DLSS)", wgpu::TextureFormat::R32Float);
        let mv_view = aux("motion vectors (entrée DLSS)", wgpu::TextureFormat::Rg32Float);
        let normal_rough_view = aux(
            "normales+rugosité (entrée DLSS-RR)",
            wgpu::TextureFormat::Rgba16Float,
        );
        let diffuse_view = aux("albedo diffus (entrée DLSS-RR)", wgpu::TextureFormat::Rgba8Unorm);
        let specular_view = aux(
            "albedo spéculaire (entrée DLSS-RR)",
            wgpu::TextureFormat::Rgba8Unorm,
        );
        let spec_mv_view = aux(
            "motion vectors des reflets (entrée DLSS-RR)",
            wgpu::TextureFormat::Rg32Float,
        );

        let compute_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group raytracer"),
            layout: compute_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: uniform_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: triangle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: bvh_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: accum_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&hdr_view),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&depth_view),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&mv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: order_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: prev_triangle_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 11,
                    resource: wgpu::BindingResource::TextureView(&normal_rough_view),
                },
                wgpu::BindGroupEntry {
                    binding: 12,
                    resource: wgpu::BindingResource::TextureView(&diffuse_view),
                },
                wgpu::BindGroupEntry {
                    binding: 13,
                    resource: wgpu::BindingResource::TextureView(&specular_view),
                },
                wgpu::BindGroupEntry {
                    binding: 20,
                    resource: wgpu::BindingResource::TextureView(&spec_mv_view),
                },
                wgpu::BindGroupEntry {
                    binding: 21,
                    resource: wgpu::BindingResource::TextureView(energy_lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 22,
                    resource: wgpu::BindingResource::TextureView(sky_view),
                },
                wgpu::BindGroupEntry {
                    binding: 14,
                    resource: light_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 15,
                    resource: tri_pos_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 16,
                    resource: wgpu::BindingResource::TextureView(base_color_view),
                },
                wgpu::BindGroupEntry {
                    binding: 17,
                    resource: wgpu::BindingResource::Sampler(base_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 18,
                    resource: wgpu::BindingResource::AccelerationStructure(tlas),
                },
                wgpu::BindGroupEntry {
                    binding: 19,
                    resource: wgpu::BindingResource::TextureView(data_view),
                },
                wgpu::BindGroupEntry {
                    binding: 23,
                    resource: reservoir_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 24,
                    resource: dup_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 25,
                    resource: cache_buffer.as_entire_binding(),
                },
            ],
        });
        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group blit"),
            layout: blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(sampler),
                },
            ],
        });
        SizeDependent {
            compute_bind_group,
            blit_bind_group,
            hdr_view,
            depth_view,
            mv_view,
            normal_rough_view,
            diffuse_view,
            specular_view,
            spec_mv_view,
        }
    }

    /// Fait suivre la résidence des chunks à l'œil. Retourne vrai si
    /// elle a changé — attributs, lampes et instances du TLAS ont alors
    /// été refaits, et l'appelant doit reconstruire la scène de frame.
    ///
    /// En mode asynchrone, la résidence effective est « désirés ∩
    /// prêts » : la frontière ne fige plus la frame, les chunks
    /// manquants se demandent au chargeur et l'assemblage se refait à
    /// chaque livraison. La toute première résidence reste bloquante
    /// même en asynchrone : on n'ouvre pas le viewer sur un monde vide.
    fn update_residency(
        &mut self,
        gpu: &crate::gpu::GpuContext,
        queue: &wgpu::Queue,
        eye: Vec3,
    ) -> bool {
        let desired = crate::world::World::resident_around_radius(eye, self.resident_radius);
        self.loader.drain();
        let blocking = !self.async_chunks || self.chunks_gpu.is_empty();
        for &key in &desired {
            if blocking {
                self.loader.get_now(key);
            } else {
                self.loader.request(key);
            }
        }
        let ready: Vec<(i32, i32)> = desired
            .iter()
            .copied()
            .filter(|&k| self.loader.get(k).is_some())
            .collect();
        if ready == self.resident {
            return false;
        }

        // Les chunks partis rendent leur GPU (BLAS compris) ; les
        // livrés construisent le leur.
        self.chunks_gpu.retain(|k, _| desired.contains(k));
        let mut fresh: Vec<(i32, i32)> = Vec::new();
        for &key in &ready {
            if self.chunks_gpu.contains_key(&key) {
                continue;
            }
            let chunk = self.loader.get(key).expect("chunk prêt").clone();
            let tri_count = chunk.triangle_count();
            let (vertex_buffer, index_buffer, size, blas) =
                make_blas_raw(&gpu.device, "BLAS chunk", tri_count.max(1), false);
            // Les positions seules comptent pour le BLAS : l'index de
            // lampe des attributs sera global, celui-ci est indifférent.
            let geo = chunk.geometry(0);
            let flat: Vec<[f32; 3]> =
                geo.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
            if !flat.is_empty() {
                queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&flat));
            }
            // Les trois niveaux de terrain : un BLAS chacun, montés ici,
            // construits avec la fournée.
            let terrain = std::array::from_fn(|l| {
                let tris = &chunk.terrain_lods[l];
                let (vb, ib, size, blas) = make_blas_raw(
                    &gpu.device,
                    "BLAS terrain",
                    tris.len().max(1),
                    false,
                );
                let flat: Vec<[f32; 3]> =
                    tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                if !flat.is_empty() {
                    queue.write_buffer(&vb, 0, bytemuck::cast_slice(&flat));
                }
                TerrainLodGpu {
                    _vertex_buffer: vb,
                    _index_buffer: ib,
                    size,
                    blas,
                    tri_count: tris.len(),
                }
            });
            self.chunks_gpu.insert(
                key,
                ChunkGpu {
                    chunk,
                    vertex_buffer,
                    index_buffer,
                    size,
                    blas,
                    tri_count,
                    terrain,
                },
            );
            fresh.push(key);
        }
        if !fresh.is_empty() {
            let mut encoder =
                gpu.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("construction BLAS chunks"),
                    });
            let entries: Vec<wgpu::BlasBuildEntry> = fresh
                .iter()
                .flat_map(|k| {
                    let c = &self.chunks_gpu[k];
                    std::iter::once(wgpu::BlasBuildEntry {
                        blas: &c.blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &c.size,
                                vertex_buffer: &c.vertex_buffer,
                                first_vertex: 0,
                                vertex_stride: 12,
                                index_buffer: Some(&c.index_buffer),
                                first_index: Some(0),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    })
                    .chain(c.terrain.iter().map(|t| wgpu::BlasBuildEntry {
                        blas: &t.blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &t.size,
                                vertex_buffer: &t._vertex_buffer,
                                first_vertex: 0,
                                vertex_stride: 12,
                                index_buffer: Some(&t._index_buffer),
                                first_index: Some(0),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    }))
                })
                .collect();
            encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
            queue.submit([encoder.finish()]);
        }

        // L'assemblage : les attributs des chunks bout à bout, les
        // lampes renumérotées GLOBALEMENT au passage (le triangle de
        // lampe porte l'index de SA lampe dans le buffer résident).
        self.static_region.clear();
        self.chunk_regions.clear();
        let mut lights: Vec<QuadLight> = Vec::new();
        let mut bases: Vec<(usize, (i32, i32))> = Vec::new();
        for &key in &ready {
            let slot = &self.chunks_gpu[&key];
            bases.push((self.static_region.len(), key));
            let light_base = lights.len();
            let props_start = self.static_region.len();
            self.static_region.extend(slot.chunk.geometry(light_base));
            let props_end = self.static_region.len();
            // Les trois niveaux de terrain, bout à bout : le TLAS ne
            // posera qu'UN des trois, mais leurs attributs vivent tous
            // dans le groupé (le swap de niveau est alors gratuit).
            let lod_ranges = std::array::from_fn(|l| {
                let start = self.static_region.len();
                self.static_region.extend_from_slice(&slot.chunk.terrain_lods[l]);
                start..self.static_region.len()
            });
            self.chunk_regions.push((key, props_start..props_end, lod_ranges));
            lights.extend_from_slice(&slot.chunk.lights);
        }
        // L'HORIZON — en résidence PLEINE seulement (les tests, à
        // résidence réduite, ne le voient jamais : le brute force paie
        // chaque triangle par rayon). Ses attributs suivent les chunks.
        self.far_bases.clear();
        if self.resident_radius < 0 {
            for t in &self.far_terrain {
                self.far_bases.push(self.static_region.len());
                self.static_region.extend_from_slice(&t.tris);
            }
        }
        assert!(
            lights.len() <= LIGHT_CAPACITY,
            "trop de lampes résidentes ({})",
            lights.len()
        );
        if !lights.is_empty() {
            queue.write_buffer(&self.light_buffer, 0, bytemuck::cast_slice(&lights));
        }
        self.light_count = lights.len() as u32;

        // Le TLAS : les chunks à l'identité, puis la FLORE instanciée,
        // puis la horde. custom_data encode (base d'attributs << 1) |
        // local : plus d'offsets câblés dans le shader, chaque instance
        // porte le sien.
        let species_total: usize = self.slots.iter().map(|s| s.tri_count).sum();
        let mut flora_bases = Vec::with_capacity(self.flora_slots.len());
        let mut fb = self.static_region.len() + species_total;
        for f in &self.flora_slots {
            flora_bases.push(fb);
            fb += f.tri_count;
        }
        let tlas = &mut self.tlas;
        let chunks_gpu = &self.chunks_gpu;
        let flora_slots = &self.flora_slots;
        let far_slots = &self.far_terrain;
        let far_bases = &self.far_bases;
        let identity = to_rows_4x3(&glam::Mat4::IDENTITY);
        let mut idx = 0usize;
        for (base, key) in &bases {
            let slot = &chunks_gpu[key];
            if slot.tri_count == 0 {
                continue;
            }
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &slot.blas,
                identity,
                (*base as u32) << 1,
                0xFF,
            ));
            idx += 1;
        }
        self.tlas_chunk_slots = idx;
        // La flore : une instance TLAS par bouquet — le bit « local »
        // levé, le shader applique object_to_world aux normales et aux
        // positions d'hier, exactement comme pour le personnage.
        for (_, key) in &bases {
            for (var, m) in &chunks_gpu[key].chunk.flora {
                let f = &flora_slots[*var as usize];
                if f.tri_count == 0 || idx >= MAX_TLAS_INSTANCES as usize - 8 {
                    // Marge pour la horde : mieux vaut des bouquets en
                    // moins qu'un dépassement du TLAS.
                    continue;
                }
                tlas[idx] = Some(wgpu::TlasInstance::new(
                    &f.blas,
                    to_rows_4x3(m),
                    ((flora_bases[*var as usize] as u32) << 1) | 1,
                    0xFF,
                ));
                idx += 1;
            }
        }
        // L'horizon : posé une fois, il ne bouge jamais (far_bases est
        // vide en résidence réduite — le zip ne produit alors rien).
        for (t, base) in far_slots.iter().zip(far_bases.iter()) {
            if t.tri_count == 0 || idx >= MAX_TLAS_INSTANCES as usize - 8 {
                continue;
            }
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &t.blas,
                identity,
                (*base as u32) << 1,
                0xFF,
            ));
            idx += 1;
        }
        self.tlas_flora_end = idx;
        self.refresh_tlas_instances(eye);
        self.resident = ready;
        true
    }

    /// (Ré)écrit les instances par-FRAME du TLAS, après [chunks |
    /// flore] : le TERRAIN (le niveau de détail choisi par distance —
    /// les groupes de maillage v1) puis les PERSONNAGES. À chaque frame
    /// en voie matérielle.
    fn refresh_tlas_instances(&mut self, eye: Vec3) {
        let mut species_base = self.static_region.len();
        let species_bases: Vec<usize> = self
            .slots
            .iter()
            .map(|s| {
                let b = species_base;
                species_base += s.tri_count;
                b
            })
            .collect();
        let flora_total: usize = self.flora_slots.iter().map(|f| f.tri_count).sum();
        let chunk_regions = &self.chunk_regions;
        let chunks_gpu = &self.chunks_gpu;
        let building_slots = &self.building_slots;
        let tlas = &mut self.tlas;
        let mut idx = self.tlas_flora_end;
        // Le BÂTIMENT : une instance, le niveau que la distance élit —
        // la même mécanique que le terrain, sur un maillage quelconque.
        if !building_slots.is_empty() {
            for m in &self.building_instances {
                // Chaque mur élit SON niveau — deux murs dans la même
                // vue peuvent différer : c'est la mixité voulue.
                let lod = building_lod_for(eye, m);
                // `species_base` a fini sa course à static + espèces :
                // la région du bâtiment commence après la flore.
                let mut base = species_base + flora_total;
                for f in building_slots.iter().take(lod) {
                    base += f.tri_count;
                }
                let t = &building_slots[lod];
                if t.tri_count > 0 && idx < MAX_TLAS_INSTANCES as usize - 4 {
                    tlas[idx] = Some(wgpu::TlasInstance::new(
                        &t.blas,
                        to_rows_4x3(m),
                        ((base as u32) << 1) | 1,
                        0xFF,
                    ));
                    idx += 1;
                }
            }
        }
        // Le terrain : UN niveau par chunk, celui que la distance élit.
        // Le swap est gratuit (BLAS préconstruits, attributs déjà
        // montés) — c'est toute l'architecture : choisir, pas refaire.
        let identity = to_rows_4x3(&glam::Mat4::IDENTITY);
        for (key, _props, lods) in chunk_regions {
            let Some(cg) = chunks_gpu.get(key) else {
                continue;
            };
            let lod = terrain_lod_for(*key, eye);
            let t = &cg.terrain[lod];
            if t.tri_count == 0 || idx >= MAX_TLAS_INSTANCES as usize - 8 {
                continue;
            }
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &t.blas,
                identity,
                (lods[lod].start as u32) << 1,
                0xFF,
            ));
            idx += 1;
        }
        for (slot_index, m) in &self.instances {
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &self.slots[*slot_index as usize].blas,
                to_rows_4x3(m),
                ((species_bases[*slot_index as usize] as u32) << 1) | 1,
                0xFF,
            ));
            idx += 1;
        }
        for i in idx..MAX_TLAS_INSTANCES as usize {
            tlas[i] = None;
        }
    }

    /// Pilote LE personnage : sa transformation monde et son allure — le
    /// mélangeur de clips fait les fondus (0,25 s). À appeler chaque
    /// frame depuis le contrôleur ; sans effet si le personnage ou ses
    /// clips manquent sur le disque.
    pub fn drive_character(&mut self, transform: glam::Mat4, gait: Gait) {
        let Some([idle, walk, run, fall]) = self.character_clips else {
            return;
        };
        if let Some(inst) = self.instances.first_mut() {
            inst.1 = transform;
        }
        if let Some(slot) = self.slots.first_mut() {
            let (clip, fade) = match gait {
                Gait::Idle => (idle, 0.25),
                Gait::Walk => (walk, 0.25),
                Gait::Run => (run, 0.25),
                // Décoller et atterrir se voient : le fondu est plus sec.
                Gait::Fall => (fall, 0.12),
            };
            slot.model.drive(clip, fade);
        }
    }

    /// Garantit la place pour `needed` triangles. Côté ATTRIBUTS (les
    /// deux buffers que toutes les voies lisent), et — si une voie
    /// logicielle le demande — côté ORACLE (positions chaudes, BVH,
    /// ordre). Un buffer wgpu ne grandit pas : on le recrée, puis on
    /// rattache les bind groups qui le référencent. C'est le découplage
    /// qui ouvre l'openworld : la scène rendue est dimensionnée à la
    /// création (groupée, compacte), la scène CUITE des oracles ne paie
    /// son vrai prix qu'au premier rendu logiciel.
    fn ensure_scene_capacity(&mut self, device: &wgpu::Device, needed: usize, software: bool) {
        let grow_attr = needed > self.attr_capacity;
        let grow_oracle = software && needed > self.oracle_capacity;
        if !grow_attr && !grow_oracle {
            return;
        }
        if grow_attr {
            self.triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("triangles"),
                size: (needed * std::mem::size_of::<Triangle>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.prev_triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("triangles précédents"),
                size: (needed * std::mem::size_of::<Triangle>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.attr_capacity = needed;
            // Buffers neufs : le statique qu'ils contenaient n'existe
            // plus, la voie matérielle devra le ré-envoyer.
            self.hw_static_valid = false;
        }
        if grow_oracle {
            self.tri_pos_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("positions des triangles"),
                size: (needed * std::mem::size_of::<TrianglePos>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.order_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ordre BVH"),
                size: (needed * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.bvh_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nœuds BVH"),
                size: (2 * needed * std::mem::size_of::<crate::bvh::BvhNode>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.oracle_capacity = needed;
        }
        // Recrée aussi l'accumulateur — donc repart l'échantillonnage.
        // Correct : si la capacité a bougé, la scène envoyée au GPU a
        // changé de forme, l'accumulation précédente était caduque.
        // DLSS SURVIT à cette recréation : contrairement à resize(), la
        // résolution ne bouge pas, et DLSS ne retient aucune de nos
        // textures — elles lui sont repassées à chaque évaluation. Le
        // lâcher ici plantait le viewer à la première frontière de chunk
        // (dlss_this_frame déjà décidé, unwrap sur un None trois lignes
        // plus bas) — un crash que les tests, sans DLSS, ne voyaient pas.
        // On lui demande juste d'oublier son historique temporel.
        if let Some(state) = &mut self.dlss {
            state.reset_history = true;
        }
        self.rebuild_size_dependent(device);
    }

    fn rebuild_size_dependent(&mut self, device: &wgpu::Device) {
        self.size_dep = Self::create_size_dependent(
            device,
            &self.compute_layout,
            &self.blit_layout,
            &self.uniform_buffer,
            &self.light_buffer,
            &self.triangle_buffer,
            &self.tri_pos_buffer,
            &self.prev_triangle_buffer,
            &self.order_buffer,
            &self.bvh_buffer,
            &self.tlas,
            &self.base_color_view,
            &self.data_view,
            &self.energy_lut_view,
            &self.sky_view,
            &self.base_sampler,
            &self.sampler,
            &self.cache_buffer,
            self.width,
            self.height,
        );
    }

    /// Changement de taille d'affichage. Désactive DLSS (sa feature est
    /// liée aux résolutions) : l'appelant le réactive s'il le veut.
    pub fn resize(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        self.display_width = width;
        self.display_height = height;
        self.width = width;
        self.height = height;
        self.dlss = None;
        self.rebuild_size_dependent(device);
    }

    /// Réduit la horde à `n` instances. Réservé aux TESTS : l'oracle
    /// brute force ne peut pas avaler 430k triangles dans le délai GPU
    /// de Windows (TDR ~2 s), et l'égalité des traversées se vérifie
    /// aussi bien sur une instance que sur douze.
    /// NE PAS utiliser en voie matérielle : le TLAS garde ses 12 instances.
    pub fn limit_instances_for_tests(&mut self, n: usize) {
        self.instances.truncate(n);
        self.last_scene_time = None; // forcer la re-préparation
        self.resident.clear(); // et la résidence : le TLAS liste la horde
    }

    /// Le mode DLSS actif.
    pub fn dlss_mode(&self) -> DlssMode {
        match &self.dlss {
            None => DlssMode::Off,
            Some(state) => match state.kind {
                DlssKind::SuperResolution(_) => DlssMode::SuperResolution,
                DlssKind::RayReconstruction(_) => DlssMode::RayReconstruction,
            },
        }
    }

    /// La résolution de rendu du path tracer.
    pub fn render_resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Change le mode DLSS. Retourne le mode effectif (repli sur Off si
    /// la feature n'est pas disponible).
    pub fn set_dlss_mode(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        runtime: Option<&crate::gpu::DlssRuntime>,
        mode: DlssMode,
    ) -> DlssMode {
        if mode == self.dlss_mode() {
            return mode;
        }
        // Retour au rendu pleine résolution avant tout changement.
        if self.dlss.is_some() {
            self.dlss = None;
            self.width = self.display_width;
            self.height = self.display_height;
            self.rebuild_size_dependent(device);
        }
        if mode == DlssMode::Off {
            return DlssMode::Off;
        }
        let Some(runtime) = runtime else {
            log::warn!("DLSS indisponible sur ce device");
            return DlssMode::Off;
        };

        let display = glam::UVec2::new(self.display_width, self.display_height);
        // Couleur HDR linéaire, motion vectors à la résolution de rendu,
        // exposition gérée par DLSS.
        let flags = dlss_wgpu::DlssFeatureFlags::HighDynamicRange
            | dlss_wgpu::DlssFeatureFlags::LowResolutionMotionVectors
            | dlss_wgpu::DlssFeatureFlags::AutoExposure;

        let (kind, render_res) = match mode {
            DlssMode::SuperResolution if runtime.super_resolution_supported => {
                match dlss_wgpu::super_resolution::DlssSuperResolution::new(
                    display,
                    dlss_wgpu::DlssPerfQualityMode::Auto,
                    flags,
                    std::sync::Arc::clone(&runtime.sdk),
                    device,
                    queue,
                ) {
                    Ok(context) => {
                        let res = context.render_resolution();
                        (DlssKind::SuperResolution(context), res)
                    }
                    Err(err) => {
                        log::error!("création de la feature DLSS SR : {err}");
                        return DlssMode::Off;
                    }
                }
            }
            DlssMode::RayReconstruction if runtime.ray_reconstruction_supported => {
                match dlss_wgpu::ray_reconstruction::DlssRayReconstruction::new(
                    display,
                    // Performance (rendu à la moitié de la résolution dans
                    // chaque dimension = 4× moins de rayons) : la traversée
                    // logicielle du BVH est notre plafond tant que les
                    // cœurs RT ne sont pas branchés — le débruiteur
                    // reconstruit très bien à ce ratio.
                    dlss_wgpu::DlssPerfQualityMode::Performance,
                    flags,
                    // La rugosité voyage dans le canal alpha des normales.
                    dlss_wgpu::ray_reconstruction::DlssRayReconstructionRoughnessMode::Packed,
                    // Notre profondeur est la distance caméra, linéaire.
                    dlss_wgpu::ray_reconstruction::DlssRayReconstructionDepthMode::Linear,
                    std::sync::Arc::clone(&runtime.sdk),
                    device,
                    queue,
                ) {
                    Ok(context) => {
                        let res = context.render_resolution();
                        (DlssKind::RayReconstruction(context), res)
                    }
                    Err(err) => {
                        log::error!("création de la feature DLSS RR : {err}");
                        return DlssMode::Off;
                    }
                }
            }
            _ => {
                log::warn!("mode DLSS {mode:?} non supporté sur ce device");
                return DlssMode::Off;
            }
        };
        log::info!(
            "DLSS {mode:?} actif : rendu {}x{} → affichage {}x{}",
            render_res.x,
            render_res.y,
            display.x,
            display.y
        );

        // La sortie de DLSS : pleine résolution, écrite par DLSS
        // (storage) puis affichée par le blit avec tone mapping.
        let output_view = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("sortie DLSS"),
                size: wgpu::Extent3d {
                    width: display.x,
                    height: display.y,
                    depth_or_array_layers: 1,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: wgpu::TextureFormat::Rgba16Float,
                // COPY_DST : NGX efface cette image en interne (bug connu
                // du SDK) — sans ce flag, la validation Vulkan proteste.
                usage: wgpu::TextureUsages::STORAGE_BINDING
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_DST,
                view_formats: &[],
            })
            .create_view(&Default::default());
        let output_blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bind group blit sortie DLSS"),
            layout: &self.blit_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&output_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
            ],
        });

        // Le path tracer passe en basse résolution.
        self.width = render_res.x;
        self.height = render_res.y;
        self.rebuild_size_dependent(device);
        self.dlss = Some(DlssState {
            kind,
            output_view,
            output_blit_bind_group,
            reset_history: true,
        });
        mode
    }

    /// Dessine une image. `accumulate: false` = image indépendante (scène
    /// en mouvement) ; `true` = s'ajoute à l'accumulateur (pause) — le
    /// bruit fond à mesure que les échantillons s'empilent.
    pub fn render(
        &mut self,
        gpu: &crate::gpu::GpuContext,
        encoder: &mut wgpu::CommandEncoder,
        target: &wgpu::TextureView,
        camera: &Camera,
        time_secs: f32,
        accumulate: bool,
    ) {
        let queue = &gpu.queue;
        // En pause (accumulation), DLSS est court-circuité : l'image qui
        // converge est l'étalon, elle reste pure.
        let dlss_this_frame = self.dlss.is_some() && !accumulate;
        // --- L'animation du personnage ----------------------------------
        // 1. Poser le squelette au temps t et skinner les sommets (CPU) ;
        // 2. Reconstruire le BVH sur la scène complète ;
        // 3. Renvoyer les deux au GPU.
        // Temps figé (pause) : rien de tout ça, la scène n'a pas bougé.
        // Le MONDE suit l'œil : au passage d'une frontière de chunk, la
        // résidence change — nouveaux BLAS, assemblage et lampes refaits,
        // et la scène est marquée à reconstruire.
        let residency_changed = self.update_residency(gpu, queue, camera.eye);
        if residency_changed {
            self.last_scene_time = None;
            // L'assemblage statique a changé : sa copie GPU est périmée.
            self.hw_static_valid = false;
        }
        let time_changed = self.last_scene_time != Some(time_secs);
        let mode_changed = self.last_scene_traversal != Some(self.traversal);
        if time_changed || mode_changed {
            self.last_scene_time = Some(time_secs);
            self.last_scene_traversal = Some(self.traversal);
            if time_changed {
                // Les poses de la frame deviennent les précédentes.
                for slot in &mut self.slots {
                    std::mem::swap(&mut slot.local_prev, &mut slot.local);
                    slot.local.clear();
                    slot.model.append_triangles(time_secs, &mut slot.local);
                    // Toute première frame : le présent tient lieu de passé.
                    if slot.local_prev.is_empty() {
                        slot.local_prev = slot.local.clone();
                    }
                }
            }

            if self.traversal == Traversal::Hardware {
                // Voie matérielle : géométrie GROUPÉE [statique | espèces
                // locales], le TLAS place les instances — la horde est
                // gratuite, chaque espèce n'existe qu'une fois.
                //
                // ET ON NE RÉ-ENVOIE QUE CE QUI BOUGE : le statique
                // (~170 Mo de triangles avec l'herbe dense, ×2 pages)
                // partait au GPU À CHAQUE FRAME — un demi-Go de bus pour
                // des chunks immobiles. Il ne part plus qu'au changement
                // de résidence ; la frame n'écrit que la TRANCHE des
                // personnages, à la fin du buffer. `current_triangles` et
                // `prev_triangles` ne portent ici que cette tranche.
                self.current_triangles.clear();
                self.prev_triangles.clear();
                for (si, slot) in self.slots.iter().enumerate() {
                    self.current_triangles.extend_from_slice(&slot.local);
                    // La pose précédente, exprimée dans le repère de
                    // l'instance COURANTE : le shader applique
                    // object_to_world (courant) aux triangles précédents —
                    // pour une instance qui BOUGE, on pré-multiplie par
                    // (courant⁻¹ × précédent), et le shader retombe
                    // exactement sur la position monde d'hier. Exact tant
                    // qu'une espèce n'a qu'UNE instance (le personnage) ;
                    // une foule mobile demanderait les transformations
                    // précédentes par instance, côté shader.
                    let rel = self
                        .instances
                        .iter()
                        .position(|(s, _)| *s as usize == si)
                        .map(|k| self.instances[k].1.inverse() * self.instances_prev[k].1)
                        .unwrap_or(glam::Mat4::IDENTITY);
                    if rel == glam::Mat4::IDENTITY {
                        self.prev_triangles.extend_from_slice(&slot.local_prev);
                    } else {
                        for t in &slot.local_prev {
                            let mut w = *t;
                            w.v0 = rel.transform_point3(Vec3::from(t.v0)).to_array();
                            w.v1 = rel.transform_point3(Vec3::from(t.v1)).to_array();
                            w.v2 = rel.transform_point3(Vec3::from(t.v2)).to_array();
                            self.prev_triangles.push(w);
                        }
                    }
                }
                // Le personnage a pu bouger (et le terrain changer de
                // niveau) : leurs emplacements du TLAS se réécrivent.
                self.refresh_tlas_instances(camera.eye);
                let static_len = self.static_region.len();
                // La région des espèces se mesure aux CAPACITÉS des
                // slots (tri_count), pas aux poses du moment : les bases
                // d'attributs de la flore dans le TLAS sont calculées
                // ainsi — les deux doivent tomber au même octet.
                let species_total: usize =
                    self.slots.iter().map(|s| s.tri_count).sum();
                let flora_total: usize =
                    self.flora_slots.iter().map(|f| f.tri_count).sum();
                let building_total: usize =
                    self.building_slots.iter().map(|f| f.tri_count).sum();
                let total = static_len + species_total + flora_total + building_total;
                // Aujourd'hui la groupée tient toujours (dimensionnée à la
                // création) ; le jour où des espèces arrivent en streaming,
                // c'est ici qu'elles trouveront de la place.
                self.ensure_scene_capacity(&gpu.device, total, false);
                if !self.hw_static_valid {
                    // Le statique, pour les DEUX pages : immobile, sa
                    // position d'hier EST sa position d'aujourd'hui.
                    queue.write_buffer(
                        &self.triangle_buffer,
                        0,
                        bytemuck::cast_slice(&self.static_region),
                    );
                    queue.write_buffer(
                        &self.prev_triangle_buffer,
                        0,
                        bytemuck::cast_slice(&self.static_region),
                    );
                    // Les attributs de la FLORE puis du BÂTIMENT, en
                    // local, après la région des espèces — immobiles.
                    let mut off =
                        ((static_len + species_total) * std::mem::size_of::<Triangle>()) as u64;
                    for f in self.flora_slots.iter().chain(self.building_slots.iter()) {
                        if f.tri_count > 0 {
                            queue.write_buffer(
                                &self.triangle_buffer,
                                off,
                                bytemuck::cast_slice(&f.tris),
                            );
                            queue.write_buffer(
                                &self.prev_triangle_buffer,
                                off,
                                bytemuck::cast_slice(&f.tris),
                            );
                        }
                        off += (f.tri_count * std::mem::size_of::<Triangle>()) as u64;
                    }
                    self.hw_static_valid = true;
                }
                let tail_off = (static_len * std::mem::size_of::<Triangle>()) as u64;
                if !self.current_triangles.is_empty() {
                    queue.write_buffer(
                        &self.triangle_buffer,
                        tail_off,
                        bytemuck::cast_slice(&self.current_triangles),
                    );
                    queue.write_buffer(
                        &self.prev_triangle_buffer,
                        tail_off,
                        bytemuck::cast_slice(&self.prev_triangles),
                    );
                }
                self.triangle_count = total as u32;

                // Les poses vers le pilote, puis reconstruction des BLAS
                // de la horde et du TLAS — dans des soumissions SÉPARÉES
                // (appris à la dure : sans frontière de soumission, la
                // construction court avec la passe de calcul).
                for slot in &self.slots {
                    let flat: Vec<[f32; 3]> =
                        slot.local.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                    queue.write_buffer(&slot.blas_vertex_buffer, 0, bytemuck::cast_slice(&flat));
                }
                let mut blas_encoder =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("construction BLAS horde"),
                        });
                let entries: Vec<wgpu::BlasBuildEntry> = self
                    .slots
                    .iter()
                    .map(|s| wgpu::BlasBuildEntry {
                        blas: &s.blas,
                        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                            wgpu::BlasTriangleGeometry {
                                size: &s.blas_size,
                                vertex_buffer: &s.blas_vertex_buffer,
                                first_vertex: 0,
                                vertex_stride: 12,
                                index_buffer: Some(&s.blas_index_buffer),
                                first_index: Some(0),
                                transform_buffer: None,
                                transform_buffer_offset: None,
                            },
                        ]),
                    })
                    .collect();
                blas_encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
                queue.submit([blas_encoder.finish()]);
                let mut tlas_encoder =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("construction TLAS"),
                        });
                tlas_encoder
                    .build_acceleration_structures(std::iter::empty(), std::iter::once(&self.tlas));
                queue.submit([tlas_encoder.finish()]);
            } else {
                // Voies logicielles (les oracles) : la scène est CUITE —
                // chaque instance dupliquée en espace monde. Lourd, mais
                // c'est le prix de la vérité : c'est exactement ce que le
                // test « cuit vs instancié » compare au matériel.
                let bake = |use_prev: bool,
                            statics: &[Triangle],
                            slots: &[CharacterSlot],
                            instances: &[(u32, glam::Mat4)],
                            out: &mut Vec<Triangle>| {
                    out.clear();
                    out.extend_from_slice(statics);
                    for (slot_index, m) in instances {
                        let slot = &slots[*slot_index as usize];
                        let local = if use_prev { &slot.local_prev } else { &slot.local };
                        let rot = glam::Mat3::from_mat4(*m);
                        for t in local.iter() {
                            let mut w = *t;
                            w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                            w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                            w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                            w.n0 = (rot * Vec3::from(t.n0)).to_array();
                            w.n1 = (rot * Vec3::from(t.n1)).to_array();
                            w.n2 = (rot * Vec3::from(t.n2)).to_array();
                            out.push(w);
                        }
                    }
                };
                let mut current = std::mem::take(&mut self.current_triangles);
                let mut prev = std::mem::take(&mut self.prev_triangles);
                // Le statique de l'ORACLE : les props de chaque chunk +
                // LE niveau de terrain que la voie matérielle pose
                // (même sélection, même œil) — static_region contient
                // les trois niveaux, en cuire plus d'un doublerait la
                // matière et l'oracle divergerait.
                let mut oracle_statics: Vec<Triangle> = Vec::new();
                for (key, props, lods) in &self.chunk_regions {
                    oracle_statics.extend_from_slice(&self.static_region[props.clone()]);
                    let lod = terrain_lod_for(*key, camera.eye);
                    oracle_statics
                        .extend_from_slice(&self.static_region[lods[lod].clone()]);
                }
                bake(false, &oracle_statics, &self.slots, &self.instances, &mut current);
                // La scène d'hier se cuit avec les transformations
                // d'HIER : les motion vectors du personnage en dépendent.
                bake(true, &oracle_statics, &self.slots, &self.instances_prev, &mut prev);
                // La FLORE cuite en monde, recette du shader (mat3 de
                // l'object_to_world sur les normales — l'échelle uniforme
                // se lave à la normalisation) : l'oracle juge donc
                // l'instanciation EXACTEMENT, comme pour le personnage.
                // La flore ne bouge pas : les deux pages reçoivent les
                // mêmes transformations.
                let bake_flora = |out: &mut Vec<Triangle>| {
                    for key in &self.resident {
                        let Some(cg) = self.chunks_gpu.get(key) else {
                            continue;
                        };
                        for (var, m) in &cg.chunk.flora {
                            let rot = glam::Mat3::from_mat4(*m);
                            for t in &self.flora_slots[*var as usize].tris {
                                let mut w = *t;
                                w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                                w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                                w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                                out.push(w);
                            }
                        }
                    }
                };
                bake_flora(&mut current);
                bake_flora(&mut prev);
                // Les MURS, cuits chacun au niveau que la voie
                // matérielle pose (même œil) — l'oracle juge aussi
                // cette sélection, mur par mur.
                if !self.building_slots.is_empty() {
                    for m in &self.building_instances {
                        let rot = glam::Mat3::from_mat4(*m);
                        let lod = building_lod_for(camera.eye, m);
                        let bake_building = |out: &mut Vec<Triangle>| {
                            for t in &self.building_slots[lod].tris {
                                let mut w = *t;
                                w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                                w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                                w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                                out.push(w);
                            }
                        };
                        bake_building(&mut current);
                        bake_building(&mut prev);
                    }
                }
                // L'horizon, en résidence pleine (aucun test n'y va).
                if self.resident_radius < 0 {
                    for t in &self.far_terrain {
                        current.extend_from_slice(&t.tris);
                        prev.extend_from_slice(&t.tris);
                    }
                }
                self.current_triangles = current;
                self.prev_triangles = prev;

                // La scène cuite paie son prix ICI, pas à la création :
                // premier rendu logiciel (ou scène qui a grossi) → les
                // buffers d'oracle prennent leur vraie taille.
                self.ensure_scene_capacity(&gpu.device, self.current_triangles.len(), true);

                let (nodes, order) = crate::bvh::build(&self.current_triangles);
                self.nodes = nodes;
                self.order = order;
                queue.write_buffer(&self.order_buffer, 0, bytemuck::cast_slice(&self.order));
                queue.write_buffer(&self.bvh_buffer, 0, bytemuck::cast_slice(&self.nodes));
                let positions: Vec<TrianglePos> =
                    self.current_triangles.iter().map(TrianglePos::from).collect();
                queue.write_buffer(&self.tri_pos_buffer, 0, bytemuck::cast_slice(&positions));

                // La voie CUITE envoie la scène ENTIÈRE (c'est l'oracle,
                // il paie le prix de la vérité) — et laisse le buffer
                // dans un état que la voie matérielle devra réécrire.
                self.hw_static_valid = false;
                self.triangle_count = self.current_triangles.len() as u32;
                queue.write_buffer(
                    &self.triangle_buffer,
                    0,
                    bytemuck::cast_slice(&self.current_triangles),
                );
                queue.write_buffer(
                    &self.prev_triangle_buffer,
                    0,
                    bytemuck::cast_slice(&self.prev_triangles),
                );
            }

            // Les transformations de cette frame deviennent celles
            // d'hier — au même rythme que les poses (le temps qui bouge).
            if time_changed {
                self.instances_prev.clone_from(&self.instances);
            }
        }
        self.frame_index = self.frame_index.wrapping_add(1);

        // La caméra décomposée en repère orthonormé pour fabriquer les
        // rayons : avant, droite, haut, et l'ouverture (tan du fov).
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let half_h = (camera.fov_y_deg.to_radians() * 0.5).tan();
        let half_w = half_h * self.width as f32 / self.height.max(1) as f32;
        // La caméra d'hier (motion vectors) ; première frame : celle-ci.
        let prev_cam = self
            .prev_camera
            .unwrap_or((camera.eye, right, up, forward, half_w, half_h));
        self.prev_camera = Some((camera.eye, right, up, forward, half_w, half_h));

        // Le jitter sous-pixel : imposé par DLSS quand il est actif (il
        // doit connaître le décalage pour recombiner les images).
        let render_res = glam::UVec2::new(self.width, self.height);
        let jitter = if dlss_this_frame {
            match &self.dlss.as_ref().unwrap().kind {
                DlssKind::SuperResolution(c) => c.suggested_jitter(self.frame_index, render_res),
                DlssKind::RayReconstruction(c) => c.suggested_jitter(self.frame_index, render_res),
            }
        } else {
            glam::Vec2::ZERO
        };
        let depth_linear =
            matches!(&self.dlss, Some(s) if matches!(s.kind, DlssKind::RayReconstruction(_)));

        let uniforms = RtUniforms {
            eye: camera.eye.to_array(),
            time: time_secs,
            right: right.to_array(),
            half_w,
            up: up.to_array(),
            half_h,
            forward: forward.to_array(),
            sky_intensity: self.sky_intensity,
            size: [self.width, self.height],
            triangle_count: self.triangle_count,
            traversal: match self.traversal {
                Traversal::BruteForce => 0,
                Traversal::SoftwareBvh => 1,
                Traversal::Hardware => 2,
            },
            frame_index: self.frame_index,
            samples_per_frame: self.samples_per_frame,
            reset: !accumulate as u32,
            furnace: self.furnace as u32,
            jitter: jitter.to_array(),
            near: camera.near,
            far: camera.far,
            jitter_fixed: dlss_this_frame as u32,
            depth_linear: depth_linear as u32,
            light_count: self.light_count,
            sun_enabled: self.sun_enabled as u32,
            static_tri_count: self.static_region.len() as u32,
            char0_tri_count: self.slots.first().map_or(0, |s| s.tri_count) as u32,
            debug_view: self.debug_view as u32,
            sky_textured: self.sky_textured as u32,
            prev_eye: prev_cam.0.to_array(),
            prev_half_w: prev_cam.4,
            prev_right: prev_cam.1.to_array(),
            prev_half_h: prev_cam.5,
            prev_up: prev_cam.2.to_array(),
            // La réutilisation temporelle ne vaut qu'à un échantillon
            // par frame — le régime du temps réel (et de l'instrument
            // d'accumulation qui mesure son biais). Bit 1 : la résidence
            // a renuméroté les lampes — l'historique ment, qu'il soit
            // jeté.
            restir: if self.restir_temporal && self.samples_per_frame == 1 {
                1 | (((residency_changed || self.restir_drop_history) as u32) << 1)
                    | ((self.restir_spatial as u32) << 2)
            } else {
                0
            } | ((self.radiance_cache as u32) << 3),
            prev_forward: prev_cam.3.to_array(),
            _pad7: 0.0,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // Passe 0 (tap spatial actif) : la carte de duplication — elle
        // lit la page d'hier des réservoirs, que la passe 1 lira aussi,
        // et compte les copies d'échantillons entre voisins ; la fusion
        // s'en sert pour fondre le plafond de confiance là où le tap
        // spatial a essaimé. Sans tap spatial, rien n'essaime : la
        // passe (≈ 2 Go/s de lectures) serait du gaspillage.
        // Les chronos : chaque passe écrit sa paire début/fin dans le
        // query set. La paire d'une passe conditionnelle n'existe que
        // si la passe tourne — le bitmask des paires écrites se déduit
        // des mêmes conditions, à la fin.
        let ts = |pair: u32| -> Option<wgpu::ComputePassTimestampWrites<'_>> {
            self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: Some(pair * 2),
                end_of_pass_write_index: Some(pair * 2 + 1),
            })
        };

        if (uniforms.restir & 4) != 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe duplication ReSTIR"),
                timestamp_writes: ts(0),
            });
            pass.set_pipeline(&self.dedup_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 0 bis (cache de radiance) : replier les dépôts de la
        // frame passée dans les valeurs résolues — le rendu qui suit
        // lit un cache à jour et dépose dans des accumulateurs vides.
        if (uniforms.restir & 8) != 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe résolution cache"),
                timestamp_writes: ts(1),
            });
            pass.set_pipeline(&self.cache_resolve_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(1_048_576 / 256, 1, 1);
        }

        // Passe 1 : le calcul. Un groupe de 8×8 pixels par workgroup.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe raytracing"),
                timestamp_writes: ts(2),
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 1 bis (étage spatial actif) : les paires réciproques
        // corrigent la page du JOUR sur place — le résultat nourrit le
        // tap temporel de la frame suivante, pas l'image de celle-ci.
        if (uniforms.restir & 4) != 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe spatiale ReSTIR"),
                timestamp_writes: ts(3),
            });
            pass.set_pipeline(&self.spatial_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 2 (mode DLSS) : la reconstruction. DLSS lit les buffers
        // basse résolution et écrit l'image pleine résolution — en Ray
        // Reconstruction, il DÉBRUITE en plus, guidé par le G-buffer.
        let mut blit_from_dlss = false;
        if dlss_this_frame {
            // Le chrono DLSS : deux timestamps HORS passe (l'évaluation
            // n'est pas une passe à nous), si la carte sait faire.
            if let Some(t) = &self.timer {
                if t.inside_encoders {
                    encoder.write_timestamp(&t.query_set, 8);
                }
            }
            let dlss = self.dlss.as_mut().unwrap();
            let result = match &mut dlss.kind {
                DlssKind::SuperResolution(context) => {
                    let params =
                        dlss_wgpu::super_resolution::DlssSuperResolutionRenderParameters {
                            color: &self.size_dep.hdr_view,
                            depth: &self.size_dep.depth_view,
                            motion_vectors: &self.size_dep.mv_view,
                            exposure:
                                dlss_wgpu::super_resolution::DlssSuperResolutionExposure::Automatic,
                            bias: None,
                            dlss_output: &dlss.output_view,
                            reset: dlss.reset_history,
                            jitter_offset: jitter,
                            partial_texture_size: Some(render_res),
                            motion_vector_scale: None,
                        };
                    context.render(params, encoder, &gpu.adapter)
                }
                DlssKind::RayReconstruction(context) => {
                    let params =
                        dlss_wgpu::ray_reconstruction::DlssRayReconstructionRenderParameters {
                            diffuse_albedo: &self.size_dep.diffuse_view,
                            specular_albedo: &self.size_dep.specular_view,
                            normals: &self.size_dep.normal_rough_view,
                            roughness: None, // dans l'alpha des normales (Packed)
                            color: &self.size_dep.hdr_view,
                            depth: &self.size_dep.depth_view,
                            motion_vectors: &self.size_dep.mv_view,
                            // Le mouvement de ce qui se REFLÈTE, calculé à
                            // part : sans lui le débruiteur traîne les
                            // reflets du cube d'or, qui ne bouge pas alors
                            // que ce qu'il montre danse.
                            specular_guide:
                                dlss_wgpu::ray_reconstruction::DlssRayReconstructionSpecularGuide::SpecularMotionVectors(
                                    &self.size_dep.spec_mv_view,
                                ),
                            screen_space_subsurface_scattering_guide: None,
                            bias: None,
                            dlss_output: &dlss.output_view,
                            reset: dlss.reset_history,
                            jitter_offset: jitter,
                            partial_texture_size: Some(render_res),
                            motion_vector_scale: None,
                        };
                    context.render(params, encoder, &gpu.adapter)
                }
            };
            match result {
                Ok(()) => {
                    dlss.reset_history = false;
                    blit_from_dlss = true;
                }
                Err(err) => log::error!("évaluation DLSS : {err}"),
            }
            if let Some(t) = &self.timer {
                if t.inside_encoders {
                    encoder.write_timestamp(&t.query_set, 9);
                }
            }
        }

        // Passe 3 : la recopie plein écran vers la cible — depuis la
        // sortie DLSS (HDR, tone mapping au passage) ou depuis l'image
        // du path tracer (déjà tone mappée).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("passe blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            if blit_from_dlss {
                let dlss = self.dlss.as_ref().unwrap();
                pass.set_pipeline(&self.tonemap_blit_pipeline);
                pass.set_bind_group(0, &dlss.output_blit_bind_group, &[]);
            } else {
                pass.set_pipeline(&self.blit_pipeline);
                pass.set_bind_group(0, &self.size_dep.blit_bind_group, &[]);
            }
            pass.draw(0..3, 0..1);
        }

        // Les chronos : résoudre les paires écrites cette frame vers le
        // buffer de lecture. Les conditions reproduisent celles des
        // passes — résoudre une query jamais écrite est interdit.
        if let Some(t) = &mut self.timer {
            let mut written = 0b100u32; // le noyau tourne toujours
            if (uniforms.restir & 4) != 0 {
                written |= 0b1001; // duplication + spatiale
            }
            if (uniforms.restir & 8) != 0 {
                written |= 0b10; // résolution du cache
            }
            if dlss_this_frame && t.inside_encoders {
                written |= 0b10000;
            }
            for p in 0..5u32 {
                if written & (1 << p) != 0 {
                    encoder.resolve_query_set(
                        &t.query_set,
                        2 * p..2 * p + 2,
                        &t.resolve,
                        u64::from(p) * 256,
                    );
                }
            }
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.staging, 0, t.resolve.size());
            t.written = written;
        }
    }

    /// Lit les chronos GPU par passe de la DERNIÈRE frame soumise, en
    /// millisecondes, dans l'ordre de [`PASS_NAMES`]. BLOQUE jusqu'à ce
    /// que le GPU termine — un point de synchronisation complet, à
    /// appeler à cadence lente (le viewer : 2 fois par seconde).
    pub fn read_pass_timings(&mut self, device: &wgpu::Device) -> Option<[f32; 5]> {
        let t = self.timer.as_mut()?;
        let slice = t.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::Wait).ok()?;
        {
            let data = slice.get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            for p in 0..5 {
                t.ms[p] = if t.written & (1 << p) != 0 {
                    let i = p * 32; // 256 octets par paire = 32 u64
                    ticks[i + 1].saturating_sub(ticks[i]) as f32 * t.period_ns / 1.0e6
                } else {
                    0.0
                };
            }
        }
        t.staging.unmap();
        Some(t.ms)
    }
}
