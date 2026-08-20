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
    fn as_triangles(&self, index: usize) -> [Triangle; 2] {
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

/// Les lampes de la scène — VOLONTAIREMENT nombreuses : c'est la scène de
/// torture de l'échantillonnage. Avec un tirage uniforme, le bruit croît
/// linéairement avec le nombre de sources (chaque rebond n'a qu'une
/// chance sur N de viser la lampe qui compte) ; la sélection pondérée
/// doit ramener ce coût près de celui d'une scène à deux lampes.
///
/// Une grille de panneaux au plafond, teintes et puissances variées, plus
/// deux bandeaux d'accent sur le mur du fond.
/// Les pylônes de la scène nocturne : (x, z, hauteur, acier ?). Partagés
/// entre la géométrie (demo_triangles) et l'éclairage (demo_lights) —
/// une lanterne est VISSÉE sur son pylône, les deux doivent le savoir.
const PYLONS: [(f32, f32, f32, bool); 8] = [
    (-4.5, -3.5, 4.2, false),
    (-1.5, -5.2, 3.4, false),
    (2.6, -4.2, 4.8, true),
    (5.0, -1.4, 3.6, false),
    (4.2, 2.8, 3.0, false),
    (0.8, 4.8, 4.4, true),
    (-3.6, 3.5, 3.8, false),
    (-6.0, 0.2, 5.2, false),
];
/// Demi-côté d'un pylône, en mètres.
const PYLON_HALF: f32 = 0.30;

/// L'intensité du ciel est un choix de SCÈNE : l'image est 8 bits [0,1],
/// sa vraie radiance n'y est pas. La nuit : un souffle — assez pour
/// silhouetter les pylônes contre l'horizon, pas assez pour éclairer.
const NIGHT_SKY_INTENSITY: f32 = 0.05;

pub fn demo_lights() -> Vec<QuadLight> {
    let mut lights = Vec::new();
    // Trois lanternes vissées aux pylônes : de petits panneaux sous
    // potence, déportés vers le centre. Des flaques de lumière au pied
    // des pylônes — et la nuit entre elles. Celle du pylône 1 lèche le
    // mur en ruine en lumière RASANTE : le relief des briques au rasoir.
    for (i, tint, power) in [
        (1usize, [1.00, 0.62, 0.30], 26.0f32),
        (4, [1.00, 0.62, 0.30], 22.0),
        (6, [0.72, 0.84, 1.00], 14.0),
    ] {
        let (x, z, h, _) = PYLONS[i];
        let toward = -Vec3::new(x, 0.0, z).normalize();
        let c = Vec3::new(x, -1.0 + h * 0.62, z) + toward * (PYLON_HALF + 0.30);
        lights.push(QuadLight::new(
            c + Vec3::new(-0.16, 0.0, -0.16),
            Vec3::new(0.0, 0.0, 0.32),
            Vec3::new(0.32, 0.0, 0.0),
            [power * tint[0], power * tint[1], power * tint[2]],
        ));
    }
    // Un accent BLEU au ras du sol, DERRIÈRE le bloc de verre vu de la
    // caméra : c'est lui qu'on regarde se plier dans la réfraction.
    lights.push(QuadLight::new(
        Vec3::new(2.35, -0.92, 1.05),
        Vec3::new(0.0, 0.28, 0.0),
        Vec3::new(-0.50, 0.0, 0.25),
        [1.2, 2.6, 7.5],
    ));
    // Une braise rouge sombre au pied du cube d'or — juste assez pour
    // que le métal ait quelque chose à refléter de ce côté.
    lights.push(QuadLight::new(
        Vec3::new(-2.45, -0.95, -0.15),
        Vec3::new(0.40, 0.0, 0.20),
        Vec3::new(0.0, 0.22, 0.0),
        [6.5, 1.4, 0.5],
    ));
    lights
}

/// La partie STATIQUE de la scène : l'ESPLANADE NOCTURNE — le damier
/// sous un ciel presque éteint, huit pylônes, trois lanternes, un mur de
/// briques en ruine, le cube d'or et le bloc de verre fidèles au poste.
/// C'est le banc d'essai de la pénombre : toute la lumière est CHOISIE
/// (NEE, sélection pondérée), rien ne vient gratuitement d'un plafond.
/// (Le personnage animé, lui, vit dans [`crate::skinned`].)
/// Les couches du mur de briques dans le tableau de textures (numéro + 1,
/// 0 = carte absente). Un vrai matériau PBR : la couleur ne fait qu'un
/// tiers du travail, le relief et la rugosité font le reste.
#[derive(Clone, Copy, Default)]
pub struct BrickMaps {
    pub base: f32,
    pub normal: f32,
    pub roughness: f32,
}

/// Finesse de la grille du mur déplacé, en sommets par mètre. C'est LE
/// curseur coûteux du displacement, et il a un plancher : un joint plus
/// FIN que la maille ne peut pas être creusé, quelle que soit
/// l'amplitude. À 25 sommets/m (un point tous les 4 cm) la grille
/// enjambait des joints de 2 cm — le mur paraissait plat malgré tout le
/// relief demandé. Mesuré sur la scène complète en 2560×1417 (RTX 3060) :
///
/// | sommets/m | triangles | fps  | relief   |
/// |-----------|-----------|------|----------|
/// | mur plat  |     3 264 | 48,6 | aucun    |
/// | 25        |    31 500 | 44,9 | invisible|
/// | 40        |    80 640 | 37,5 | franc    |
/// | 60        |   181 440 | 31,7 | idem 40  |
const WALL_VERTICES_PER_METER: f32 = 40.0;

/// Écart maximal toléré entre le mur triangulé et sa carte de hauteurs,
/// en mètres. C'est le curseur de la version ADAPTATIVE : on ne demande
/// plus une densité de triangles mais une QUALITÉ, et la subdivision
/// place les triangles là où le relief l'exige.
///
/// Mesuré sur cette scène (2560×1417, RTX 3060, GPU au repos) :
///
/// | version           | triangles | fps  |
/// |-------------------|-----------|------|
/// | uniforme 40/m     |    80 640 | 38,4 |
/// | adaptatif 20 mm   |    69 900 | 39,1 |
/// | adaptatif 12 mm   |    94 480 | 36,5 |
/// | adaptatif  5 mm   |   119 997 | 35,1 |
/// | uniforme 64/m     |   206 592 | —    |
///
/// Le gain est RÉEL mais modeste (−13 % de triangles à qualité égale) :
/// cette texture de briques a du relief partout — grain de la pierre,
/// briques légèrement bombées — donc peu de surface vraiment plate à
/// économiser. Sur un motif à larges plats, le test unitaire mesure
/// plutôt −40 %.
///
/// Le vrai apport est ailleurs : l'uniforme à finesse équivalente
/// (64 sommets/m, soit 1,6 cm) demanderait 206 592 triangles et NE
/// PASSAIT PAS tant que les buffers étaient dimensionnés sur la scène
/// CUITE des oracles logiciels (limite wgpu de 128 Mo). Depuis le
/// découplage (ensure_scene_capacity), ce plafond ne contraint plus que
/// les oracles ; l'adaptatif reste 42 % plus économe à finesse égale.
const WALL_MAX_ERROR: f32 = 0.020;
/// Profondeur du creux des joints, en mètres.
const WALL_RELIEF: f32 = 0.06;

/// Taille en mètres d'une répétition du motif de briques. Plus la tuile
/// est grande, plus les joints sont LARGES en mètres — donc plus la
/// grille arrive à les creuser sans devenir absurdement fine.
const WALL_TILE: f32 = 3.2;

/// Plage de hauteurs étirée sur toute l'amplitude (voir `displace`).
/// Cette carte-ci n'utilise en fait que [0,45 ; 0,85] — mesuré, pas
/// deviné : 0 % de ses texels sont hors de cette bande. Prise telle
/// quelle, la moitié de l'amplitude serait dépensée dans du vide. On
/// resserre un peu plus bas que 0,85 pour que les joints (les valeurs
/// autour de 0,5) plongent vraiment au fond.
const WALL_HEIGHT_RANGE: (f32, f32) = (0.45, 0.80);

pub fn demo_triangles(brick: BrickMaps, height: &crate::displace::HeightMap) -> Vec<Triangle> {
    let mut triangles = Vec::new();

    // Les pylônes : des colonnes carrées plantées en anneau, pierre
    // sombre mate — sauf deux en ACIER, qui n'existent la nuit que par
    // leurs reflets de lanternes. Chacune tourne d'un angle propre :
    // huit silhouettes, pas une palissade.
    let (vertices, indices) = crate::mesh::cube();
    for (pi, &(x, z, h, steel)) in PYLONS.iter().enumerate() {
        let scale = Vec3::new(PYLON_HALF, h * 0.5, PYLON_HALF);
        let pos = Vec3::new(x, -1.0 + h * 0.5, z);
        let rot = glam::Mat3::from_rotation_y(pi as f32 * 0.7);
        let place =
            |i: u16| pos + rot * (Vec3::from(vertices[i as usize].position) * scale);
        for tri in indices.chunks(3) {
            let t = Triangle::flat(
                place(tri[0]),
                place(tri[1]),
                place(tri[2]),
                if steel { [0.60, 0.61, 0.65] } else { [0.30, 0.29, 0.28] },
                0.04,
            );
            triangles.push(if steel {
                t.metal(0.22)
            } else {
                t.with_roughness(0.75)
            });
        }
    }

    // Le mur en RUINE : les BRIQUES en vraie géométrie, un pan isolé
    // derrière les pylônes. La lanterne la plus proche le prend en
    // lumière rasante — le pire angle pour une normal map, le meilleur
    // pour du VRAI relief : chaque brique jette son ombre sur le joint.
    let surface = crate::displace::displace_adaptive(
        &crate::displace::Displacement {
            corner: Vec3::new(-3.2, -1.0, -7.5),
            edge_u: Vec3::new(6.4, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 3.4, 0.0),
            tile: WALL_TILE,
            amplitude: WALL_RELIEF,
            vertices_per_meter: WALL_VERTICES_PER_METER,
            range: WALL_HEIGHT_RANGE,
            height,
        },
        &crate::displace::Adaptive {
            max_error: WALL_MAX_ERROR,
            base_cell: 0.25,
            max_level: 4,
        },
    );
    log::info!(
        "mur de briques déplacé : {} triangles",
        surface.triangle_count()
    );
    for tri in surface.indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let mut t = Triangle::smooth(
            surface.positions[i0],
            surface.positions[i1],
            surface.positions[i2],
            surface.normals[i0],
            surface.normals[i1],
            surface.normals[i2],
            [1.0, 1.0, 1.0],
            0.0,
        )
        .with_uvs(surface.uvs[i0], surface.uvs[i1], surface.uvs[i2])
        .with_roughness(0.85);
        t.textured = brick.base;
        // La géométrie porte déjà les briques : la normal map ne garde
        // que le grain plus fin que la maille (voir NORMAL_STRENGTH,
        // baissé en conséquence — sinon le relief compte double).
        t.normal_tex = brick.normal;
        t.rough_tex = brick.roughness;
        triangles.push(t);
    }

    // Le cube : un bloc d'OR. Un métal n'a pas de couche diffuse — sa
    // couleur EST celle de son reflet, ce que seul un Fresnel coloré sait
    // rendre. C'est aussi la seule matière où le lobe GGX porte 100 % de
    // l'énergie : le cube est donc la vitrine du BRDF, et le premier
    // objet de la scène dont l'aspect dépend entièrement de sa justesse.
    // Rugosité 0,35 : de l'or BROSSÉ — le matériau que la compensation
    // de multi-diffusion vient de débloquer. Sans elle, un métal rugueux
    // perd une part franche de son énergie à chaque rebond interne et
    // sort visiblement trop sombre.
    const OR: [f32; 3] = [1.00, 0.77, 0.34];
    let (vertices, indices) = crate::mesh::cube();
    let rotation = glam::Mat3::from_rotation_y(0.55);
    let scale = 0.62;
    let position = Vec3::new(-2.0, -1.0 + scale, -0.8);
    let place = |i: u16| position + rotation * (Vec3::from(vertices[i as usize].position) * scale);
    for tri in indices.chunks(3) {
        // `flat` : arêtes vives, c'est un cube.
        triangles.push(
            Triangle::flat(place(tri[0]), place(tri[1]), place(tri[2]), OR, 0.0).metal(0.35),
        );
    }

    // Un BLOC DE VERRE : la vitrine de la réfraction. Ce qu'on voit à
    // travers est déformé par Snell, les bords concentrent la lumière
    // (caustiques), et le Fresnel fait vivre ses faces — reflet rasant,
    // transparence de face.
    let (vertices, indices) = crate::mesh::cube();
    let g_rot = glam::Mat3::from_rotation_y(-0.35);
    let g_scale = Vec3::new(0.45, 0.95, 0.45);
    let g_pos = Vec3::new(2.05, -1.0 + 0.95, 1.7);
    let g_place =
        |i: u16| g_pos + g_rot * (Vec3::from(vertices[i as usize].position) * g_scale);
    for tri in indices.chunks(3) {
        triangles.push(
            Triangle::flat(
                g_place(tri[0]),
                g_place(tri[1]),
                g_place(tri[2]),
                [0.92, 0.98, 0.96], // très légère teinte verte de verre épais
                0.0,
            )
            .glass(),
        );
    }

    // La géométrie visible des lampes (l'éclairage, lui, passe par
    // l'échantillonnage direct — voir raytrace.wgsl).
    for (i, light) in demo_lights().iter().enumerate() {
        triangles.extend_from_slice(&light.as_triangles(i));
    }

    triangles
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
    _pad6: f32,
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

pub struct RayTracer {
    compute_pipeline: wgpu::ComputePipeline,
    blit_pipeline: wgpu::RenderPipeline,
    /// Blit avec tone mapping : pour la sortie HDR de DLSS.
    tonemap_blit_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    light_count: u32,
    triangle_buffer: wgpu::Buffer,
    /// Les positions seules (buffer « chaud » de la traversée logicielle).
    tri_pos_buffer: wgpu::Buffer,
    /// Les structures d'accélération du pilote : le décor est construit
    /// une fois (son BLAS reste référencé par le TLAS), chaque personnage
    /// est reconstruit à chaque pose.
    _static_blas: wgpu::Blas,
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
    /// La partie fixe de la scène (pièce, cube, lampes), en espace MONDE.
    static_triangles: Vec<Triangle>,
    /// Les espèces de la horde : un modèle skinné + son BLAS chacun.
    slots: Vec<CharacterSlot>,
    /// Les instances de la horde : (espèce, transformation monde).
    instances: Vec<(u32, glam::Mat4)>,
    /// La géométrie envoyée au GPU cette frame. En mode matériel :
    /// [statique | alien local]. En mode logiciel/brute : la scène CUITE
    /// (chaque instance dupliquée en espace monde) — l'oracle.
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
        let lights = demo_lights();
        let light_data = if lights.is_empty() {
            vec![QuadLight::zeroed()]
        } else {
            lights.clone()
        };
        let light_buffer = wgpu::util::DeviceExt::create_buffer_init(
            device,
            &wgpu::util::BufferInitDescriptor {
                label: Some("lampes"),
                contents: bytemuck::cast_slice(&light_data),
                usage: wgpu::BufferUsages::STORAGE,
            },
        );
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
        if let Some(m) = load("Alien.glb", 2.4, [0.55, 0.80, 0.50]) {
            models.push(m);
        }
        if let Some(m) = load("Goat.glb", 1.9, [0.80, 0.74, 0.66]) {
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

        // La horde : une grille d'instances dans la pièce, les espèces en
        // alternance, chacune sa position et son orientation. La GÉOMÉTRIE
        // n'existe qu'une fois par espèce — le TLAS duplique, gratuitement.
        let mut instances: Vec<(u32, glam::Mat4)> = Vec::new();
        if !models.is_empty() {
            // Quatre silhouettes entre les pylônes : les rayures
            // émissives des aliens deviennent des lucioles dans le noir,
            // et les oracles d'instanciation gardent de quoi travailler.
            for (i, &(x, z, yaw)) in [
                (-2.6f32, -2.4f32, 0.6f32),
                (2.9, -1.2, -2.2),
                (-0.4, 1.9, 2.8),
                (1.6, 3.2, 0.2),
            ]
            .iter()
            .enumerate()
            {
                instances.push((
                    i as u32 % models.len() as u32,
                    glam::Mat4::from_translation(glam::Vec3::new(x, -1.0, z))
                        * glam::Mat4::from_rotation_y(yaw),
                ));
            }
        }

        let static_triangles = demo_triangles(brick, &brick_height);
        let static_count = static_triangles.len();
        let models_count = models.iter().map(|c| c.triangle_count()).sum::<usize>();
        // Les buffers sont dimensionnés sur la scène RENDUE : la groupée
        // [statique | espèces locales], où la horde ne coûte qu'une fois
        // chaque espèce (le TLAS place les instances). La scène CUITE des
        // oracles logiciels — chaque instance dupliquée en espace monde —
        // peut être des dizaines de fois plus grosse : ses buffers ne
        // grandissent QUE si une voie logicielle est demandée (voir
        // ensure_scene_capacity). Le plafond de 128 Mo de wgpu ne
        // contraint donc plus que les oracles, jamais la scène rendue —
        // c'est la porte d'entrée de l'openworld.
        let grouped_count = static_count + models_count;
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
        let make_blas = |label: &str, count: usize, fast_build: bool| {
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
        };
        let (static_blas_vertex_buffer, static_blas_index_buffer, static_blas_size, static_blas) =
            make_blas("BLAS décor", static_count, false);
        // Un BLAS par espèce de la horde.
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

        // Le décor ne bouge jamais : sommets envoyés et BLAS construit
        // une fois pour toutes, ici.
        {
            let flat: Vec<[f32; 3]> = static_triangles
                .iter()
                .flat_map(|t| [t.v0, t.v1, t.v2])
                .collect();
            queue.write_buffer(&static_blas_vertex_buffer, 0, bytemuck::cast_slice(&flat));
            let mut encoder =
                device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("construction BLAS décor"),
                });
            encoder.build_acceleration_structures(
                std::iter::once(&wgpu::BlasBuildEntry {
                    blas: &static_blas,
                    geometry: wgpu::BlasGeometries::TriangleGeometries(vec![
                        wgpu::BlasTriangleGeometry {
                            size: &static_blas_size,
                            vertex_buffer: &static_blas_vertex_buffer,
                            first_vertex: 0,
                            vertex_stride: 12,
                            index_buffer: Some(&static_blas_index_buffer),
                            first_index: Some(0),
                            transform_buffer: None,
                            transform_buffer_offset: None,
                        },
                    ]),
                }),
                std::iter::empty(),
            );
            queue.submit([encoder.finish()]);
        }

        let mut tlas = device.create_tlas(&wgpu::CreateTlasDescriptor {
            label: Some("TLAS scène"),
            max_instances: 1 + instances.len() as u32,
            flags: wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE,
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        });
        // Instance 0 : le décor, identité, custom_data = 0.
        // Instances 1..N : la horde, custom_data = espèce + 1 (le shader
        // saura à quel offset lire les attributs).
        let to_rows_4x3 = |m: &glam::Mat4| -> [f32; 12] {
            let t = m.transpose().to_cols_array();
            t[..12].try_into().unwrap()
        };
        tlas[0] = Some(wgpu::TlasInstance::new(
            &static_blas,
            to_rows_4x3(&glam::Mat4::IDENTITY),
            0,
            0xFF,
        ));
        for (i, (slot, m)) in instances.iter().enumerate() {
            tlas[1 + i] = Some(wgpu::TlasInstance::new(
                &slots[*slot as usize].blas,
                to_rows_4x3(m),
                slot + 1,
                0xFF,
            ));
        }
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
            width,
            height,
        );

        Self {
            compute_pipeline,
            blit_pipeline,
            tonemap_blit_pipeline,
            uniform_buffer,
            light_buffer,
            light_count: lights.len() as u32,
            triangle_buffer,
            tri_pos_buffer,
            prev_triangle_buffer,
            order_buffer,
            bvh_buffer,
            attr_capacity: triangle_count,
            oracle_capacity: ORACLE_MIN_CAPACITY,
            triangle_count: grouped_count as u32,
            _static_blas: static_blas,
            tlas,
            static_triangles,
            slots,
            instances,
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
        // DLSS lâché comme dans resize() : il tient des vues sur les
        // textures qu'on va recréer (l'appelant le réactive s'il y tient
        // — en pratique, on ne grandit qu'en mode oracle, sans DLSS).
        self.dlss = None;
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
                self.current_triangles.clear();
                self.current_triangles.extend_from_slice(&self.static_triangles);
                self.prev_triangles.clear();
                self.prev_triangles.extend_from_slice(&self.static_triangles);
                for slot in &self.slots {
                    self.current_triangles.extend_from_slice(&slot.local);
                    self.prev_triangles.extend_from_slice(&slot.local_prev);
                }
                // Aujourd'hui la groupée tient toujours (dimensionnée à la
                // création) ; le jour où des espèces arrivent en streaming,
                // c'est ici qu'elles trouveront de la place.
                self.ensure_scene_capacity(&gpu.device, self.current_triangles.len(), false);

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
                bake(false, &self.static_triangles, &self.slots, &self.instances, &mut current);
                bake(true, &self.static_triangles, &self.slots, &self.instances, &mut prev);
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
            }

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
            static_tri_count: self.static_triangles.len() as u32,
            char0_tri_count: self.slots.first().map_or(0, |s| s.tri_count) as u32,
            debug_view: self.debug_view as u32,
            sky_textured: self.sky_textured as u32,
            prev_eye: prev_cam.0.to_array(),
            prev_half_w: prev_cam.4,
            prev_right: prev_cam.1.to_array(),
            prev_half_h: prev_cam.5,
            prev_up: prev_cam.2.to_array(),
            _pad6: 0.0,
            prev_forward: prev_cam.3.to_array(),
            _pad7: 0.0,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // Passe 1 : le calcul. Un groupe de 8×8 pixels par workgroup.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe raytracing"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 2 (mode DLSS) : la reconstruction. DLSS lit les buffers
        // basse résolution et écrit l'image pleine résolution — en Ray
        // Reconstruction, il DÉBRUITE en plus, guidé par le G-buffer.
        let mut blit_from_dlss = false;
        if dlss_this_frame {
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
    }
}
