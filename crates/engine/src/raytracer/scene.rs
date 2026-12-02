//! Les TYPES de la scène : le triangle et ses matériaux (miroir exact du
//! WGSL), les lampes, et les enums de pilotage du rendu (traversée, four,
//! vues de diagnostic, allure du personnage).

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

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
    /// La PORTÉE : la fenêtre de sélection du shader s'annule au-delà
    /// (light_window). Calculée de l'intensité — la distance où la
    /// contribution devient invisible (lum × aire / d² = 5e-4, seuil
    /// choisi pour que la flaque d'une lanterne reste entière même en
    /// ambiance de NUIT). Les lanternes à géométrie récupèrent le peu
    /// tronqué par les rayons BRDF (MIS) ; les panneaux sans matière du
    /// Bistro le perdent.
    pub range: f32,
    pub edge2: [f32; 3],
    _pad2: f32,
    pub emission: [f32; 3],
    _pad3: f32,
}

impl QuadLight {
    pub fn new(corner: Vec3, edge1: Vec3, edge2: Vec3, emission: [f32; 3]) -> Self {
        let area = edge1.cross(edge2).length();
        let lum = 0.2126 * emission[0] + 0.7152 * emission[1] + 0.0722 * emission[2];
        Self {
            corner: corner.to_array(),
            area,
            edge1: edge1.to_array(),
            range: (lum.max(0.0) * area / 5e-4).sqrt().clamp(10.0, 200.0),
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
pub const NIGHT_SKY_INTENSITY: f32 = 0.25;

/// PLEINE JOURNÉE (demande d'Anthony, 2026-08-22 : « met pleine journée
/// l'ambiance générale ») : le ciel procédural bleu à cette intensité +
/// le soleil — l'image équirectangulaire, un couchant, reste disponible
/// pour l'ambiance crépuscule (sky_day = false).
pub const DAY_SKY_INTENSITY: f32 = 1.2;

/// Les couches du mur de briques dans le tableau de textures
/// (numéro + 1, 0 = carte absente). Un vrai matériau PBR : la couleur
/// ne fait qu'un tiers du travail, relief et rugosité font le reste.
#[derive(Clone, Copy, Default)]
pub struct BrickMaps {
    pub base: f32,
    pub normal: f32,
    pub roughness: f32,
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
    /// Le même mouvement, encodé en clair pour les tests (rouge/vert =
    /// x/y en pixels ÷ 64 autour de 0,5 ; bleu = reflet net).
    SpecularMotionRaw = 9,
    /// Ce que le reflet montre, peint d'un damier 3D (une couleur par
    /// cube de 50 cm du monde) : l'image sans bruit des tests de
    /// reprojection.
    SpecularContent = 10,
}

impl DebugView {
    pub const ALL: [DebugView; 11] = [
        DebugView::Off,
        DebugView::Wireframe,
        DebugView::Density,
        DebugView::Clusters,
        DebugView::Normals,
        DebugView::Uvs,
        DebugView::Albedo,
        DebugView::Roughness,
        DebugView::SpecularMotion,
        DebugView::SpecularMotionRaw,
        DebugView::SpecularContent,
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
            DebugView::SpecularMotionRaw => "reflets-brut",
            DebugView::SpecularContent => "reflets-damier",
        }
    }

    /// La vue suivante, en boucle.
    pub fn next(self) -> Self {
        let i = Self::ALL.iter().position(|v| *v == self).unwrap_or(0);
        Self::ALL[(i + 1) % Self::ALL.len()]
    }
}
/// Le nombre de NIVEAUX DE DÉTAIL par espèce d'arbre : le plein, puis
/// deux éclaircissements du feuillage. Les emplacements GPU sont rangés
/// à plat — espèce × TREE_LODS + niveau — et les instances portent leur
/// espèce ; c'est cet accord-là que toute la chaîne (monde, TLAS,
/// cuisson des oracles) doit respecter.
pub const TREE_LODS: usize = 3;

/// Où le personnage contrôlé apparaît (le viewer part du même point —
/// à l'écart des pylônes, jamais à moins de 1,5 m du bord d'un chunk).
pub const CHARACTER_SPAWN: [f32; 3] = [0.6, -1.0, 0.6];

/// Où l'on APPARAÎT vraiment. C'est [`CHARACTER_SPAWN`] — sauf quand
/// une scène invitée est chargée : elle vit à 300 m des plaines
/// (world::SCENE_POS), et personne n'a envie de marcher 300 m pour
/// voir ce qu'il vient d'ouvrir. On se pose alors DEVANT elle : 55 m
/// au sud, soit une douzaine de mètres hors de son emprise (le Bistro
/// descend jusqu'à 43 m au sud de son pivot — se poser plus près colle
/// le nez à un mur, essayé), et bien à l'intérieur du disque aplani de
/// sa clairière (78 m). Les tests, qui ne posent jamais RAYON_SCENE,
/// gardent le spawn des plaines.
/// Une SCÈNE INVITÉE est-elle demandée (RAYON_SCENE non vide) ? Elle
/// décide du point d'apparition et du cap : on ouvre le viewer pour la
/// regarder, pas pour lui tourner le dos.
pub fn guest_scene() -> bool {
    std::env::var("RAYON_SCENE").map_or(false, |v| {
        // Le banc de displacement n'est pas une scène invitée : son
        // cube est posé à quelques mètres du spawn, pas dans la
        // clairière du nord — on ne déménage donc pas le personnage.
        !v.trim().is_empty() && v.trim() != "displace"
    })
}

pub fn character_spawn() -> [f32; 3] {
    if !guest_scene() {
        return CHARACTER_SPAWN;
    }
    let (x, z) = (crate::world::SCENE_POS[0], crate::world::SCENE_POS[2] - 55.0);
    [x, -1.0 + crate::world::terrain_height(x, z), z]
}

/// L'allure du personnage contrôlé — chacune a son clip.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gait {
    Idle,
    Walk,
    Run,
    /// En l'air (saut, chute) : le clip falling_idle.
    Fall,
}
