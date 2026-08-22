//! Le MONDE en chunks : une grille infinie, générée par hachage.
//!
//! Chaque case de 12 m × 12 m se déduit entièrement de ses coordonnées :
//! mêmes coordonnées, même chunk — au triangle près. C'est la clef de
//! voûte du streaming : rien à sauvegarder, rien à synchroniser, les
//! oracles logiciels reproduisent le monde exact que la voie matérielle
//! rend, et un golden test reste un golden test.
//!
//! Un chunk fournit deux choses : sa géométrie SOLIDE (pylônes, ruines,
//! cubes — en espace monde, le TLAS place chaque chunk avec l'identité)
//! et ses LAMPES. Les triangles de lampe sont ajoutés à l'assemblage par
//! le raytracer, qui seul connaît l'index GLOBAL de chaque lampe dans le
//! buffer résident.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;

use crate::raytracer::{BrickMaps, QuadLight, Triangle};

/// Côté d'un chunk, en mètres.
pub const CHUNK_SIZE: f32 = 12.0;
/// Rayon de résidence, en chunks : 2 → un carré de 5 × 5 autour de la
/// caméra, soit 60 m de monde éclairé. Le reste n'existe pas (encore).
pub const RESIDENT_RADIUS: i32 = 2;

/// Le BUNKER de la pièce noire : un chunk réservé qui ne contient
/// qu'une boîte de pierre TOTALEMENT close. Dehors : plein soleil et
/// ciel de jour (réglés par le test). Dedans : le noir absolu — chaque
/// pixel non noir est une FUITE de lumière : fissure d'epsilon entre
/// triangles, rayon d'ombre qui transperce, trou de maillage.
/// Coordonnées publiques : le test place sa caméra à l'intérieur.
pub const BUNKER_CHUNK: (i32, i32) = (7, 7);
/// Le centre de la boîte (l'intérieur fait ~5,2 × 4 × 5,2 m).
pub const BUNKER_CENTER: [f32; 3] = [90.0, 1.0, 90.0];

/// Un chunk généré : la matière et les lampes.
pub struct Chunk {
    /// Géométrie solide, en espace MONDE (le TLAS place à l'identité).
    pub solid: Vec<Triangle>,
    /// Les lampes du chunk. Leur géométrie visible est ajoutée par
    /// l'assemblage (l'index global n'est connu qu'à ce moment-là).
    pub lights: Vec<QuadLight>,
    /// La FLORE du chunk : des INSTANCES (variante, transformation
    /// monde), plus des triangles — le raytracer possède un BLAS par
    /// variante et le TLAS les pose. C'est ce qui a sorti l'herbe du
    /// statique cuit : un chunk n'en porte que quelques matrices.
    pub flora: Vec<(u32, glam::Mat4)>,
}

impl Chunk {
    /// Nombre total de triangles une fois les lampes ajoutées — la
    /// taille que le BLAS et l'assemblage doivent prévoir.
    pub fn triangle_count(&self) -> usize {
        self.solid.len() + self.lights.len() * 2
    }

    /// La géométrie complète [solide | lampes], les lampes numérotées à
    /// partir de `light_base` (l'index global de la première). Le BLAS
    /// est construit sur cet ordre : l'assemblage DOIT le reproduire.
    pub fn geometry(&self, light_base: usize) -> Vec<Triangle> {
        let mut out = self.solid.clone();
        for (i, light) in self.lights.iter().enumerate() {
            out.extend_from_slice(&light.as_triangles(light_base + i));
        }
        out
    }
}

/// Le générateur : l'état partagé (la ruine pré-déplacée) + la mémoïse.
pub struct World {
    brick: BrickMaps,
    /// La ruine de briques, déplacée UNE fois en espace local (coin à
    /// l'origine, face +z), puis posée par translation/rotation. La
    /// subdivision adaptative coûte des secondes : on ne la paie qu'au
    /// démarrage, jamais au passage d'une frontière de chunk.
    ruin: Vec<Triangle>,
    /// Le BÂTIMENT glTF (assets/buildings) : maillage local, base à
    /// y = 0, posé près du spawn. Vide si l'asset manque.
    building: Vec<Triangle>,
    /// L'HERBE (assets/nature) : le NOMBRE de variantes de bouquets —
    /// les maillages vivent chez le raytracer (BLAS partagés), le monde
    /// ne sème que des transformations.
    flora_variants: usize,
    cache: HashMap<(i32, i32), Arc<Chunk>>,
}

/// PCG déterministe sur les coordonnées : le hasard FIGÉ du monde.
fn hash(cx: i32, cz: i32, salt: u32) -> u32 {
    let mut state = (cx as u32).wrapping_mul(0x9E37_79B9)
        ^ (cz as u32).wrapping_mul(0x85EB_CA6B)
        ^ salt.wrapping_mul(0xC2B2_AE35);
    state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((state >> ((state >> 28) + 4)) ^ state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

/// Un flottant [0, 1) tiré du hachage.
fn hashf(cx: i32, cz: i32, salt: u32) -> f32 {
    hash(cx, cz, salt) as f32 * (1.0 / 4_294_967_296.0)
}

impl World {
    pub fn new(brick: BrickMaps, height: &crate::displace::HeightMap) -> Self {
        // La ruine locale : 6,4 m × 3,4 m, mêmes cartes que le mur
        // d'origine mais un seuil d'erreur plus lâche (3 cm) — un pan de
        // ruine par-ci par-là n'a pas besoin de la finesse d'un mur de
        // premier plan, et le budget triangles est multiplié par le
        // nombre de ruines résidentes.
        let surface = crate::displace::displace_adaptive(
            &crate::displace::Displacement {
                corner: Vec3::ZERO,
                edge_u: Vec3::new(6.4, 0.0, 0.0),
                edge_v: Vec3::new(0.0, 3.4, 0.0),
                tile: 3.2,
                amplitude: 0.06,
                vertices_per_meter: 40.0,
                range: (0.45, 0.80),
                height,
            },
            &crate::displace::Adaptive {
                max_error: 0.030,
                base_cell: 0.25,
                max_level: 4,
            },
        );
        let mut ruin = Vec::new();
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
            t.normal_tex = brick.normal;
            t.rough_tex = brick.roughness;
            ruin.push(t);
        }
        log::info!("ruine de briques déplacée : {} triangles", ruin.len());
        Self {
            brick,
            ruin,
            building: Vec::new(),
            flora_variants: 0,
            cache: HashMap::new(),
        }
    }

    /// Installe le bâtiment glTF (chargé par le raytracer, qui possède
    /// le tableau de textures). À appeler AVANT la première génération.
    pub fn set_building(&mut self, building: Vec<Triangle>) {
        self.building = building;
    }

    /// Déclare le nombre de variantes d'herbe disponibles (leurs
    /// maillages restent chez le raytracer). À appeler AVANT la
    /// première génération.
    pub fn set_flora_variants(&mut self, count: usize) {
        self.flora_variants = count;
    }

    /// L'ensemble résident autour d'un œil, trié (ordre DÉTERMINISTE :
    /// l'assemblage des attributs et des lampes en dépend).
    pub fn resident_around(eye: Vec3) -> Vec<(i32, i32)> {
        Self::resident_around_radius(eye, RESIDENT_RADIUS)
    }

    /// La même résidence, à rayon choisi — les tests d'ORACLE réduisent
    /// la scène (le brute force teste chaque triangle par rayon sous le
    /// TDR de Windows : 25 chunks avec l'herbe le dépassent).
    pub fn resident_around_radius(eye: Vec3, radius: i32) -> Vec<(i32, i32)> {
        let cx = (eye.x / CHUNK_SIZE).floor() as i32;
        let cz = (eye.z / CHUNK_SIZE).floor() as i32;
        let mut out = Vec::new();
        for z in cz - radius..=cz + radius {
            for x in cx - radius..=cx + radius {
                out.push((x, z));
            }
        }
        out
    }

    /// Le chunk (cx, cz), généré à la première demande puis mémoïsé.
    pub fn chunk(&mut self, cx: i32, cz: i32) -> Arc<Chunk> {
        if let Some(c) = self.cache.get(&(cx, cz)) {
            return c.clone();
        }
        let c = Arc::new(self.generate(cx, cz));
        self.cache.insert((cx, cz), c.clone());
        c
    }

    /// La recette d'un chunk. Tout vient du hachage des coordonnées —
    /// `&self` seulement : la même recette peut cuire sur n'importe quel
    /// thread, et deux cuissons du même chunk sont identiques au bit près.
    pub fn generate(&self, cx: i32, cz: i32) -> Chunk {
        let origin = Vec3::new(cx as f32 * CHUNK_SIZE, -1.0, cz as f32 * CHUNK_SIZE);
        let mut solid = Vec::new();
        let mut lights = Vec::new();
        let (cube_verts, cube_idx) = crate::mesh::cube();

        // Le chunk du BUNKER : rien d'autre que la boîte close. Un cube
        // fermé (maillage étanche, sommets partagés) — pas six murs
        // assemblés, dont les coutures seraient autant de fissures
        // possibles. C'est le test qui doit trouver les fuites, pas la
        // géométrie qui doit les offrir.
        if (cx, cz) == BUNKER_CHUNK {
            let center = Vec3::from(BUNKER_CENTER);
            // Des murs ÉPAIS : deux coques emboîtées. Une feuille simple
            // fuit à l'échelle de l'ulp — un rayon sur ~10⁷ passe par la
            // couture entre deux triangles (mesuré : 2-3 pixels par
            // rendu, identiques dans les DEUX traversées). Avec 20 cm
            // d'épaisseur, la couture d'une coque donne sur la face
            // pleine de l'autre : le zéro strict redevient exigible.
            for half in [Vec3::new(2.8, 2.2, 2.8), Vec3::new(2.6, 2.0, 2.6)] {
                for tri in cube_idx.chunks(3) {
                    let p =
                        |i: u16| center + Vec3::from(cube_verts[i as usize].position) * half;
                    solid.push(
                        Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), [0.35, 0.34, 0.33], 0.04)
                            .with_roughness(0.8),
                    );
                }
            }
            return Chunk {
                solid,
                lights,
                flora: Vec::new(),
            };
        }

        // Une boîte posée au sol : le legos de tout le chunk.
        let push_box = |center: Vec3, half: Vec3, yaw: f32, albedo: [f32; 3],
                            steel: bool,
                            out: &mut Vec<Triangle>| {
            let rot = glam::Mat3::from_rotation_y(yaw);
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| {
                    center + rot * (Vec3::from(cube_verts[i as usize].position) * half)
                };
                let t = Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), albedo, 0.04);
                out.push(if steel {
                    t.metal(0.22)
                } else {
                    t.with_roughness(0.75)
                });
            }
        };

        // Les PYLÔNES : 2 à 4, sur une sous-grille 2×2 tremblée — jamais
        // au bord (une lanterne déportée doit rester dans son chunk).
        let count = 2 + (hash(cx, cz, 1) % 3) as usize;
        for p in 0..count {
            let (gx, gz) = ((p % 2) as f32, (p / 2 % 2) as f32);
            let jx = hashf(cx, cz, 10 + p as u32) * 3.0 - 1.5;
            let jz = hashf(cx, cz, 20 + p as u32) * 3.0 - 1.5;
            let x = origin.x + 3.0 + gx * 6.0 + jx;
            let z = origin.z + 3.0 + gz * 6.0 + jz;
            let h = 2.5 + hashf(cx, cz, 30 + p as u32) * 3.0;
            let yaw = hashf(cx, cz, 40 + p as u32) * std::f32::consts::TAU;
            let steel = hash(cx, cz, 50 + p as u32) % 5 == 0;
            push_box(
                Vec3::new(x, -1.0 + h * 0.5, z),
                Vec3::new(0.30, h * 0.5, 0.30),
                yaw,
                if steel {
                    [0.60, 0.61, 0.65]
                } else {
                    [0.30, 0.29, 0.28]
                },
                steel,
                &mut solid,
            );
            // Une LANTERNE sur environ un pylône sur deux : un petit
            // panneau sous potence, déporté vers le centre du chunk.
            if hash(cx, cz, 60 + p as u32) % 2 == 0 {
                let center = origin + Vec3::new(CHUNK_SIZE * 0.5, 0.0, CHUNK_SIZE * 0.5);
                let toward =
                    (Vec3::new(center.x - x, 0.0, center.z - z)).normalize_or_zero();
                let c = Vec3::new(x, -1.0 + h * 0.62, z) + toward * 0.60;
                let warm = hash(cx, cz, 70 + p as u32) % 4 != 0;
                let tint: [f32; 3] = if warm {
                    [1.00, 0.62, 0.30]
                } else {
                    [0.72, 0.84, 1.00]
                };
                let power = 14.0 + hashf(cx, cz, 80 + p as u32) * 14.0;
                lights.push(QuadLight::new(
                    c + Vec3::new(-0.16, 0.0, -0.16),
                    Vec3::new(0.0, 0.0, 0.32),
                    Vec3::new(0.32, 0.0, 0.0),
                    [power * tint[0], power * tint[1], power * tint[2]],
                ));
            }
        }

        // Un BAC À EAU : quatre margelles de pierre et une nappe d'eau —
        // du verre en nappe mince (transmission) : le Fresnel fait les
        // REFLETS (rasant = miroir, aplomb = transparent), la réfraction
        // teinte et montre le damier du fond. Le sol global sert de
        // fond ; l'eau chevauche légèrement les margelles (aucune
        // couture d'epsilon entre nappe et pierre).
        let push_basin = |center_xz: Vec3, inner: f32, solid: &mut Vec<Triangle>| {
            let th = 0.16;
            let wall_h = 0.40;
            let stone = [0.38, 0.37, 0.36];
            let cx0 = center_xz.x;
            let cz0 = center_xz.z;
            for (dx, dz, hx, hz) in [
                (inner + th * 0.5, 0.0, th * 0.5, inner + th),
                (-(inner + th * 0.5), 0.0, th * 0.5, inner + th),
                (0.0, inner + th * 0.5, inner, th * 0.5),
                (0.0, -(inner + th * 0.5), inner, th * 0.5),
            ] {
                push_box(
                    Vec3::new(cx0 + dx, -1.0 + wall_h * 0.5, cz0 + dz),
                    Vec3::new(hx, wall_h * 0.5, hz),
                    0.0,
                    stone,
                    false,
                    solid,
                );
            }
            let y = -1.0 + wall_h - 0.12; // la nappe, 12 cm sous la margelle
            let r = inner + th * 0.5;
            let water = [0.62, 0.86, 0.88];
            let (a, b, c, d) = (
                Vec3::new(cx0 - r, y, cz0 - r),
                Vec3::new(cx0 + r, y, cz0 - r),
                Vec3::new(cx0 + r, y, cz0 + r),
                Vec3::new(cx0 - r, y, cz0 + r),
            );
            solid.push(Triangle::flat(a, b, c, water, 0.02).water());
            solid.push(Triangle::flat(a, c, d, water, 0.02).water());
        };
        // Un chunk sur huit en porte un ; le chunk du SPAWN en a un
        // GARANTI (Anthony veut voir l'eau sans chercher). Sa position
        // est retenue : l'herbe ne pousse pas dans l'eau.
        let mut basin: Option<(Vec3, f32)> = None;
        if (cx, cz) == (0, 0) {
            let c = origin + Vec3::new(9.0, 0.0, 9.0);
            push_basin(c, 1.2, &mut solid);
            basin = Some((c, 1.2));
        } else if (cx, cz) == (0, -1) && !self.building.is_empty() {
            // La RUINE INDUSTRIELLE glTF, face au spawn (le regard
            // initial part vers −z) : posée au sol, trois-quarts.
            let place = Vec3::new(3.0, -1.0, -6.5);
            let rot = glam::Mat3::from_rotation_y(0.35);
            for t in &self.building {
                let mut w = *t;
                w.v0 = (place + rot * Vec3::from(t.v0)).to_array();
                w.v1 = (place + rot * Vec3::from(t.v1)).to_array();
                w.v2 = (place + rot * Vec3::from(t.v2)).to_array();
                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                solid.push(w);
            }
        } else if hash(cx, cz, 14) % 8 == 0 {
            let bx = origin.x + 4.0 + hashf(cx, cz, 15) * 4.0;
            let bz = origin.z + 4.0 + hashf(cx, cz, 16) * 4.0;
            let inner = 1.0 + hashf(cx, cz, 17) * 0.8;
            push_basin(Vec3::new(bx, 0.0, bz), inner, &mut solid);
            basin = Some((Vec3::new(bx, 0.0, bz), inner));
        }

        // L'HERBE : trois foyers par chunk, un VRAI tapis — une dizaine
        // de bouquets qui se CHEVAUCHENT dans un disque de 2 m (Anthony :
        // « de l'herbe dense !! », pas des souches éparses). Variante,
        // cap et taille hachés ; jamais dans l'eau du bac. Le chunk
        // n'émet que des INSTANCES (variante, matrice) : les triangles
        // vivent une seule fois chez le raytracer, le TLAS fait le
        // reste — même semis exactement qu'à l'époque cuite (mêmes
        // hachages, mêmes transformations).
        let mut flora: Vec<(u32, glam::Mat4)> = Vec::new();
        if self.flora_variants > 0 {
            for cl in 0..3u32 {
                let fx = origin.x + 2.4 + hashf(cx, cz, 100 + cl) * 7.2;
                let fz = origin.z + 2.4 + hashf(cx, cz, 110 + cl) * 7.2;
                let count = 10 + (hash(cx, cz, 120 + cl) % 3) as u32;
                for k in 0..count {
                    let salt = 130 + cl * 40 + k;
                    let ang = hashf(cx, cz, salt) * std::f32::consts::TAU;
                    let rad = hashf(cx, cz, salt + 200).sqrt() * 1.8;
                    let px = fx + ang.cos() * rad;
                    let pz = fz + ang.sin() * rad;
                    if let Some((c, inner)) = basin {
                        let d = Vec3::new(px - c.x, 0.0, pz - c.z).length();
                        if d < inner + 0.7 {
                            continue;
                        }
                    }
                    let var = (hash(cx, cz, salt + 400) as usize) % self.flora_variants;
                    let yaw = hashf(cx, cz, salt + 600) * std::f32::consts::TAU;
                    let scale = 2.0 + hashf(cx, cz, salt + 800) * 1.2;
                    flora.push((
                        var as u32,
                        glam::Mat4::from_translation(Vec3::new(px, -1.0, pz))
                            * glam::Mat4::from_rotation_y(yaw)
                            * glam::Mat4::from_scale(Vec3::splat(scale)),
                    ));
                }
            }
        }

        // Une RUINE de briques, un chunk sur six : le pan pré-déplacé,
        // posé le long d'une direction cardinale hachée.
        if hash(cx, cz, 2) % 6 == 0 {
            let quarter = (hash(cx, cz, 3) % 4) as f32 * std::f32::consts::FRAC_PI_2;
            let rot = glam::Mat3::from_rotation_y(quarter);
            let place = origin
                + Vec3::new(
                    1.6 + hashf(cx, cz, 4) * 2.0,
                    0.0,
                    1.6 + hashf(cx, cz, 5) * 2.0,
                );
            for t in &self.ruin {
                let mut w = *t;
                w.v0 = (place + rot * Vec3::from(t.v0)).to_array();
                w.v1 = (place + rot * Vec3::from(t.v1)).to_array();
                w.v2 = (place + rot * Vec3::from(t.v2)).to_array();
                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                solid.push(w);
            }
        }

        // Un CUBE D'OR un chunk sur huit ; un BLOC DE VERRE (avec son
        // accent de couleur derrière) sur un autre huitième. Les vitrines
        // des matériaux vivent dans le monde, pas dans une scène de démo.
        let relic = hash(cx, cz, 6) % 8;
        let rx = origin.x + 4.0 + hashf(cx, cz, 7) * 4.0;
        let rz = origin.z + 4.0 + hashf(cx, cz, 8) * 4.0;
        if relic == 3 {
            const OR: [f32; 3] = [1.00, 0.77, 0.34];
            let s = 0.45 + hashf(cx, cz, 9) * 0.3;
            let yaw = hashf(cx, cz, 11) * std::f32::consts::TAU;
            let rot = glam::Mat3::from_rotation_y(yaw);
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| {
                    Vec3::new(rx, -1.0 + s, rz)
                        + rot * (Vec3::from(cube_verts[i as usize].position) * s)
                };
                solid.push(
                    Triangle::flat(p(tri[0]), p(tri[1]), p(tri[2]), OR, 0.0).metal(0.35),
                );
            }
            // Sa braise, au pied.
            lights.push(QuadLight::new(
                Vec3::new(rx - 0.45, -0.95, rz - 0.15),
                Vec3::new(0.40, 0.0, 0.20),
                Vec3::new(0.0, 0.22, 0.0),
                [6.5, 1.4, 0.5],
            ));
        } else if relic == 5 {
            let yaw = hashf(cx, cz, 12) * std::f32::consts::TAU;
            let rot = glam::Mat3::from_rotation_y(yaw);
            let half = Vec3::new(0.45, 0.95, 0.45);
            for tri in cube_idx.chunks(3) {
                let p = |i: u16| {
                    Vec3::new(rx, -1.0 + half.y, rz)
                        + rot * (Vec3::from(cube_verts[i as usize].position) * half)
                };
                solid.push(
                    Triangle::flat(
                        p(tri[0]),
                        p(tri[1]),
                        p(tri[2]),
                        [0.92, 0.98, 0.96],
                        0.0,
                    )
                    .glass(),
                );
            }
            // L'accent derrière le verre : la teinte est hachée aussi.
            let hue = hashf(cx, cz, 13);
            let accent = [
                1.2 + 6.0 * (1.0 - hue),
                2.6,
                1.2 + 6.0 * hue,
            ];
            lights.push(QuadLight::new(
                Vec3::new(rx + 0.30, -0.92, rz - 0.65),
                Vec3::new(0.0, 0.28, 0.0),
                Vec3::new(-0.50, 0.0, 0.25),
                accent,
            ));
        }

        Chunk { solid, lights, flora }
    }

    /// Les couches de texture des briques (pour les tests).
    pub fn brick(&self) -> BrickMaps {
        self.brick
    }
}

/// Le CHARGEUR : la même recette, cuite sur un thread d'arrière-plan.
///
/// Au passage d'une frontière, cinq chunks naissent d'un coup ; les
/// générer dans la frame, c'est un à-coup senti à la manette. Le chargeur
/// reçoit les demandes, cuit ailleurs, et livre quand c'est prêt — la
/// frame assemble ce qu'elle A, l'horizon se remplit une frame plus tard.
///
/// Le déterminisme du monde rend le chemin BLOQUANT trivial : `get_now`
/// cuit sur place, et si le thread livre plus tard le même chunk, les
/// deux copies sont identiques au bit près — aucune course possible.
pub struct ChunkLoader {
    gen: Arc<World>,
    req_tx: std::sync::mpsc::Sender<(i32, i32)>,
    res_rx: std::sync::mpsc::Receiver<((i32, i32), Arc<Chunk>)>,
    /// Les demandes en vol (envoyées, pas encore livrées).
    pending: std::collections::HashSet<(i32, i32)>,
    /// Les chunks livrés — la mémoïse que `World.cache` tenait avant.
    ready: HashMap<(i32, i32), Arc<Chunk>>,
}

impl ChunkLoader {
    pub fn new(gen: World) -> Self {
        let gen = Arc::new(gen);
        let (req_tx, req_rx) = std::sync::mpsc::channel::<(i32, i32)>();
        let (res_tx, res_rx) = std::sync::mpsc::channel();
        let worker = gen.clone();
        std::thread::Builder::new()
            .name("chunk-loader".into())
            .spawn(move || {
                while let Ok((cx, cz)) = req_rx.recv() {
                    let chunk = Arc::new(worker.generate(cx, cz));
                    if res_tx.send(((cx, cz), chunk)).is_err() {
                        break; // le raytracer est parti : plus personne à livrer
                    }
                }
            })
            .expect("thread chunk-loader");
        Self {
            gen,
            req_tx,
            res_rx,
            pending: std::collections::HashSet::new(),
            ready: HashMap::new(),
        }
    }

    /// Récolte les livraisons du thread. À appeler chaque frame.
    pub fn drain(&mut self) {
        while let Ok((key, chunk)) = self.res_rx.try_recv() {
            self.pending.remove(&key);
            self.ready.insert(key, chunk);
        }
    }

    /// Demande une cuisson en arrière-plan — sans effet si le chunk est
    /// déjà prêt ou déjà en vol.
    pub fn request(&mut self, key: (i32, i32)) {
        if self.ready.contains_key(&key) || self.pending.contains(&key) {
            return;
        }
        self.pending.insert(key);
        let _ = self.req_tx.send(key);
    }

    /// Le chunk, s'il est livré.
    pub fn get(&self, key: (i32, i32)) -> Option<&Arc<Chunk>> {
        self.ready.get(&key)
    }

    /// Le chemin BLOQUANT (tests, captures, toute première frame) :
    /// cuit sur place si absent. Voir l'en-tête pour l'absence de course.
    pub fn get_now(&mut self, key: (i32, i32)) -> Arc<Chunk> {
        if let Some(c) = self.ready.get(&key) {
            return c.clone();
        }
        let c = Arc::new(self.gen.generate(key.0, key.1));
        self.ready.insert(key, c.clone());
        c
    }

    /// Les couches de texture des briques (relais vers le générateur).
    pub fn brick(&self) -> BrickMaps {
        self.gen.brick()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_world() -> World {
        World::new(BrickMaps::default(), &crate::displace::HeightMap::flat())
    }

    /// Mêmes coordonnées, même chunk — au bit près. C'est le contrat qui
    /// rend le monde streamable ET testable.
    #[test]
    fn le_monde_est_deterministe() {
        let mut a = flat_world();
        let mut b = flat_world();
        for &(cx, cz) in &[(0, 0), (-3, 7), (12, -5)] {
            let ca = a.chunk(cx, cz);
            let cb = b.chunk(cx, cz);
            assert_eq!(ca.solid.len(), cb.solid.len());
            assert_eq!(ca.lights.len(), cb.lights.len());
            for (ta, tb) in ca.solid.iter().zip(cb.solid.iter()) {
                assert_eq!(ta.v0, tb.v0);
                assert_eq!(ta.albedo, tb.albedo);
            }
        }
    }

    /// Chaque chunk reste dans sa case (marge : une lanterne déportée).
    /// Un triangle qui déborde irait se faire ranger dans le BLAS d'un
    /// chunk mais éclairerait comme s'il vivait dans un autre.
    #[test]
    fn un_chunk_reste_dans_sa_case() {
        let mut w = flat_world();
        for &(cx, cz) in &[(0, 0), (5, -2), (-8, 3), (2, 9)] {
            let c = w.chunk(cx, cz);
            let (x0, z0) = (cx as f32 * CHUNK_SIZE, cz as f32 * CHUNK_SIZE);
            for t in c.geometry(0) {
                for v in [t.v0, t.v1, t.v2] {
                    assert!(
                        v[0] >= x0 - 0.01 && v[0] <= x0 + CHUNK_SIZE + 0.01,
                        "x = {} hors de [{x0}, {}] au chunk ({cx}, {cz})",
                        v[0],
                        x0 + CHUNK_SIZE
                    );
                    assert!(
                        v[2] >= z0 - 0.01 && v[2] <= z0 + CHUNK_SIZE + 0.01,
                        "z = {} hors du chunk ({cx}, {cz})",
                        v[2]
                    );
                }
            }
        }
    }

    /// Le chargeur livre exactement ce que la cuisson sur place produit :
    /// le thread d'arrière-plan n'a pas de recette à lui.
    #[test]
    fn le_chargeur_livre_le_meme_monde() {
        let mut loader = ChunkLoader::new(flat_world());
        let keys = [(0, 0), (-3, 7), (12, -5)];
        for &k in &keys {
            loader.request(k);
        }
        let reference = flat_world();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        for &k in &keys {
            let delivered = loop {
                loader.drain();
                if let Some(c) = loader.get(k) {
                    break c.clone();
                }
                assert!(std::time::Instant::now() < deadline, "chunk {k:?} jamais livré");
                std::thread::yield_now();
            };
            let baked = reference.generate(k.0, k.1);
            assert_eq!(delivered.solid.len(), baked.solid.len());
            assert_eq!(delivered.lights.len(), baked.lights.len());
            for (ta, tb) in delivered.solid.iter().zip(baked.solid.iter()) {
                assert_eq!(ta.v0, tb.v0);
                assert_eq!(ta.albedo, tb.albedo);
            }
        }
        // Et le chemin bloquant rend la MÊME copie que la livraison.
        let now = loader.get_now(keys[0]);
        assert!(Arc::ptr_eq(&now, loader.get(keys[0]).unwrap()));
    }

    /// L'ensemble résident : 5 × 5 centré sur la case de l'œil, dans un
    /// ordre stable (l'assemblage des attributs en dépend).
    #[test]
    fn la_residence_suit_l_oeil() {
        let r = World::resident_around(Vec3::new(0.5, 0.0, 0.5));
        assert_eq!(r.len(), 25);
        assert_eq!(r[0], (-2, -2));
        assert_eq!(r[24], (2, 2));
        let r2 = World::resident_around(Vec3::new(CHUNK_SIZE + 0.5, 0.0, 0.5));
        assert_eq!(r2[0], (-1, -2));
    }
}
