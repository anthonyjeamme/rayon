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


use glam::Vec3;



mod accel;
mod dlss;
mod pipelines;
mod render;
mod scene;
mod timing;

use accel::*;
use dlss::{DlssKind, DlssState};
use pipelines::SizeDependent;
use timing::GpuTimer;

pub use dlss::DlssMode;
pub use scene::*;
pub use timing::PASS_NAMES;

/// Capacité de départ des buffers d'oracle (positions chaudes, BVH,
/// ordre) : un bouchon. La validation wgpu exige qu'un binding couvre au
/// moins un élément de son tableau — au-delà, ces buffers ne coûtent
/// rien tant qu'aucune voie logicielle n'a tourné.
const ORACLE_MIN_CAPACITY: usize = 64;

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
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/raytrace.wgsl").into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("blit.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/blit.wgsl").into()),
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
            size: std::mem::size_of::<render::RtUniforms>() as u64,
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

    /// La résolution de rendu du path tracer.
    pub fn render_resolution(&self) -> (u32, u32) {
        (self.width, self.height)
    }
}
