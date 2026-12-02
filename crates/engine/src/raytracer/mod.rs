//! Le path tracer temps réel, en compute shader.
//!
//! Pour chaque pixel, un programme ([`shaders/raytrace.wgsl`]) lance un
//! rayon dans la scène et suit son chemin de rebond en rebond. La
//! traversée passe par les cœurs RT (ray queries sur BLAS/TLAS) ; le BVH
//! logiciel et la force brute restent là comme ORACLES des tests.
//!
//! Le trajet d'une image :
//! 1. CPU : skinning des personnages, reconstruction de leurs BLAS et
//!    du TLAS (`render.rs`) ;
//! 2. passe « dedup » : réutilisation temporelle ReSTIR ;
//! 3. passe « cache » : résolution du cache de radiance ;
//! 4. passe « noyau » : le megakernel — rayon caméra, guides DLSS
//!    (profondeur, normales, motion vectors), chemin complet ;
//! 5. passe « spatial » : réutilisation spatiale ReSTIR ;
//! 6. DLSS (Ray Reconstruction ou Super Resolution), puis tone mapping
//!    et recopie vers la cible ([`shaders/blit.wgsl`]).
//!
//! Les passes 2 à 6 et les constructions BLAS/TLAS sont chronométrées
//! sur le GPU, et l'étape CPU découpée par tranche (`timing.rs`).


use crate::collide;
use crate::skinned;
use glam::Vec3;



mod accel;
mod assets;
mod dlss;
mod forest;
mod horizon;
mod volumetric;
pub use volumetric::sun_towards;
mod pipelines;
mod render;
mod scene;
mod timing;
mod trees;

use accel::*;
use dlss::{DlssKind, DlssState};
use pipelines::SizeDependent;
use timing::GpuTimer;

pub use dlss::{DlssMode, DlssPreset};
pub use scene::*;
pub use timing::{CPU_COUNT, CPU_NAMES, PASS_COUNT, PASS_NAMES};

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
    /// L'étage spatial ReSTIR (après le rendu, gather guidé par pixel).
    spatial_pipeline: wgpu::ComputePipeline,
    /// La recopie scratch → page du jour qui le suit.
    spatial_copy_pipeline: wgpu::ComputePipeline,
    /// La résolution du cache de radiance (avant le rendu).
    cache_resolve_pipeline: wgpu::ComputePipeline,
    /// Le cache de radiance (table de hachage monde, persistante).
    cache_buffer: wgpu::Buffer,
    blit_pipeline: wgpu::RenderPipeline,
    /// Blit avec tone mapping : pour la sortie HDR de DLSS.
    tonemap_blit_pipeline: wgpu::RenderPipeline,
    uniform_buffer: wgpu::Buffer,
    light_buffer: wgpu::Buffer,
    /// La grille XZ des lampes à portée (voir accel::light_grid).
    light_grid_buffer: wgpu::Buffer,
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
    /// La TUILE de coquille sur laquelle le carré résident est calé
    /// (monde ouvert). Gardée d'une frame à l'autre : c'est elle qui
    /// donne son hystérésis à la bascule — voir
    /// `world::shell_tile_with_hysteresis`.
    resident_tile: Option<(i32, i32)>,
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
    /// Le BÂTIMENT : sa hiérarchie d'amas (Nanite), un BLAS PAR AMAS —
    /// la coupe se choisit par œil et par instance à chaque frame
    /// (mesh::cluster_selected), gratuite à changer puisque le TLAS
    /// est refait de toute façon. Vide si l'asset manque.
    building_slots: Vec<FloraGpu>,
    /// La fiche de sélection de chaque amas (erreurs + sphères), dans
    /// l'ordre des slots.
    building_infos: Vec<crate::mesh::ClusterInfo>,
    /// Les poses des murs (figées à la création).
    building_instances: Vec<glam::Mat4>,
    /// La soupe BRUTE du bâtiment (espace local) : la géométrie de
    /// COLLISION, indépendante de la coupe du DAG. Voir
    /// [`RayTracer::collision_around`].
    building_mesh: Vec<Triangle>,
    /// L'ARBRE en trois niveaux (plein, décimé 35 cm, décimé 90 cm) —
    /// chaque instance élit son niveau par distance, chaque frame.
    /// Vide si l'asset manque.
    tree_slots: Vec<FloraGpu>,
    /// Les arbres à POSER : ceux des chunks résidents + la forêt
    /// lointaine en résidence pleine. Refaits au changement de
    /// résidence ; le niveau, lui, se re-choisit chaque frame.
    tree_instances: Vec<(u32, glam::Mat4)>,
    /// La FORÊT LOINTAINE (semis figé à la création) : la charge qui
    /// éprouve les niveaux — jamais posée dans les tests.
    far_trees: Vec<(u32, glam::Mat4)>,
    /// La SCÈNE INVITÉE (RAYON_SCENE, le Bistro) : un objet local
    /// unique, posé dans la clairière — résidence pleine seulement.
    scene_slot: Option<FloraGpu>,
    /// Sa pose (figée à la création).
    scene_instance: glam::Mat4,
    /// Ses LAMPES en espace scène (les points KHR_lights_punctual du
    /// glTF, réduits en panneaux) : l'assemblage les transforme par la
    /// pose et les ajoute à la suite des lanternes des chunks.
    scene_lights: Vec<QuadLight>,
    /// L'HORIZON : les tuiles de terrain lointain (clipmap statique,
    /// espace monde). Posées seulement en monde ouvert (< 0) —
    /// jamais dans les tests.
    far_terrain: Vec<FloraGpu>,
    /// L'empreinte XZ de chaque tuile (x0, z0, taille) : l'éclipse des
    /// tuiles recouvertes par le carré de résidence mobile en dépend.
    far_bounds: Vec<(f32, f32, f32)>,
    /// La clef de chaque tuile (voir horizon::HorizonKey) : au
    /// recentrage, les tuiles déjà là se gardent.
    far_keys: Vec<horizon::HorizonKey>,
    /// La tuile de 48 m sur laquelle l'horizon affiché est calé.
    horizon_tile: (i32, i32),
    /// Un recentrage en cours de calcul (Gap).
    horizon_job: Option<horizon::HorizonJob>,
    /// Les cartes du sol, pour les tuiles recalculées.
    horizon_ground: BrickMaps,
    /// La grille de brume volumétrique (voir volumetric.rs).
    fog_grid: volumetric::FogGrid,
    /// La brume volumétrique est-elle active (Gap) ? Sinon, la brume
    /// lisse seule.
    pub fog_volumetric: bool,
    /// Le vent qui pousse les bancs de brume (m/s).
    pub fog_wind: Vec3,
    /// Le contraste des bancs de brume : 0 = lisse, 1 = bancs francs.
    pub fog_patchiness: f32,
    /// L'HEURE du soleil (Gap) — None : le soleil historique, fixe.
    pub sun_hour: Option<f32>,
    /// L'AIR (aérosols + molécules) : nul hors Gap.
    pub air: Air,
    /// La forêt de Gap (None ailleurs).
    forest: Option<std::sync::Arc<forest::Forest>>,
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
    /// Le soleil. ALLUMÉ par défaut depuis que la scène est un monde
    /// ouvert en pleine journée (le bunker de la pièce noire vérifie
    /// qu'il ne fuit pas à travers les murs).
    pub sun_enabled: bool,
    /// PLEINE JOURNÉE : le ciel procédural bleu remplace l'image
    /// équirectangulaire (un couchant) — qui reste disponible en
    /// repassant à false pour l'ambiance crépuscule.
    pub sky_day: bool,
    /// La BRUME de hauteur (voir fog_segment dans le shader) — nulle
    /// hors Gap.
    pub fog: Fog,
    /// Avec DLSS-RR : la brume du rayon caméra passe par son entrée
    /// « transparence » (vrai, le défaut) ou se mélange à la couleur
    /// qu'il débruite (faux) — l'A/B de la touche B du viewer.
    pub fog_via_dlss: bool,
    /// ReSTIR : la réutilisation TEMPORELLE des réservoirs de lumière
    /// directe. Éteinte par défaut (tests et captures restent purs et
    /// déterministes) ; le viewer et le banc l'allument. Ne s'applique
    /// qu'à 1 échantillon/frame, hors accumulation.
    pub restir_temporal: bool,
    /// Le plafond de REBONDS d'un chemin (défaut 8). La roulette russe
    /// termine presque tous les chemins avant ; le baisser coupe de la
    /// lumière indirecte (biais sombre) contre des millisecondes.
    pub max_bounces: u32,
    /// Le nombre de CANDIDATS RIS de la lumière directe au premier
    /// impact (défaut 6) : une évaluation de BRDF chacun, aucun rayon.
    pub ris_candidates: u32,
    /// INSTRUMENT du banc, 0 en temps normal — l'image est FAUSSE dès
    /// qu'un bit est levé. Bit 0 : rayons de rebond bornés à 50 m ;
    /// bit 1 : le chemin s'arrête juste après le rayon de rebond ;
    /// bit 2 : rayons d'ombre du soleil bornés à 50 m ; bit 3 : pas de
    /// dépôt au cache quand le chemin s'y termine ; bit 4 : arrêt au
    /// rebond juste avant la lecture du cache ; bit 5 : toute lecture
    /// du cache termine le chemin, cellule mûre ou non ; bit 6 : arrêt
    /// au rebond sur les surfaces surtout spéculaires (que le cache ne
    /// termine jamais) ; bit 7 : le cache ne termine que les sommets à
    /// p_spec < 0,5 (l'ancien critère, sans la rugosité) ; bit 8 : le
    /// cache termine aussi ce qu'on voit dans un miroir ou à travers
    /// une vitre (l'ancien comportement) ; bit 9 : l'ancien guide de
    /// mouvement des reflets (l'objet au lieu de son image) ; bit 10 :
    /// les miroirs décrits au débruiteur par leur propre surface, sans
    /// remplacement par ce qu'ils montrent ; bit 11 : le verre tire au
    /// sort reflet OU transparence au rayon primaire au lieu de tracer
    /// les deux ; bit 12 : dans l'épaisseur du verre, tirage équilibré
    /// (au moins 25 % par branche) au lieu du taux de Fresnel ; bit 13 :
    /// le verre décrit au débruiteur par sa propre surface, sans
    /// remplacement par ce qu'on voit à travers.
    pub probe: u32,
    /// Le profil DLSS de la Ray Reconstruction — voir set_dlss_preset.
    dlss_preset: DlssPreset,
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
    /// La couche de la texture du SOL (0 = absente) — le shader coupe
    /// sa lecture au loin (fondu vers la couleur moyenne).
    ground_layer: f32,
    /// Le second matériau du sol, la TERRE (cartes du mélange par
    /// pixel — voir ground_mask dans le shader).
    ground_dirt: BrickMaps,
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
    /// Le temps CPU de la dernière frame dans `render`, par tranche
    /// (voir timing::CPU_NAMES).
    cpu_ms: [f32; timing::CPU_COUNT],
}

/// La hauteur du tronc pris pour la collision : au-delà, le personnage
/// est de toute façon sous le feuillage, dans lequel on doit pouvoir
/// entrer.
const TRUNK_HEIGHT: f32 = 4.0;

/// Le RAYON DU TRONC d'un maillage d'arbre, mesuré : la distance
/// horizontale à l'axe qui contient 90 % des sommets du bas. Le
/// nonantième centile plutôt que le maximum parce que les racines
/// s'évasent — un rayon pris sur elles ferait un pilier invisible autour
/// de l'arbre. Retourne (rayon, hauteur).
fn trunk_radius(tris: &[Triangle]) -> (f32, f32) {
    let mut base = f32::MAX;
    for t in tris {
        for v in [t.v0, t.v1, t.v2] {
            base = base.min(v[1]);
        }
    }
    // La tranche du pied : 30 cm au-dessus de la base. Assez haut pour
    // sortir des racines, assez bas pour rester dans le fût.
    let mut radii: Vec<f32> = Vec::new();
    for t in tris {
        for v in [t.v0, t.v1, t.v2] {
            if v[1] <= base + 0.3 {
                radii.push((v[0] * v[0] + v[2] * v[2]).sqrt());
            }
        }
    }
    if radii.is_empty() {
        return (0.2, TRUNK_HEIGHT);
    }
    radii.sort_by(f32::total_cmp);
    let r = radii[radii.len() * 9 / 10];
    // Un arbre sans tronc mesurable (feuillage seul) ne doit pas devenir
    // un obstacle invisible de plusieurs mètres.
    (r.clamp(0.05, 1.5), TRUNK_HEIGHT)
}

/// Ajoute un prisme octogonal vertical à la soupe — l'approximation d'un
/// cylindre qui évite d'écrire une seconde primitive de collision : tout
/// reste des triangles, donc tout passe par le seul chemin testé.
fn push_prism(out: &mut Vec<[Vec3; 3]>, base: Vec3, radius: f32, height: f32) {
    const SIDES: usize = 8;
    let ring = |i: usize, y: f32| {
        let a = i as f32 / SIDES as f32 * std::f32::consts::TAU;
        base + Vec3::new(a.cos() * radius, y, a.sin() * radius)
    };
    for i in 0..SIDES {
        let (a0, a1) = (ring(i, 0.0), ring((i + 1) % SIDES, 0.0));
        let (b0, b1) = (ring(i, height), ring((i + 1) % SIDES, height));
        out.push([a0, b0, b1]);
        out.push([a0, b1, a1]);
    }
}

impl RayTracer {
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        target_format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> Self {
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
        // La GRILLE de lampes (voir accel::light_grid) : en-tête (4 u32)
        // + cellules (offset, count) + liste d'index. Créée à zéro :
        // dim = 0 signifie « pas de grille », le shader retombe sur la
        // liste identité.
        let light_grid_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("grille de lampes"),
            size: (accel::LIGHT_GRID_U32S * 4) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Les ASSETS : modèles et clips, cartes, ruine et ses niveaux,
        // herbe, ciel, table GGX — et le tableau de textures commun
        // (voir assets.rs). Tout y est optionnel.
        let assets::Assets {
            models,
            character_clips,
            brick,
            brick_height,
            ground,
            ground_disp,
            dirt,
            building_dag,
            building_mesh,
            flora,
            prairie_variants,
            tree_lods,
            tree_crowns,
            scene,
            scene_lights,
            base_color_view,
            data_view,
            base_sampler,
            energy_lut_view,
            sky_view,
            sky_textured,
        } = assets::load(device, queue);

        // LE personnage : une seule instance, posée à son point
        // d'apparition — le contrôleur du viewer la déplacera. (La horde
        // de silhouettes a vécu ; les oracles d'instanciation gardent de
        // quoi travailler avec cette instance-là.)
        let mut instances: Vec<(u32, glam::Mat4)> = Vec::new();
        if !models.is_empty() {
            instances.push((
                0,
                glam::Mat4::from_translation(glam::Vec3::from(character_spawn())),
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
        world.set_prairie_variants(prairie_variants);
        // Les ESPÈCES d'arbres : le monde en sème les indices, leurs
        // maillages et leurs niveaux restent ici (emplacements à plat,
        // espèce × TREE_LODS + niveau).
        world.set_tree_species(tree_lods.len() / TREE_LODS);
        world.set_ground_maps(ground);
        world.set_ground_disp(ground_disp);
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

        // Géométrie et arbre changent à chaque image (pose du squelette +
        // rebuild) : buffers de taille fixe, remplis dans render().
        // Majorant du nombre de nœuds : un arbre binaire dont chaque
        // feuille tient au moins un triangle a au plus 2n - 1 nœuds.
        let triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("triangles"),
            size: (triangle_count * std::mem::size_of::<Triangle>()) as u64,
            // COPY_SRC : la page « d'hier » du statique se recopie
            // GPU→GPU depuis celle-ci à l'échange de résidence.
            usage: wgpu::BufferUsages::STORAGE
                | wgpu::BufferUsages::COPY_DST
                | wgpu::BufferUsages::COPY_SRC,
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

        // Un BLAS par VARIANTE de flore, construit UNE fois : le TLAS
        // en posera des centaines d'instances — l'herbe ne se cuit plus
        // dans les chunks, elle ne coûte qu'une matrice par bouquet.
        let flora_slots: Vec<FloraGpu> = flora
            .into_iter()
            .map(|tris| FloraGpu::upload(device, queue, "BLAS flore", tris))
            .collect();

        // L'ARBRE en trois niveaux, le même moule que les murs — et la
        // FORÊT LOINTAINE qui l'éprouve (posée en résidence pleine).
        let tree_slots: Vec<FloraGpu> = tree_lods
            .into_iter()
            .map(|tris| FloraGpu::upload(device, queue, "BLAS arbre", tris))
            .collect();
        let far_trees = far_tree_transforms(tree_slots.len() / TREE_LODS);

        // LA SCÈNE INVITÉE (le Bistro) : un seul gros objet LOCAL, posé
        // dans la clairière des plaines par une instance — le moule de
        // la flore, en plus grand.
        let scene_slot: Option<FloraGpu> =
            (!scene.is_empty()).then(|| FloraGpu::upload(device, queue, "BLAS scène", scene));
        let scene_instance = if crate::world::world_kind() == crate::world::WorldKind::Displace {
            // Le banc : le village est posé sur la table, sa place à
            // une dizaine de mètres devant le point d'apparition — pas
            // dans la clairière du nord comme une scène invitée.
            glam::Mat4::from_translation(Vec3::new(0.0, -1.0, -14.0))
        } else {
            glam::Mat4::from_translation(Vec3::from(crate::world::SCENE_POS))
        };

        // Les amas du bâtiment, le même moule que la flore : maillage
        // local + BLAS partagé — mais un BLAS par AMAS (≤ 128
        // triangles), et la fiche de sélection gardée à côté.
        let building_infos: Vec<crate::mesh::ClusterInfo> =
            building_dag.clusters.iter().map(|c| c.info).collect();
        let building_slots: Vec<FloraGpu> = building_dag
            .clusters
            .into_iter()
            .map(|c| FloraGpu::upload(device, queue, "BLAS amas bâtiment", c.tris))
            .collect();

        // L'HORIZON : le terrain au-delà de la démo, en trois COQUILLES
        // de tuiles de plus en plus grandes et grossières — la clipmap
        // STATIQUE d'un monde dont le joueur habite le centre. Grilles
        // alignées entre coquilles (384 = 8×48 = 2×192, 1536 = 8×192 =
        // 2×768) : aucune superposition entre elles, et les cellules
        // sous l'empreinte des chunks de la démo sont RETIRÉES (voir le
        // retain ci-dessous). En espace MONDE (bit local 0), un BLAS par
        // tuile, posées une fois pour toutes — et JAMAIS dans les tests
        // (résidence ≥ 0) : le brute force n'y survivrait pas.
        // (Dans GAP, l'horizon SE RECENTRE sur le joueur : voir le
        // module horizon. Ici, sa première disposition, autour du point
        // d'apparition.)
        let horizon_tile = crate::world::shell_tile_of(Vec3::from(character_spawn()));
        let horizon_specs = horizon::layout(horizon_tile);
        // La FORÊT de Gap (son propre semis, voir forest) : couronnes
        // pleines dans l'horizon, instances dans la première coquille.
        let forest: Option<std::sync::Arc<forest::Forest>> = horizon::mobile().then(|| {
            std::sync::Arc::new(forest::Forest {
                species: tree_crowns.len(),
                crowns: tree_crowns,
            })
        });
        let far_keys: Vec<horizon::HorizonKey> = horizon_specs.iter().map(|t| t.key).collect();
        let far_bounds: Vec<(f32, f32, f32)> =
            horizon_specs.iter().map(|t| (t.origin.x, t.origin.z, t.size)).collect();
        // Dans Gap, les arbres posés un par un sont ceux de la forêt,
        // dans la première coquille (les chunks n'en plantent plus).
        let far_trees = match &forest {
            Some(f) => f.near_trees(horizon::near_rect(&horizon_specs)),
            None => far_trees,
        };
        let far_terrain: Vec<FloraGpu> = {
            let tiles: Vec<FloraGpu> = horizon::build_many(&horizon_specs, ground, forest.as_deref())
                .into_iter()
                .map(|(_, tris)| FloraGpu::upload(device, queue, "BLAS horizon", tris))
                .collect();
            log::info!(
                "horizon : {} tuiles, {} triangles",
                tiles.len(),
                tiles.iter().map(|t| t.tri_count).sum::<usize>()
            );
            tiles
        };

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
                .map(|s| {
                    blas_entry(
                        &s.blas,
                        &s.blas_size,
                        &s.blas_vertex_buffer,
                        &s.blas_index_buffer,
                    )
                })
                // La flore, le bâtiment et l'horizon : sommets déjà
                // montés, BLAS construits ici une fois pour toutes.
                .chain(
                    flora_slots
                        .iter()
                        .chain(building_slots.iter())
                        .chain(tree_slots.iter())
                        .chain(scene_slot.iter())
                        .chain(far_terrain.iter())
                        .map(FloraGpu::build_entry),
                )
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

        // Les pipelines : compilés d'un bloc (voir pipelines.rs).
        let pipes = pipelines::build(device, target_format);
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

        // La grille de brume volumétrique (voir volumetric.rs) : ses
        // rayons d'ombre passent par le TLAS.
        let fog_grid = volumetric::FogGrid::new(device, &tlas);
        let size_dep = Self::create_size_dependent(
            device,
            &pipes.compute_layout,
            &pipes.blit_layout,
            &uniform_buffer,
            &light_buffer,
            &light_grid_buffer,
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
            &pipes.sampler,
            &cache_buffer,
            &fog_grid,
            width,
            height,
        );

        // Les chronos par passe, si la carte les offre.
        let timer = GpuTimer::new(device, queue);

        Self {
            compute_pipeline: pipes.compute_pipeline,
            dedup_pipeline: pipes.dedup_pipeline,
            spatial_pipeline: pipes.spatial_pipeline,
            spatial_copy_pipeline: pipes.spatial_copy_pipeline,
            cache_resolve_pipeline: pipes.cache_resolve_pipeline,
            cache_buffer,
            blit_pipeline: pipes.blit_pipeline,
            tonemap_blit_pipeline: pipes.tonemap_blit_pipeline,
            uniform_buffer,
            light_buffer,
            light_grid_buffer,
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
            resident_tile: None,
            chunks_gpu: std::collections::HashMap::new(),
            static_region: Vec::new(),
            slots,
            flora_slots,
            building_slots,
            building_infos,
            building_instances,
            building_mesh,
            tree_slots,
            tree_instances: Vec::new(),
            far_trees,
            scene_slot,
            scene_instance,
            scene_lights,
            far_terrain,
            far_bounds,
            far_keys,
            horizon_tile,
            horizon_job: None,
            horizon_ground: ground,
            fog_grid,
            fog_volumetric: crate::world::world_kind() == crate::world::WorldKind::Gap,
            fog_wind: Vec3::new(2.2, 0.15, 0.9),
            fog_patchiness: 0.85,
            // Gap : un soleil bas de matin (7 h 30, ~23° de haut).
            sun_hour: (crate::world::world_kind() == crate::world::WorldKind::Gap).then_some(7.5),
            air: if crate::world::world_kind() == crate::world::WorldKind::Gap {
                Air::CLEAR_MOUNTAIN
            } else {
                Air::NONE
            },
            forest,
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
            // GAP s'ouvre de NUIT (la place de fête : voir world::fete).
            sky_intensity: if gap_night() { GAP_NIGHT_SKY } else { DAY_SKY_INTENSITY },
            traversal: Traversal::Hardware,
            samples_per_frame: 1,
            furnace: Furnace::Off,
            debug_view: DebugView::Off,
            sun_enabled: !gap_night(),
            sky_day: !gap_night(),
            fog_via_dlss: true,
            // Gap : PAS de brume de hauteur par défaut (« on oublie un
            // moment la brume », 2026-12-02) — l'air seul ; RAYON_BRUME
            // la remet au départ, la touche B en jeu.
            fog: if crate::world::world_kind() == crate::world::WorldKind::Gap
                && std::env::var_os("RAYON_BRUME").is_some()
            {
                Fog::GAP_MORNING
            } else {
                Fog::NONE
            },
            restir_temporal: false,
            max_bounces: 8,
            ris_candidates: 6,
            probe: 0,
            dlss_preset: DlssPreset::Performance,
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
            sampler: pipes.sampler,
            base_color_view,
            data_view,
            energy_lut_view,
            sky_view,
            sky_textured,
            ground_layer: ground.base,
            ground_dirt: dirt,
            base_sampler,
            compute_layout: pipes.compute_layout,
            blit_layout: pipes.blit_layout,
            size_dep,
            width,
            height,
            display_width: width,
            display_height: height,
            dlss: None,
            timer,
            cpu_ms: [0.0; timing::CPU_COUNT],
        }
    }

    /// Pilote LE personnage : sa transformation monde, son allure, la
    /// vitesse à laquelle le contrôleur le déplace vraiment (unités de
    /// scène par seconde, horizontale) et le pas de temps de la frame. À
    /// appeler chaque frame ; sans effet si le personnage ou ses clips
    /// manquent sur le disque.
    ///
    /// La locomotion n'est plus une suite d'états qu'on fondrait l'un
    /// dans l'autre : c'est UN BLENDSPACE continu repos → marche →
    /// course, dont les jalons sont les vitesses MESURÉES des clips. À
    /// 1,8 u/s le mélange sort 77 % de marche, et la cadence partagée se
    /// règle pour que ce mélange-là avance exactement à 1,8 — c'est ça
    /// qui plante les pieds au sol, pas un fondu. Seule la chute reste un
    /// état à part (aucune foulée à mélanger) ; on y va par un fondu
    /// court, lui aussi porté par un paramètre qui glisse.
    ///
    /// L'arbre est posé à la PREMIÈRE frame pilotée, pas au chargement :
    /// tant que personne ne pilote, le personnage garde sa playlist —
    /// une pure fonction du temps, dont dépendent les rendus de
    /// référence.
    pub fn drive_character(
        &mut self,
        transform: glam::Mat4,
        gait: Gait,
        ground_speed: f32,
        dt: f32,
    ) {
        let Some([idle, walk, run, fall]) = self.character_clips else {
            return;
        };
        if let Some(inst) = self.instances.first_mut() {
            inst.1 = transform;
        }
        let Some(slot) = self.slots.first_mut() else {
            return;
        };
        if !slot.model.has_blend_tree() {
            slot.model.set_locomotion_tree([idle, walk, run, fall]);
        }
        // Les paramètres GLISSENT : c'est eux qui portent la transition,
        // il n'y a plus de fondu entre états à faire. 0,12 s pour la
        // vitesse, plus sec pour le décollage — sauter et atterrir se
        // voient, les traîner en longueur fait flotter.
        slot.model
            .approach_param(skinned::P_LOCO_SPEED, ground_speed, 0.12, dt);
        slot.model.approach_param(
            skinned::P_LOCO_AIR,
            if gait == Gait::Fall { 1.0 } else { 0.0 },
            0.06,
            dt,
        );
        // La cadence suit la MÊME vitesse lissée que le mélange, sinon
        // l'amplitude de la foulée et son rythme se contrediraient
        // pendant toute la montée en vitesse.
        slot.model
            .match_ground_speed(Some(slot.model.param(skinned::P_LOCO_SPEED)));
    }

    /// La GÉOMÉTRIE DE COLLISION autour d'un point, en espace monde :
    /// les props solides des chunks assemblés, les murs, et les TRONCS
    /// des arbres proches.
    ///
    /// C'est une géométrie À PART, jamais celle du rendu. Le rendu
    /// choisit son niveau de détail par distance et par frame ; une
    /// collision qui suivrait ces choix ferait traverser un mur selon
    /// l'endroit d'où on le regarde. Les murs viennent donc de la soupe
    /// brute (`building_mesh`) et pas des amas du DAG, et les troncs sont
    /// des prismes — pas le maillage du feuillage, dans lequel on doit
    /// pouvoir entrer.
    ///
    /// NE CONTIENT PAS le terrain : une fonction analytique le donne
    /// exactement (`world::terrain_height_render`), c'est plus juste et
    /// mille fois moins cher que ses triangles. Ni la scène invitée (le
    /// Bistro) : 4,2 M de triangles demandent leur propre index, filtrer
    /// la soupe entière à chaque changement de secteur coûterait plus que
    /// tout le reste.
    ///
    /// À reconstruire quand le personnage change de secteur, pas à chaque
    /// frame.
    pub fn collision_around(&self, eye: Vec3, radius: f32) -> collide::CollisionWorld {
        let mut tris: Vec<[Vec3; 3]> = Vec::new();
        let near = |p: Vec3, margin: f32| {
            let d = Vec3::new(p.x - eye.x, 0.0, p.z - eye.z);
            d.length() <= radius + margin
        };
        let mut push = |t: &Triangle, m: Option<&glam::Mat4>| {
            let v = [Vec3::from(t.v0), Vec3::from(t.v1), Vec3::from(t.v2)];
            tris.push(match m {
                None => v,
                Some(m) => v.map(|p| m.transform_point3(p)),
            });
        };

        // 1. Les props des chunks ASSEMBLÉS (pylônes, bacs, reliques) —
        // déjà en espace monde. Le monde nu n'en a aucun.
        let half = crate::world::CHUNK_SIZE * 0.5;
        for &key in &self.resident {
            let center = Vec3::new(
                (key.0 as f32 + 0.5) * crate::world::CHUNK_SIZE,
                0.0,
                (key.1 as f32 + 0.5) * crate::world::CHUNK_SIZE,
            );
            if !near(center, half * std::f32::consts::SQRT_2) {
                continue;
            }
            if let Some(gpu) = self.chunks_gpu.get(&key) {
                for t in &gpu.chunk.solid {
                    push(t, None);
                }
            }
        }

        // 2. Les MURS : la soupe brute, posée par chaque instance. On
        // n'inclut que celles dont le pied tombe dans le rayon élargi de
        // la demi-diagonale du bâtiment.
        if !self.building_mesh.is_empty() {
            let mut lo = Vec3::splat(f32::MAX);
            let mut hi = Vec3::splat(f32::MIN);
            for t in &self.building_mesh {
                for v in [t.v0, t.v1, t.v2] {
                    lo = lo.min(Vec3::from(v));
                    hi = hi.max(Vec3::from(v));
                }
            }
            let reach = (hi - lo).length() * 0.5;
            for m in &self.building_instances {
                if !near(m.w_axis.truncate(), reach) {
                    continue;
                }
                // Le tri se fait en espace LOCAL : on y ramène l'œil une
                // fois, plutôt que de transformer les 8 000 triangles du
                // mur pour découvrir que les trois quarts sont loin.
                let local_eye = m.inverse().transform_point3(eye);
                for t in &self.building_mesh {
                    let c = (Vec3::from(t.v0) + Vec3::from(t.v1) + Vec3::from(t.v2)) / 3.0;
                    let d = Vec3::new(c.x - local_eye.x, 0.0, c.z - local_eye.z);
                    // La marge couvre la taille d'un triangle : on garde
                    // celui dont le centre sort à peine du rayon.
                    if d.length() > radius + 1.0 {
                        continue;
                    }
                    push(t, Some(m));
                }
            }
        }

        // 3. Les TRONCS : un prisme par arbre proche. Le rayon est
        // MESURÉ sur le maillage de l'espèce (voir trunk_radius), pas
        // choisi — un chêne et un bouleau du pack n'ont pas le même pied.
        let species = if TREE_LODS > 0 {
            self.tree_slots.len() / TREE_LODS
        } else {
            0
        };
        let mut measured: Vec<Option<(f32, f32)>> = vec![None; species];
        for (sp, m) in &self.tree_instances {
            let sp = *sp as usize;
            if sp >= species || !near(m.w_axis.truncate(), 3.0) {
                continue;
            }
            let (r, h) = *measured[sp].get_or_insert_with(|| {
                // Le niveau le plus GROSSIER suffit : la simplification
                // épargne le bois, seul le feuillage s'éclaircit.
                trunk_radius(&self.tree_slots[sp * TREE_LODS + TREE_LODS - 1].tris)
            });
            let scale = m.x_axis.truncate().length().max(1e-3);
            push_prism(&mut tris, m.w_axis.truncate(), r * scale, h * scale);
        }

        log::debug!(
            "collision : {} triangles dans {radius} m autour de {eye:?}",
            tris.len()
        );
        collide::CollisionWorld::new(tris, 1.0)
    }

    /// La vitesse au sol qu'implique la pose affichée du personnage —
    /// l'instrument du patinage, à comparer à la vitesse réelle du
    /// contrôleur. `None` s'il n'y a pas de personnage.
    pub fn character_ground_speed(&self) -> Option<f32> {
        self.slots.first().map(|s| s.model.ground_speed())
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

/// Gap s'ouvre de nuit (demande d'Anthony, 2026-12-02) : ses guirlandes
/// et lampadaires ne se voient qu'ainsi. Les autres mondes gardent le
/// plein jour (les tests en dépendent). `RAYON_JOUR` (option `--jour`
/// du viewer) ouvre Gap en plein jour.
fn gap_night() -> bool {
    crate::world::world_kind() == crate::world::WorldKind::Gap && std::env::var_os("RAYON_JOUR").is_none()
}

/// La BRUME de hauteur : densité au niveau de base (1/m ; la visibilité
/// y vaut ~3/densité), épaisseur de la couche (m), altitude de base
/// (y monde), asymétrie de la diffusion vers le soleil (0 = égale dans
/// toutes les directions, → 1 = tout vers l'avant).
#[derive(Clone, Copy, Debug)]
pub struct Fog {
    pub density: f32,
    pub height: f32,
    pub base: f32,
    pub g: f32,
}

impl Fog {
    /// Pas de brume : le rendu ne change pas d'un bit.
    pub const NONE: Fog = Fog { density: 0.0, height: 150.0, base: 0.0, g: 0.6 };
    /// La brume de matin de la cuvette de Gap (choix d'Anthony,
    /// 2026-12-02) : ~2 km de visibilité au niveau de la ville, plus
    /// épaisse au fond des vallées (la Durance, ~130 m plus bas : ×2,4),
    /// presque rien sur les crêtes (+1 000 m : ÷800). Avec les bancs de
    /// la grille volumétrique, la densité locale va de ×0,12 à ×2,5 :
    /// 0,0014 noyait la vue face au soleil bas, la brume s'y allumant
    /// toute (diffusion vers l'avant) — 0,0009, g = 0,5.
    pub const GAP_MORNING: Fog = Fog { density: 0.0009, height: 150.0, base: -1.0, g: 0.5 };
}

/// L'AIR : il n'est jamais vide. Des AÉROSOLS (poussières, pollen,
/// humidité fine) — partout, à toutes les altitudes, avec une diffusion
/// surtout vers l'avant : face au soleil, l'air s'allume, et l'ombre
/// d'un arbre le découpe en rayons — et des MOLÉCULES (Rayleigh) qui
/// bleuissent le lointain.
#[derive(Clone, Copy, Debug)]
pub struct Air {
    /// Aérosols au niveau de base (1/m) — la visibilité vaut ~3/densité.
    pub density: f32,
    /// Leur asymétrie (0 = partout pareil, → 1 = tout vers l'avant).
    pub g: f32,
    /// Les molécules : ×1 = l'air au niveau de la mer.
    pub rayleigh: f32,
}

impl Air {
    pub const NONE: Air = Air { density: 0.0, g: 0.75, rayleigh: 0.0 };
    /// Un air de montagne clair (Gap, 2026-12-02) : ~25 km de
    /// visibilité, aérosols vers l'avant (g = 0,75), Rayleigh à ~0,9
    /// (l'air de la cuvette, ~700 m d'altitude).
    pub const CLEAR_MOUNTAIN: Air = Air { density: 1.2e-4, g: 0.75, rayleigh: 0.9 };
}

/// Le ciel de la nuit de Gap : bien plus sombre que le crépuscule des
/// tests (NIGHT_SKY_INTENSITY, 0,25) — la colline se devine, ce sont
/// les lampes qui éclairent.
const GAP_NIGHT_SKY: f32 = 0.06;
