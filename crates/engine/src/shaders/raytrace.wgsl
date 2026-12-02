// Les ray queries et les structures d'accélération sont une extension de
// wgpu : elle se déclare avant tout le reste (obligatoire depuis wgpu 28).
enable wgpu_ray_query;

// Le path tracer — la lumière calculée pour de vrai.
//
// Différence avec le raytracer v0 : quand un rayon touche une surface, il
// ne pose plus seulement la question « la lampe est-elle visible ? » — il
// REBONDIT dans une direction aléatoire pour mesurer la lumière qui arrive
// de partout (le damier qui éclaire les jambes, le ciel qui éclaire les
// épaules…). C'est du Monte-Carlo : chaque échantillon est bruité, la
// MOYENNE converge vers la vérité physique.
//
// Deux régimes :
// - en mouvement : 1 échantillon/pixel/image → bruité, mais fluide ;
// - en pause : les images s'ACCUMULENT dans un buffer flottant, le bruit
//   fond en une seconde. C'est notre étalon — la version lente qui dit la
//   vérité, contre laquelle tout futur temps réel se validera.
//
// Le « hasard » est simulé (hash du pixel + numéro d'image) : même graine,
// même image — le rendu reste déterministe et testable.

struct RtUniforms {
    eye: vec3f,      time: f32,
    right: vec3f,    half_w: f32,
    up: vec3f,       half_h: f32,
    forward: vec3f,  sky_intensity: f32,
    size: vec2u,     triangle_count: u32,
    // 0 = brute force (oracle absolu), 1 = BVH logiciel (oracle du
    // matériel), 2 = cœurs RT (ray queries).
    traversal: u32,
    frame_index: u32,
    // Échantillons calculés par invocation (1 en temps réel, plus pour
    // les captures et les tests).
    samples_per_frame: u32,
    // 1 = repartir de zéro (scène en mouvement), 0 = accumuler (pause).
    reset: u32,
    // Le test du four blanc : tout blanc, ciel blanc uniforme, pas de
    // soleil → l'image DOIT être un blanc uniforme exact. Plus sombre =
    // énergie perdue, plus clair = énergie inventée.
    furnace: u32,
    // Le jitter sous-pixel imposé (mode DLSS) : DLSS doit CONNAÎTRE le
    // décalage appliqué à la caméra — on utilise donc le sien plutôt que
    // notre hasard. jitter_fixed = 1 l'active.
    jitter: vec2f,
    near: f32,
    far: f32,
    jitter_fixed: u32,
    // 1 = profondeur linéaire (distance caméra, pour DLSS Ray
    // Reconstruction), 0 = profondeur « hardware » [0,1] (pour DLSS SR).
    depth_linear: u32,
    light_count: u32,
    // 0 = pas de soleil (scène intérieure : le plafond le bloque de toute
    // façon, autant économiser un rayon d'ombre par rebond).
    sun_enabled: u32,
    // Voie matérielle : offsets dans le buffer groupé
    // [décor | espèce 0 locale | espèce 1 locale].
    static_tri_count: u32,
    char0_tri_count: u32,
    // 0 = l'image normale ; sinon une vue de diagnostic (voir debug_color).
    debug_view: u32,
    // 1 = ciel texturé (équirectangulaire), 0 = dégradé de repli.
    sky_textured: u32,
    // La caméra de la frame PRÉCÉDENTE : les motion vectors projettent
    // « où c'était hier » avec l'œil d'hier — indispensable dès que la
    // caméra bouge.
    prev_eye: vec3f,     prev_half_w: f32,
    prev_right: vec3f,   prev_half_h: f32,
    // ReSTIR : bit 0 = réutilisation temporelle active, bit 1 = jeter
    // l'historique (les index de lampes viennent d'être renumérotés par
    // un changement de résidence — les réservoirs pointeraient n'importe
    // où), bit 2 = étage spatial (paires réciproques + carte de
    // duplication), bit 3 = cache de radiance (terminaison des chemins
    // au 2ᵉ rebond diffus dans la table de hachage monde).
    prev_up: vec3f,      restir: u32,
    prev_forward: vec3f,
    // La couche de la texture du SOL (0 = pas de sol texturé) : le
    // shader coupe sa lecture au loin — voir GROUND_FAR_COLOR.
    ground_layer: f32,
    // Le second matériau du sol, la TERRE : mélangée à l'herbe PAR
    // PIXEL, au masque de bruit (voir ground_mask). 0 = absente.
    dirt_base: f32,
    dirt_normal: f32,
    dirt_rough: f32,
    // Biais de MIP (en niveaux, ≤ 0). En DLSS, le rendu est plus bas que
    // l'affichage mais l'upscaler reconstruit des pixels d'AFFICHAGE :
    // l'empreinte doit viser leur taille, pas celle du pixel de rendu —
    // log2(hauteur de rendu / hauteur d'affichage), −1 en Performance.
    mip_bias: f32,
    // Les FLAQUES du sol : 1 = elles vivent, 0 = sol sec partout. Le
    // monde nu les éteint (Anthony n'en veut pas) ; la démo, dont les
    // références gardent la mémoire, les conserve.
    puddles: f32,
    // Trois f32 de bourrage, pas un vec3 : l'alignement d'un vec3 est
    // 16 côté WGSL et 4 côté Rust — le miroir se désaccorderait.
    // Le plafond de rebonds d'un chemin, et le nombre de candidats RIS
    // au premier impact — des réglages (RayTracer::max_bounces,
    // ris_candidates).
    max_bounces: u32,
    ris_candidates: u32,
    // INSTRUMENT du banc (0 en temps normal) — voir RayTracer::probe.
    probe: u32,
    // La BRUME de hauteur (voir fog_segment) : densité au niveau de base
    // (1/m, 0 = pas de brume), épaisseur de la couche (m), altitude de
    // base (y monde), asymétrie de la phase vers le soleil.
    fog_density: f32,
    fog_height: f32,
    fog_base: f32,
    fog_g: f32,
    // 1 : la brume du rayon caméra part à DLSS-RR par son entrée
    // « transparence » (out_fog) au lieu d'être mélangée à la couleur.
    fog_overlay: u32,
    // La GRILLE de brume volumétrique (étape 2, voir fog.wgsl) : 1 = le
    // rayon caméra lit sa brume dans le cumul de la grille (ombres du
    // soleil, bancs qui dérivent) jusqu'à fog_grid_far, la brume lisse
    // prenant le relais au-delà.
    fog_grid: u32,
    fog_grid_near: f32,
    fog_grid_far: f32,
    // La direction VERS LA LUMIÈRE (= -vers le soleil) réglée par
    // l'heure (Gap) ; (0, 0, 0) = le soleil historique, au bit près.
    sun_x: f32,
    sun_y: f32,
    sun_z: f32,
    sun_pad: f32,
    // L'AIR (voir fog_segment) : les aérosols (poussières, humidité
    // fine — densité au niveau de base, 1/m, et leur diffusion vers
    // l'avant) et les molécules (Rayleigh, ×1 = l'air au niveau de la
    // mer). Ils sont partout, à toutes les altitudes, brume ou pas.
    air_density: f32,
    air_g: f32,
    rayleigh: f32,
    air_pad: f32,
    // Le vent et le contraste des bancs (la marche par pixel recalcule la
    // brume comme la grille, voir fog.wgsl).
    fog_wind: vec3f,
    fog_patchiness: f32,
    // La POUSSIÈRE d'un volume clos (la salle aux rayons de Gap) : sa
    // boîte, sa densité (1/m, 0 = aucune), sa diffusion.
    dust_min: vec3f,
    dust_density: f32,
    dust_max: vec3f,
    dust_g: f32,
};
@group(0) @binding(0) var<uniform> u: RtUniforms;

@group(0) @binding(2) var out_tex: texture_storage_2d<rgba8unorm, write>;

// Le RÉSERVOIR d'un pixel (ReSTIR) : l'échantillon de lampe retenu la
// frame d'avant, et de quoi le remettre en jeu. Deux pages ping-pong
// dans le même buffer (parité du numéro de frame) : on lit celle d'hier,
// on écrit celle d'aujourd'hui.
//   d0.x = (u, v) du point sur le panneau, empaquetés en 2×16 bits
//          (précision ~1/65535 : des microns sur une lanterne) ;
//   d0.y = W, le poids de contribution ;
//   d0.z = M, la CONFIANCE (combien de candidats ce réservoir résume) ;
//   d0.w = l'index de la lampe ;
//   d1   = la normale et la distance caméra du point d'ombrage — les
//          HEURISTIQUES DE SIMILARITÉ du tap spatial (et la validation
//          du temporel aux désocclusions) en ont besoin.
struct Reservoir {
    d0: vec4f,
    d1: vec4f,
}
@group(0) @binding(23) var<storage, read_write> reservoirs: array<Reservoir>;

// La CARTE DE DUPLICATION (ReSTIR PT Enhanced, §5) : pour chaque pixel
// de la page d'HIER, la part de ses voisins (17×17) qui portent une COPIE
// de son échantillon — même lampe, mêmes bits d'uv (la réutilisation
// copie l'échantillon tel quel : l'égalité bit à bit est l'identité).
// Écrite par la passe `dedup_main` avant le rendu, lue par la fusion :
// plus un échantillon est dupliqué autour, plus son plafond de
// confiance fond — c'est ce qui casse la boucle d'amplification des
// chaînes de voisins (le +10 % mesuré quand le tap spatial était nu).
@group(0) @binding(24) var<storage, read_write> dup_map: array<f32>;

// Le rayon du tap SPATIAL, en pixels de rendu. Le papier de production
// (Wyman & Panteleev, HPG 2021) utilise 30 px à plus haute résolution ;
// notre rendu DLSS est plus petit. BORNE STRUCTURELLE : la fenêtre de
// la carte de duplication (17×17, rayon 8) doit COUVRIR ce disque —
// une copie essaimée hors fenêtre est invisible au comptage, le
// plafond ne fond pas, et la boucle d'amplification repart (mesuré :
// rayon 16 + fenêtre 9×9 → +5,9 % de biais, collance ×1,6).
const RESTIR_SPATIAL_RADIUS: f32 = 8.0;

// Le CACHE DE RADIANCE (façon SHaRC, le cache de production NVIDIA) :
// une table de hachage en espace MONDE. Chaque cellule (voxel de 50 cm)
// accumule la radiance SORTANTE mesurée aux sommets diffus des chemins ;
// les chemins suivants, arrivés au 2ᵉ rebond diffus, s'y TERMINENT en
// lisant la valeur au lieu de continuer à rebondir. Le multi-rebond se
// construit tout seul, frame après frame : la valeur déposée contient
// déjà les terminaisons d'hier.
//   tag       : l'empreinte de la cellule (0 = vide) — deux hachages
//               indépendants, l'index et l'empreinte, pour détecter les
//               collisions au lieu de mélanger deux endroits du monde ;
//   ar/ag/ab  : l'accumulateur de la frame (virgule fixe 1/1024, atomique) ;
//   an        : le nombre d'échantillons de la frame ;
//   packed_*  : la radiance RÉSOLUE (f16 : r, g | b, confiance) — l'EMA
//               que la passe de résolution replie chaque frame ;
//   age       : frames sans dépôt — l'éviction des cellules mortes.
struct CacheEntry {
    tag: atomic<u32>,
    ar: atomic<u32>,
    ag: atomic<u32>,
    ab: atomic<u32>,
    an: atomic<u32>,
    packed_rg: u32,
    packed_bc: u32,
    age: u32,
}
@group(0) @binding(25) var<storage, read_write> radiance_cache: array<CacheEntry>;

// La GRILLE de lampes (voir accel::light_grid) : en-tête [origine x,
// origine z, 1/cellule (bits f32), dim], puis dim² paires (offset
// absolu, count), puis les index de lampes. dim = 0 : pas de grille,
// la liste identité (toutes les lampes) prend le relais.
@group(0) @binding(26) var<storage, read> light_grid: array<u32>;

// 2²⁰ cellules × 32 o = 32 Mo. Les cellules ACTIVES (traversées par des
// chemins d'une frame) se comptent en dizaines de milliers : la table
// est creuse, les collisions rares — et détectées par l'empreinte.
const CACHE_TABLE_SIZE: u32 = 1048576u;
const CACHE_CELL_SIZE: f32 = 0.5;
// La confiance minimale pour qu'une lecture TERMINE un chemin : en
// dessous, la cellule apprend encore et les chemins continuent de
// tracer (et de la nourrir).
const CACHE_MIN_CONFIDENCE: f32 = 32.0;
// La rugosité à partir de laquelle un sommet compte comme diffus pour
// le cache, quel que soit son Fresnel (voir trace_path).
const CACHE_ROUGH_MIN: f32 = 0.5;

// L'index et l'empreinte d'un point du monde. Deux mélanges différents
// des mêmes coordonnées de cellule ; l'empreinte est forcée non nulle
// (0 veut dire « vide »).
fn cache_slot(p: vec3f, n: vec3f) -> vec2u {
    let ci = vec3i(floor(p / CACHE_CELL_SIZE));
    // bitcast : la conversion u32(i32 négatif) n'est pas définie, les
    // bits eux-mêmes suffisent au hachage.
    let c = vec3u(bitcast<u32>(ci.x), bitcast<u32>(ci.y), bitcast<u32>(ci.z));
    // Le SEAU DE NORMALE (6 faces) entre dans le hachage : une cellule
    // à cheval sur un mur ne mélange plus ses deux côtés — sans ça, la
    // pièce noire boirait la lumière du dehors par ses propres murs.
    let an = abs(n);
    var axis = 0u;
    if an.y >= an.x && an.y >= an.z {
        axis = 1u;
    } else if an.z >= an.x {
        axis = 2u;
    }
    let bucket = axis * 2u + select(0u, 1u, n[axis] < 0.0);
    // Deux empreintes INDÉPENDANTES du même mélange à avalanche
    // complète (graines différentes) : la première version (xor de
    // produits, un seul tour) laissait ~1 % de fausses correspondances
    // — 2 419 pixels de plein soleil DANS la pièce noire, mesurés.
    let h = cache_mix(c, bucket, 0x9e3779b9u);
    let t = cache_mix(c, bucket, 0x85ebca6bu);
    return vec2u(h & (CACHE_TABLE_SIZE - 1u), max(t, 1u));
}

// Un hachage à avalanche complète (finalisateur de Murmur3, multiplic-
// ateurs de lowbias32) : chaque bit d'entrée retourne ~la moitié des
// bits de sortie — deux cellules voisines n'ont plus d'empreintes
// corrélées.
fn cache_mix(c: vec3u, bucket: u32, seed: u32) -> u32 {
    var x = c.x * 0x8da6b343u ^ c.y * 0xd8163841u ^ c.z * 0xcb1ab31fu ^ bucket * 0x91e10da5u ^ seed;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

// Déposer une radiance sortante dans la cellule du point p. La cellule
// se réclame par échange atomique sur l'empreinte : vide → à nous,
// même empreinte → cumul, autre empreinte → collision, on passe (une
// frame plus tard l'éviction aura peut-être libéré la place).
fn cache_deposit(p: vec3f, n: vec3f, v: vec3f) {
    let slot = cache_slot(p, n);
    // On ne dépose que si la cellule est VRAIMENT à nous : l'échange a
    // eu lieu, ou l'empreinte en place est déjà la nôtre. L'échange
    // « weak » peut échouer à tort (old_value = 0 sans avoir échangé) —
    // déposer quand même polluerait un slot sans empreinte, qu'une
    // autre cellule hériterait plus tard avec ses accumulateurs pleins.
    let claim = atomicCompareExchangeWeak(&radiance_cache[slot.x].tag, 0u, slot.y);
    if !claim.exchanged && claim.old_value != slot.y {
        return;
    }
    let q = clamp(v, vec3f(0.0), vec3f(4000.0)) * 1024.0;
    atomicAdd(&radiance_cache[slot.x].ar, u32(q.r));
    atomicAdd(&radiance_cache[slot.x].ag, u32(q.g));
    atomicAdd(&radiance_cache[slot.x].ab, u32(q.b));
    atomicAdd(&radiance_cache[slot.x].an, 1u);
}

// Lire la cellule du point p : la radiance résolue si la cellule est
// mûre, sinon w = 0 (le chemin continue à tracer).
fn cache_lookup(p: vec3f, n: vec3f) -> vec4f {
    let slot = cache_slot(p, n);
    if atomicLoad(&radiance_cache[slot.x].tag) != slot.y {
        return vec4f(0.0);
    }
    let rg = unpack2x16float(radiance_cache[slot.x].packed_rg);
    let bc = unpack2x16float(radiance_cache[slot.x].packed_bc);
    if bc.y < CACHE_MIN_CONFIDENCE {
        return vec4f(0.0);
    }
    return vec4f(rg.x, rg.y, bc.x, 1.0);
}

struct Triangle {
    v0: vec3f,
    _pad0: f32,
    v1: vec3f,
    // Couche du RELIEF (normal map) + 1 ; 0 = surface lisse. Logée dans
    // le rembourrage du vec3 qui précède — un vec3 coûte 16 octets de
    // toute façon, autant s'en servir.
    normal_tex: f32,
    v2: vec3f,
    // Couche de la carte de RUGOSITÉ + 1 ; 0 = `roughness` uniforme.
    rough_tex: f32,
    n0: vec3f,
    // 0 = diélectrique, 1 = MÉTAL : plus de couche diffuse, et un reflet
    // teinté par `albedo` — c'est ce qui distingue l'or du chrome.
    metallic: f32,
    n1: vec3f,
    // 1 = VERRE (transmission de Snell), `albedo` = teinte du verre.
    transmission: f32,
    n2: vec3f,
    // 1 = DÉCOUPE alpha : la texture de base perce la surface là où son
    // canal alpha passe sous ALPHA_CUTOFF (les mèches de poils sont des
    // cartons troués, pas des rubans de géométrie).
    alpha_mask: f32,
    albedo: vec3f,
    // F0 : part réfléchie en miroir sous incidence normale (Fresnel).
    reflectivity: f32,
    // Lumière émise (les lampes). Zéro = surface ordinaire.
    emission: vec3f,
    // Rugosité du reflet : 0 = poli, 1 = dépoli. Séparée de F0.
    roughness: f32,
    uv0: vec2f,
    uv1: vec2f,
    uv2: vec2f,
    // Couche du tableau de textures + 1 (0 = couleur unie `albedo`).
    textured: f32,
    // Couche émissive + 1 (0 = pas de glow). Les rayures qui brillent.
    emissive_tex: f32,
};
@group(0) @binding(3) var<storage, read> triangles: array<Triangle>;

struct BvhNode {
    aabb_min: vec3f,
    left_or_first: u32,
    aabb_max: vec3f,
    count: u32,
};
@group(0) @binding(4) var<storage, read> bvh: array<BvhNode>;

// L'accumulateur : rgb = somme des échantillons, a = leur nombre.
// En flottants 32 bits — 256 niveaux ne suffiraient pas pour moyenner
// des milliers d'images.
@group(0) @binding(5) var<storage, read_write> accum: array<vec4f>;

// Les sorties pour DLSS : la couleur AVANT tone mapping (linéaire HDR),
// la profondeur du premier impact, et les motion vectors (le déplacement
// écran de chaque pixel — zéro pour l'instant : caméra fixe).
@group(0) @binding(6) var out_hdr: texture_storage_2d<rgba16float, write>;
@group(0) @binding(7) var out_depth: texture_storage_2d<r32float, write>;
@group(0) @binding(8) var out_mv: texture_storage_2d<rg32float, write>;

// L'ordre de parcours du BVH : les feuilles pointent dans cette table,
// qui pointe dans le buffer de triangles — dont l'ordre, lui, est STABLE
// d'une frame à l'autre (nécessaire aux motion vectors).
@group(0) @binding(9) var<storage, read> tri_order: array<u32>;
// Les triangles de la frame PRÉCÉDENTE, même ordre : « où était ce point
// du maillage il y a une frame ? »
@group(0) @binding(10) var<storage, read> prev_triangles: array<Triangle>;

// Le G-buffer pour DLSS Ray Reconstruction : ce que le débruiteur doit
// savoir de la surface pour séparer le bruit du détail.
// normales (xyz) + rugosité (w) ; albedo diffus ; albedo spéculaire.
@group(0) @binding(11) var out_normal_rough: texture_storage_2d<rgba16float, write>;
@group(0) @binding(12) var out_diffuse: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(13) var out_specular: texture_storage_2d<rgba8unorm, write>;
// Les motion vectors de ce qui se REFLÈTE, distincts de ceux de la
// surface. Sans eux, un débruiteur temporel traîne les reflets : le cube
// d'or ne bouge pas — son motion vector est nul — donc DLSS croit le
// pixel stable, alors que ce qui s'y reflète, lui, danse.
@group(0) @binding(20) var out_spec_mv: texture_storage_2d<rg32float, write>;
// La BRUME du rayon caméra pour DLSS-RR (entrée « transparency
// overlay », § 3.4.10 du guide) : rgb = lumière renvoyée par la brume
// (déjà multipliée par l'opacité), a = opacité (1 − transmittance).
// DLSS la pose PAR-DESSUS les surfaces débruitées, sans la débruiter.
@group(0) @binding(27) var out_fog: texture_storage_2d<rgba16float, write>;
// Le CUMUL de la grille de brume (rgb = lumière renvoyée jusqu'à la
// tranche, a = transmittance), et son échantillonneur linéaire.
@group(0) @binding(28) var fog_grid_tex: texture_3d<f32>;
@group(0) @binding(29) var fog_grid_sampler: sampler;

// Les lampes rectangulaires, pour l'échantillonnage direct des sources.
struct QuadLight {
    corner: vec3f,
    // L'aire du panneau, précalculée côté CPU (lue N fois par rebond).
    area: f32,
    edge1: vec3f,
    // La PORTÉE (calculée de l'intensité côté CPU) : la fenêtre de
    // sélection s'annule au-delà — voir light_window.
    range: f32,
    edge2: vec3f,
    _p2: f32,
    emission: vec3f,
    _p3: f32,
};
@group(0) @binding(14) var<storage, read> lights: array<QuadLight>;

// Les positions SEULES des triangles : le buffer « chaud » de la
// traversée. Un test d'intersection n'a besoin que de 48 octets — pas
// des 144 du triangle complet (normales, albedo, émission…), qu'on ne
// lit qu'UNE fois, à l'impact retenu.
struct TrianglePos {
    v0: vec3f,
    v1: vec3f,
    v2: vec3f,
};
@group(0) @binding(15) var<storage, read> tri_pos: array<TrianglePos>;

// Le tableau de textures de la scène (base color ET émissives, une image
// par couche) et son échantillonneur. Chaque triangle annonce ses couches.
@group(0) @binding(16) var base_tex: texture_2d_array<f32>;
@group(0) @binding(17) var base_sampler: sampler;
// LES MÊMES octets, lus en linéaire : relief et rugosité ne sont pas des
// couleurs, les passer par le décodeur gamma tordrait le résultat.
@group(0) @binding(19) var data_tex: texture_2d_array<f32>;

// L'albédo directionnel du lobe GGX (table de Kulla-Conty, voir ggx.rs) :
// E(μ, rugosité) = ce que le lobe mono-rebond renvoie. R32Float non
// filtrable — l'interpolation bilinéaire est faite à la main.
@group(0) @binding(21) var energy_lut: texture_2d<f32>;

// Le ciel, en projection équirectangulaire : x = longitude, y = latitude.
@group(0) @binding(22) var sky_tex: texture_2d<f32>;

// La structure d'accélération MATÉRIELLE : le BVH du pilote, traversé par
// les cœurs RT de la carte. Même question, même réponse que notre BVH
// maison — en silicium.
@group(0) @binding(18) var acc_struct: acceleration_structure;

// Drapeaux DXR des rayons.
const RAY_FLAG_FORCE_OPAQUE: u32 = 0x1u;
const RAY_FLAG_TERMINATE_ON_FIRST_HIT: u32 = 0x4u;

// ---------------------------------------------------------------- scène --

const SHADOW_BIAS: f32 = 4e-3;

// Distance minimale d'un impact le long d'un rayon. QUASI nulle, et
// c'est voulu : l'auto-intersection est déjà écartée par SHADOW_BIAS
// (l'origine est posée à 4 mm de sa surface, et la NEE vérifie que la
// direction s'en éloigne). Un t_min « de confort » à 1e-3 creusait une
// ZONE MORTE d'un millimètre : au coin de deux murs, tout rayon qui
// croisait le mur voisin dans ce millimètre passait À TRAVERS — la
// pièce noire dessinait ses propres arêtes en pointillés de lumière.
// Et il n'y a RIEN à protéger : l'origine n'est jamais posée sur une
// surface (toujours à 4 mm), et la NEE vérifie que sa direction quitte
// la sienne. Zéro strict — chaque réduction (1e-3 → 1e-4 → 1e-5 → 0)
// a divisé les fuites d'autant : 458 → 39 → 4 → 0 pixels.
const RAY_T_MIN: f32 = 0.0;
// L'énergie du soleil (radiance × angle solide, prête à multiplier par
// cos θ). Réglée à l'œil — le four blanc ne teste pas le soleil, il est
// éteint dans ce mode.
const SUN_ENERGY: vec3f = vec3f(1.9, 1.72, 1.42);
// La couleur MOYENNE (linéaire) de la carte du sol : ce que la prairie
// devient au-delà du fondu de distance. Sans mipmaps, chaque pixel
// lointain lisait un texel incohérent de la carte répétée tous les
// 2,5 m — le cache texture s'effondrait (mesuré ×13 sur le noyau).
// Les vrais mipmaps restent le remède définitif.
const GROUND_FAR_COLOR: vec3f = vec3f(0.038, 0.031, 0.003);
// La même moyenne pour la TERRE (dirt_ground) : le fondu de distance
// mélange les deux moyennes au masque — toujours zéro lecture au loin.
const DIRT_FAR_COLOR: vec3f = vec3f(0.251, 0.173, 0.107);
// Rayon angulaire (élargi) du disque solaire : c'est LUI qui fait les
// ombres douces — plus la lampe est grosse, plus la pénombre est large.
const SUN_ANGULAR_RADIUS: f32 = 0.06;
const SUN_ANGULAR_RADIUS_HOUR: f32 = 0.006;

// Intensité des textures émissives (les rayures des personnages). Le
// glTF ne donne qu'une couleur [0,1] — l'intensité est un choix de scène.
const EMISSIVE_BOOST: f32 = 1.5;

// La couche de texture d'un triangle, depuis son numéro STOCKÉ EN FLOTTANT
// (couche + 1, 0 = aucune). `round` avant la soustraction, jamais
// `u32(x - 0.5)` : cette écriture-là décale d'une couche entière — un
// alien qui se réveille avec l'armure dorée de la chèvre. Le flottant
// vaut exactement 1.0, 2.0… mais on ne parie pas là-dessus.
fn tex_layer(slot: f32) -> u32 {
    return u32(max(round(slot), 1.0)) - 1u;
}

// Le RELIEF (normal mapping) : la texture stocke, en chaque point, la
// direction de la surface — non pas dans le monde, mais dans le repère
// de la TEXTURE (« tangent space »). Il faut donc fabriquer ce repère :
// deux axes couchés sur le triangle, alignés sur les axes U et V de la
// texture, plus la normale géométrique. On y transporte la normale lue,
// et une brique plate se met à accrocher la lumière comme une vraie.
//
// La tangente se déduit des UV : on cherche la combinaison des arêtes du
// triangle qui fait avancer U sans faire bouger V.
// Le NIVEAU DE MIP d'un impact : l'empreinte du pixel à cette distance
// (angle du pixel × t, élargie en incidence rasante), convertie en
// texels par la densité UV du triangle. Sans lui, chaque lecture
// lointaine piochait un point incohérent de la carte pleine — le
// speckle scintillant du sol et des murs, et le cache texture froid
// (×13 mesuré à l'époque du fondu de distance).
fn mip_level(tri: Triangle, t: f32, cos_i: f32) -> f32 {
    let density = max(
        length(tri.uv1 - tri.uv0) / max(length(tri.v1 - tri.v0), 1e-4),
        length(tri.uv2 - tri.uv0) / max(length(tri.v2 - tri.v0), 1e-4),
    );
    // En rasante l'empreinte s'allonge dans UNE direction (1/cos) mais
    // garde sa largeur dans l'autre : le filtrage isotrope doit trancher.
    // 1/cos (le grand axe) noyait les surfaces vues de biais — le flanc
    // du tronc, le mur en oblique — jusqu'à +2,3 mips de flou. La
    // moyenne géométrique des deux axes (1/√cos) partage l'écart ;
    // l'accumulation temporelle absorbe l'aliasing résiduel du grand axe.
    let footprint = t * 2.0 * u.half_h / f32(u.size.y) / max(sqrt(cos_i), 0.2);
    let texels = footprint * density * f32(textureDimensions(base_tex).x);
    return clamp(log2(max(texels, 1.0)) + u.mip_bias, 0.0, 5.0);
}

fn apply_normal_map(tri: Triangle, n: vec3f, uv: vec2f, map: f32, mip: f32) -> vec3f {
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let d1 = tri.uv1 - tri.uv0;
    let d2 = tri.uv2 - tri.uv0;
    let det = d1.x * d2.y - d2.x * d1.y;
    if abs(det) < 1e-12 {
        return n; // UV dégénérés : pas de repère, pas de relief
    }
    var t = (e1 * d2.y - e2 * d1.y) / det;
    // Gram-Schmidt : la tangente doit être perpendiculaire à la normale.
    t = normalize(t - n * dot(n, t));
    let b = cross(n, t);

    let layer = tex_layer(map);
    // La carte encode [-1,1] dans [0,1] : on déplie. Ces cartes ne
    // s'écartent du plat que sur les JOINTS — coucher davantage les deux
    // axes tangents creuse le relief sans toucher la géométrie.
    let m = textureSampleLevel(data_tex, base_sampler, uv, layer, mip).xyz * 2.0 - 1.0;
    return normalize(t * m.x + b * m.y + n * m.z);
}

// ---- le masque HERBE/TERRE du sol ---------------------------------
// Un bruit de valeur 2D sur la position MONDE — déterministe (le même
// PCG que partout), continu, PAR PIXEL : les plaques de terre ont des
// bords fondus, jamais les carrés d'une couleur posée par face.
fn gnoise_hash(p: vec2i) -> f32 {
    var state = bitcast<u32>(p.x) * 0x9E3779B9u
        ^ bitcast<u32>(p.y) * 0x85EBCA6Bu ^ 0xB5297A4Du;
    state = state * 747796405u + 2891336453u;
    let word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return f32((word >> 22u) ^ word) * (1.0 / 4294967296.0);
}

fn gnoise(p: vec2f) -> f32 {
    let pf = floor(p);
    let pi = vec2i(pf);
    let f = p - pf;
    let sm = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
    let a = gnoise_hash(pi);
    let b = gnoise_hash(pi + vec2i(1, 0));
    let c = gnoise_hash(pi + vec2i(0, 1));
    let d = gnoise_hash(pi + vec2i(1, 1));
    return a + (b - a) * sm.x + (c - a) * sm.y + (a - b - c + d) * sm.x * sm.y;
}

// 0 = herbe, 1 = terre. De GRANDES plaques (~40 m) aux bords fondus
// sur plusieurs mètres — l'ancien réglage (plaques de 10 m, seuil sur
// 10 % du bruit) tachetait le terrain (retour d'Anthony, 2026-08-23) ;
// ces deux matières se marient bien, les transitions larges leur vont.
fn ground_mask(wp: vec2f) -> f32 {
    let n = 0.7 * gnoise(wp * 0.026) + 0.3 * gnoise(wp * 0.11);
    return smoothstep(0.45, 0.75, n);
}

fn light_dir() -> vec3f {
    // Le soleil réglé par l'heure (Gap) ; sinon l'historique — les
    // références des tests vivent dessous.
    if u.sun_x != 0.0 || u.sun_y != 0.0 || u.sun_z != 0.0 {
        return normalize(vec3f(u.sun_x, u.sun_y, u.sun_z));
    }
    return normalize(vec3f(-0.45, -1.0, -0.25));
}

// L'éclairement du soleil, TEINTÉ par sa hauteur : un soleil bas
// traverse plus d'air, il rougit (le bleu se diffuse en route). Au-
// dessus de ~30°, la teinte vaut exactement 1 (le soleil historique, à
// 62°, n'en voit rien).
fn sun_energy() -> vec3f {
    let el = -light_dir().y;
    let k = smoothstep(0.02, 0.5, el);
    return SUN_ENERGY * mix(vec3f(1.0, 0.55, 0.28), vec3f(1.0), k);
}

fn sky_radiance(rd: vec3f) -> vec3f {
    if u.furnace == 3u {
        return vec3f(0.0); // le four NOIR : aucune source, nulle part
    }
    if u.furnace != 0u {
        return vec3f(1.0); // le four : un blanc uniforme, partout
    }
    if u.sky_textured == 1u {
        // Direction → longitude/latitude → coordonnées de l'image.
        // (atan2 pour le tour d'horizon, acos pour la hauteur.)
        let uu = 0.5 + atan2(rd.x, -rd.z) / 6.2831853;
        let vv = clamp(acos(clamp(rd.y, -1.0, 1.0)) / 3.14159265, 0.001, 0.999);
        // L'image est 8 bits [0,1] : sa radiance réelle est un choix de
        // SCÈNE, porté par l'uniform (1.2 = jour, 0.05 = nuit).
        return u.sky_intensity
            * textureSampleLevel(sky_tex, base_sampler, vec2f(uu, vv), 0.0).rgb;
    }
    // Le ciel PROCÉDURAL de plein jour : zénith bleu, horizon laiteux,
    // voile gris-bleu sous l'horizon (la terre lointaine dans la brume).
    // C'est l'ambiance « pleine journée » — l'image équirectangulaire,
    // elle, porte le crépuscule (sky_textured).
    let t = clamp(rd.y, -1.0, 1.0);
    let zenith = vec3f(0.30, 0.50, 0.88);
    let horizon = vec3f(0.80, 0.87, 0.97);
    let ground = vec3f(0.40, 0.42, 0.46);
    if t >= 0.0 {
        return u.sky_intensity * mix(horizon, zenith, pow(t, 0.55));
    }
    return u.sky_intensity * mix(horizon, ground, clamp(-t * 3.0, 0.0, 1.0));
}

// ---------------------------------------------------------------- brume ----

// La BRUME (étape 1) : une brume de HAUTEUR, analytique. Sa densité
// décroît en exponentielle au-dessus d'une altitude de base —
// ρ(y) = fog_density · exp(−(y − fog_base) / fog_height) — : épaisse au
// fond de la cuvette, elle s'efface sur les crêtes. Le long d'un rayon
// l'épaisseur optique s'intègre exactement, sans marche.
//
// Ce que la brume RENVOIE vers l'œil (diffusion simple, sans ombres —
// les rayons de soleil viendront avec la grille de l'étape 2) : le ciel
// de l'horizon dans cette direction (la brume se fond dans l'horizon),
// et le soleil, filtré par une fonction de phase avant (Henyey-
// Greenstein) — la brume s'illumine du côté du soleil.
//
// fog_density = 0 : aucune brume, et rien ne change au bit près (la
// démo et ses références n'en ont pas).

// L'épaisseur optique d'une couche de densité d0·exp(−(y − base)/h) le
// long de ro + s·rd, s ∈ [0, t] — intégrée exactement.
fn layer_depth(ro: vec3f, rd: vec3f, t: f32, d0: f32, base: f32, h: f32) -> f32 {
    let hh = max(h, 1.0);
    let d = d0 * exp(clamp(-(ro.y - base) / hh, -60.0, 60.0));
    let tt = min(t, 2e5);
    let k = rd.y / hh;
    if abs(k * tt) < 1e-4 {
        return d * tt;
    }
    return d * (1.0 - exp(clamp(-k * tt, -60.0, 60.0))) / k;
}

// La BRUME de hauteur seule (compat : l'épaisseur que la grille ne voit
// pas au-delà de son bout).
fn fog_optical_depth(ro: vec3f, rd: vec3f, t: f32) -> f32 {
    return layer_depth(ro, rd, t, u.fog_density, u.fog_base, u.fog_height);
}

// Les coefficients de Rayleigh de l'air au niveau de la mer (1/m) : le
// bleu se diffuse ~6× plus que le rouge — le ciel bleu, les crêtes
// lointaines bleutées.
const RAYLEIGH_RGB: vec3f = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
// Les hauteurs d'échelle (m) : les aérosols restent bas, les molécules
// montent haut.
const AIR_SCALE: f32 = 1200.0;
const RAYLEIGH_SCALE: f32 = 8000.0;

// La phase de Henyey-Greenstein (normalisée sur la sphère).
fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let d = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (12.566371 * pow(max(d, 1e-4), 1.5));
}

// La phase de Rayleigh (molécules).
fn rayleigh_phase(cos_t: f32) -> f32 {
    return 0.0596831 * (1.0 + cos_t * cos_t);
}

// ------------------------------------------- le soleil dans l'air, net ----
//
// La grille de brume découpe l'écran en cases de ~14 pixels : une lame de
// lumière de 45 cm y devient une traînée floue. Sur les MARCH_FAR premiers
// mètres, on calcule donc le SOLEIL renvoyé par l'air pixel par pixel :
// NEAR_STEPS points le long du rayon caméra (décalés au hasard, DLSS lisse
// le grain), un rayon d'ombre vers le soleil pour chacun. La grille garde
// le reste (le ciel, l'extinction, le soleil au-delà).
const MARCH_FAR: f32 = 30.0;
const NEAR_STEPS: u32 = 16u;

fn fog_hash3(p: vec3i) -> f32 {
    var h = u32(p.x) * 0x8da6b343u ^ u32(p.y) * 0xd8163841u ^ u32(p.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return f32(h) * (1.0 / 4294967296.0);
}

fn fog_vnoise3(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let t = fract(p);
    let s = t * t * (3.0 - 2.0 * t);
    let a = mix(fog_hash3(i), fog_hash3(i + vec3i(1, 0, 0)), s.x);
    let b = mix(fog_hash3(i + vec3i(0, 1, 0)), fog_hash3(i + vec3i(1, 1, 0)), s.x);
    let c = mix(fog_hash3(i + vec3i(0, 0, 1)), fog_hash3(i + vec3i(1, 0, 1)), s.x);
    let d = mix(fog_hash3(i + vec3i(0, 1, 1)), fog_hash3(i + vec3i(1, 1, 1)), s.x);
    return mix(mix(a, b, s.y), mix(c, d, s.y), s.z);
}

// La densité de la brume en un point — la jumelle de density_at
// (fog.wgsl) : mêmes bancs, même vent.
fn fog_density_at(p: vec3f) -> f32 {
    if u.fog_density <= 0.0 {
        return 0.0;
    }
    let w = u.fog_wind * u.time;
    var n = 0.55 * fog_vnoise3((p - w) * 0.012);
    n += 0.30 * fog_vnoise3((p - w * 1.4 + vec3f(31.0, 7.0, 13.0)) * 0.031);
    n += 0.15 * fog_vnoise3((p - w * 2.1 + vec3f(5.0, 17.0, 41.0)) * 0.083);
    let h = max(u.fog_height, 1.0);
    let layer = u.fog_density * exp(clamp(-(p.y - u.fog_base) / h, -60.0, 60.0));
    let b = smoothstep(0.32, 0.72, n);
    return layer * mix(1.0, 0.12 + 2.4 * b, u.fog_patchiness);
}

// Le cumul de la grille à la profondeur d, le long du rayon du pixel :
// rgb = lumière renvoyée de 0 à d, a = transmittance de 0 à d.
fn fog_grid_at(gid: vec3u, d: f32) -> vec4f {
    let dims = vec3f(textureDimensions(fog_grid_tex));
    let sl = dims.z * log(max(d, u.fog_grid_near) / u.fog_grid_near)
        / log(u.fog_grid_far / u.fog_grid_near);
    let uvw = vec3f(
        (f32(gid.x) + 0.5) / f32(u.size.x),
        (f32(gid.y) + 0.5) / f32(u.size.y),
        clamp((sl - 0.5) / dims.z, 0.0, 1.0),
    );
    return textureSampleLevel(fog_grid_tex, fog_grid_sampler, uvw, 0.0);
}

// Le soleil renvoyé vers l'œil par l'air, la brume et la poussière entre
// 0 et min(t, MARCH_FAR), atténué jusqu'à chaque point.
fn near_sun(gid: vec3u, rd: vec3f, t: f32, state: ptr<function, u32>) -> vec3f {
    // (u.probe bit 20 : la marche coupée, pour l'A/B de son coût.)
    if u.fog_grid != 1u || u.sun_enabled != 1u || u.furnace != 0u || (u.probe & 1048576u) != 0u {
        return vec3f(0.0);
    }
    let tf = min(t, MARCH_FAR);
    let dt = tf / f32(NEAR_STEPS);
    let cos_t = dot(rd, -light_dir());
    let pf = 0.9 * hg_phase(cos_t, u.fog_g);
    let pa = 0.9 * hg_phase(cos_t, u.air_g);
    let pd = 0.9 * hg_phase(cos_t, u.dust_g);
    let pr = RAYLEIGH_RGB * rayleigh_phase(cos_t);
    let j = rand(state);
    var acc = vec3f(0.0);
    for (var k = 0u; k < NEAR_STEPS; k++) {
        let s = (f32(k) + j) * dt;
        let p = u.eye + rd * s;
        let air = u.air_density * exp(clamp(-(p.y - u.fog_base) / AIR_SCALE, -60.0, 60.0));
        let ray = u.rayleigh * exp(clamp(-(p.y - u.fog_base) / RAYLEIGH_SCALE, -60.0, 60.0));
        var dust = 0.0;
        if u.dust_density > 0.0 && all(p >= u.dust_min) && all(p <= u.dust_max) {
            dust = u.dust_density;
        }
        let sc = vec3f(fog_density_at(p) * pf + air * pa + dust * pd) + ray * pr;
        if max(sc.x, max(sc.y, sc.z)) <= 1e-9 {
            continue;
        }
        if occluded_within(p, sample_sun_dir(state), 4000.0) {
            continue;
        }
        acc += fog_grid_at(gid, s).a * sc * dt;
    }
    return sun_energy() * 3.14159265 * acc;
}

// La lumière du CIEL que reçoit l'air dans cette direction.
fn fog_sky(rd: vec3f) -> vec3f {
    if u.sky_textured == 1u {
        // Le ciel en IMAGE (la nuit, le couchant) porte des nuages et des
        // silhouettes près de l'horizon : le lire dans la direction du
        // rayon striait la brume de colonnes (capture de nuit,
        // 2026-12-02). On prend sa MOYENNE sur huit directions à 20° de
        // hauteur — une brume d'une seule teinte.
        var c = vec3f(0.0);
        for (var k = 0u; k < 8u; k++) {
            let a = f32(k) * 0.785398;
            c += sky_radiance(normalize(vec3f(cos(a), 0.36, sin(a))));
        }
        return c * 0.125;
    }
    let flat = normalize(vec3f(rd.x, 0.12, rd.z) + vec3f(0.0, 1e-4, 0.0));
    return sky_radiance(flat);
}

// Le segment ro → ro + t·rd à travers l'air et la brume : (lumière
// renvoyée, transmittance). t = 1e30 : un rayon qui part au ciel.
//
// Trois couches, chacune intégrée exactement : la BRUME de hauteur, les
// AÉROSOLS (partout, diffusion vers l'avant : l'air s'allume autour du
// soleil) et les MOLÉCULES (Rayleigh, bleues). Sans ombres ici — c'est
// la grille volumétrique qui les porte, près de l'œil ; ceci couvre le
// lointain et les reflets. (Transmittance grise : la moyenne de
// Rayleigh ; la teinte bleue vient de ce que l'air renvoie.)
struct FogSeg {
    inscatter: vec3f,
    transmittance: f32,
};

fn fog_segment(ro: vec3f, rd: vec3f, t: f32) -> FogSeg {
    var f: FogSeg;
    f.inscatter = vec3f(0.0);
    f.transmittance = 1.0;
    if (u.fog_density <= 0.0 && u.air_density <= 0.0 && u.rayleigh <= 0.0) || u.furnace != 0u {
        return f;
    }
    let tau_f = layer_depth(ro, rd, t, u.fog_density, u.fog_base, u.fog_height);
    let tau_a = layer_depth(ro, rd, t, u.air_density, u.fog_base, AIR_SCALE);
    let tau_r = RAYLEIGH_RGB * layer_depth(ro, rd, t, u.rayleigh, u.fog_base, RAYLEIGH_SCALE);
    let tau = tau_f + tau_a + (tau_r.x + tau_r.y + tau_r.z) / 3.0;
    if tau <= 1e-9 {
        return f;
    }
    let tr = exp(-tau);
    // Ce que chaque couche renvoie, pondéré par sa part d'épaisseur :
    // le ciel (albédo 0,9 pour brume et aérosols), et le soleil filtré
    // par la phase de chacune.
    var c = fog_sky(rd) * (0.9 * (tau_f + tau_a) + tau_r);
    if u.sun_enabled == 1u {
        let cos_t = dot(rd, -light_dir());
        c += sun_energy() * 3.14159265 * (
            tau_f * 0.9 * hg_phase(cos_t, u.fog_g)
                + tau_a * 0.9 * hg_phase(cos_t, u.air_g)
                + tau_r * rayleigh_phase(cos_t)
        );
    }
    f.transmittance = tr;
    f.inscatter = c / tau * (1.0 - tr);
    return f;
}

// ------------------------------------------------------------- hasard ----

// PCG : un générateur de pseudo-hasard minuscule et de bonne qualité.
// L'état avance à chaque tirage ; la graine initiale dépend du pixel et
// du numéro d'image → chaque pixel a sa séquence, reproductible.
fn pcg_next(state: ptr<function, u32>) -> u32 {
    *state = *state * 747796405u + 2891336453u;
    let word = ((*state >> ((*state >> 28u) + 4u)) ^ *state) * 277803737u;
    return (word >> 22u) ^ word;
}

fn rand(state: ptr<function, u32>) -> f32 {
    return f32(pcg_next(state)) * (1.0 / 4294967296.0);
}

// Un repère orthonormé autour de `n`, pour orienter les tirages.
fn make_tangent(n: vec3f) -> vec3f {
    if abs(n.y) < 0.99 {
        return normalize(cross(n, vec3f(0.0, 1.0, 0.0)));
    }
    return normalize(cross(n, vec3f(1.0, 0.0, 0.0)));
}

// Tirage « cosinus » sur l'hémisphère au-dessus de `n` : les directions
// proches de la normale sortent plus souvent — exactement dans la
// proportion où elles comptent (loi de Lambert). Grâce à ça, l'estimateur
// se réduit à `throughput *= albedo`, sans facteurs correctifs.
fn cosine_hemisphere(n: vec3f, state: ptr<function, u32>) -> vec3f {
    let u1 = rand(state);
    let u2 = rand(state);
    let r = sqrt(u1);
    let phi = 6.2831853 * u2;
    let t = make_tangent(n);
    let b = cross(n, t);
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

// Un vecteur unitaire uniforme sur la sphère (pour dépolir les reflets).
fn random_unit(state: ptr<function, u32>) -> vec3f {
    let z = 1.0 - 2.0 * rand(state);
    let r = sqrt(max(0.0, 1.0 - z * z));
    let phi = 6.2831853 * rand(state);
    return vec3f(r * cos(phi), r * sin(phi), z);
}

// ------------------------------------------------------- GGX -----------
//
// Le modèle standard de l'industrie pour les surfaces brillantes. L'idée :
// une surface rugueuse est un champ de micro-miroirs. Trois termes en
// découlent — la DISTRIBUTION de leurs orientations (D), leur MASQUAGE
// mutuel (G, les creux se cachent entre eux) et le FRESNEL (F, la part
// réfléchie selon l'angle).
//
// Ce qu'on ne fait PAS ici : tirer une direction au hasard puis évaluer
// D·G·F. On tire directement dans le lobe, avec la probabilité exacte qui
// va avec (échantillonnage par importance des normales VISIBLES, Heitz
// 2018). Deux bénéfices : l'estimateur se réduit à `G2/G1`, et surtout
// chaque échantillon compte — c'est là que se gagne le bruit.

// Le Fresnel de Schlick : la part réfléchie MONTE en incidence rasante
// (une table vernie devient miroir quand on la regarde de loin).
//
// Avec le garde-fou de Karis (F90 = saturate(50·F0)) : Schlick brut donne
// un voile rasant même à F0 = 0 — or F0 = 0 signifie « pas d'interface »,
// donc pas de reflet DU TOUT. Sans ce terme, nos murs mats (F0 = 0)
// gagnaient une pellicule brillante fantôme, invisible tant qu'elle
// vivait dans des fireflies écrêtées… et révélée le jour où le MIS s'est
// mis à l'échantillonner proprement.
fn fresnel_schlick(f0: vec3f, cos_theta: f32) -> vec3f {
    let f90 = clamp(f0 * 50.0, vec3f(0.0), vec3f(1.0));
    return f0 + (f90 - f0) * pow(clamp(1.0 - cos_theta, 0.0, 1.0), 5.0);
}

fn luminance(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

// Le terme Lambda de Smith : « combien cette direction est-elle masquée
// par le relief de la micro-surface ». En espace tangent (z = normale).
fn smith_lambda(v: vec3f, alpha: f32) -> f32 {
    let cos2 = v.z * v.z;
    let sin2 = max(1.0 - cos2, 0.0);
    let tan2 = sin2 / max(cos2, 1e-8);
    return 0.5 * (-1.0 + sqrt(1.0 + alpha * alpha * tan2));
}

// La distribution GGX : la densité de micro-facettes orientées selon `h`.
fn ggx_d(h_z: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = h_z * h_z * (a2 - 1.0) + 1.0;
    return a2 / max(3.14159265 * d * d, 1e-8);
}

// La pdf (en angle solide) d'une direction sortie de l'échantillonnage
// VNDF. Le tirage l'annule dans son propre estimateur — mais le MIS a
// besoin de l'ÉVALUER pour une direction venue d'ailleurs (une lampe) :
// « quelle chance ce lobe avait-il de produire cette direction ? »
fn ggx_vndf_pdf(vl: vec3f, ll: vec3f, alpha: f32) -> f32 {
    let hl = normalize(vl + ll);
    if hl.z <= 0.0 || vl.z <= 0.0 {
        return 0.0;
    }
    let g1 = 1.0 / (1.0 + smith_lambda(vl, alpha));
    return g1 * ggx_d(hl.z, alpha) / (4.0 * max(vl.z, 1e-6));
}

// E(μ, rugosité) : lecture bilinéaire manuelle de la table (les texels
// sont aux centres, comme à la génération).
fn ggx_energy(mu: f32, rough: f32) -> f32 {
    let n = f32(textureDimensions(energy_lut).x) - 1.0;
    // Axe horizontal en √μ (voir ggx.rs) : la moitié des texels sous
    // μ = 0,25 — là où E se courbe et où une esplanade vue au ras du sol
    // échantillonne. En axe μ linéaire, la corde bilinéaire sous-estimait
    // E au rasant et le four spéculaire INVENTAIT 3,6 % d'énergie.
    // Texels de bord à bord (0 et 1 exacts), pas de demi-décalage : le
    // clamp du bord coûtait 4,4 % à μ = 1 sur les surfaces très rugueuses.
    let fx = sqrt(clamp(mu, 0.0, 1.0)) * n;
    let fy = clamp(rough, 0.0, 1.0) * n;
    let x0 = clamp(i32(floor(fx)), 0, i32(n) - 1);
    let y0 = clamp(i32(floor(fy)), 0, i32(n) - 1);
    let x1 = min(x0 + 1, i32(n) - 1);
    let y1 = min(y0 + 1, i32(n) - 1);
    let tx = clamp(fx - f32(x0), 0.0, 1.0);
    let ty = clamp(fy - f32(y0), 0.0, 1.0);
    let a = textureLoad(energy_lut, vec2i(x0, y0), 0).r;
    let b = textureLoad(energy_lut, vec2i(x1, y0), 0).r;
    let c = textureLoad(energy_lut, vec2i(x0, y1), 0).r;
    let d = textureLoad(energy_lut, vec2i(x1, y1), 0).r;
    return mix(mix(a, b, tx), mix(c, d, tx), ty);
}

// La compensation de multi-diffusion (Turquin 2019) : le lobe simple ne
// renvoie que E — le reste ricoche de facette en facette et finit par
// sortir aussi, en payant ≈ F à chaque rebond interne. D'où le facteur
// 1 + F·(1/E − 1) : à F = 1 il vaut exactement 1/E (le four spéculaire
// remonte à 1), à F faible il s'éteint avec la couche.
fn ms_compensation(f: vec3f, mu: f32, rough: f32) -> vec3f {
    let e = max(ggx_energy(mu, rough), 0.05);
    return vec3f(1.0) + f * (1.0 / e - 1.0);
}

// Tire une micro-normale VISIBLE depuis la direction `ve` (Heitz 2018).
// Échantillonner les normales visibles plutôt que toutes évite de tirer
// des micro-facettes tournées à l'opposé, qui seraient rejetées.
fn sample_ggx_vndf(ve: vec3f, alpha: f32, u1: f32, u2: f32) -> vec3f {
    // 1. La surface étirée devient une sphère : le problème se simplifie.
    let vh = normalize(vec3f(alpha * ve.x, alpha * ve.y, ve.z));
    // 2. Un repère autour de cette direction.
    let lensq = vh.x * vh.x + vh.y * vh.y;
    var t1 = vec3f(1.0, 0.0, 0.0);
    if lensq > 1e-12 {
        t1 = vec3f(-vh.y, vh.x, 0.0) * inverseSqrt(lensq);
    }
    let t2 = cross(vh, t1);
    // 3. Un point du disque, resserré vers le haut selon l'inclinaison.
    let r = sqrt(u1);
    let phi = 6.2831853 * u2;
    let p1 = r * cos(phi);
    var p2 = r * sin(phi);
    let s = 0.5 * (1.0 + vh.z);
    p2 = (1.0 - s) * sqrt(max(0.0, 1.0 - p1 * p1)) + s * p2;
    // 4. Relevé sur l'hémisphère, puis retour à la surface d'origine.
    let nh = p1 * t1 + p2 * t2 + sqrt(max(0.0, 1.0 - p1 * p1 - p2 * p2)) * vh;
    return normalize(vec3f(alpha * nh.x, alpha * nh.y, max(1e-6, nh.z)));
}

// ------------------------------------- sélection pondérée des lampes ----
//
// Avec un tirage UNIFORME, le bruit croît linéairement avec le nombre de
// lampes : chaque rebond n'a qu'une chance sur N de viser celle qui
// compte, et la division par 1/N gonfle d'autant l'échantillon quand il
// tombe juste. On tire donc chaque lampe proportionnellement à sa
// contribution ESTIMÉE depuis le point : puissance × aire / distance².
// L'estimation ignore l'occlusion et l'orientation — elle n'a pas besoin
// d'être juste, seulement d'être la MÊME partout (l'estimateur divise
// par elle : toute estimation strictement positive reste sans biais).

// Le poids de sélection de la lampe `i` vue du point `p`.
// Le nombre de candidats RIS au premier impact (voir la lumière directe
// dans trace_path) : chacun coûte une évaluation de BRDF mais AUCUN
// rayon — seul le survivant du réservoir paie son rayon d'ombre.
// Le nombre lui-même est un réglage : u.ris_candidates (6 par défaut).

// La fenêtre de PORTÉE d'une lampe : au-delà, sélection ET cible
// tombent à zéro en dégradé. Là où plus AUCUNE lampe ne porte (la
// forêt, la montagne), le point n'échantillonne plus rien — et le
// village aux ~200 lampes cesse de peser sur chaque pixel du monde.
// Le peu d'énergie tronquée : les lanternes à GÉOMÉTRIE la récupèrent
// par les rayons BRDF (le MIS rend le poids 1 quand sel_w s'annule) ;
// seuls les panneaux sans matière du Bistro la perdent — la portée est
// calée là où leur contribution devient invisible.
fn light_window(d2: f32, range: f32) -> f32 {
    let r2 = range * range;
    return 1.0 - smoothstep(0.64 * r2, r2, d2);
}

fn light_weight(p: vec3f, i: u32) -> f32 {
    let l = lights[i];
    let center = l.corner + 0.5 * (l.edge1 + l.edge2);
    let d2 = max(dot(center - p, center - p), 1e-2);
    return luminance(l.emission) * l.area / d2 * light_window(d2, l.range);
}

// La LISTE LOCALE des lampes à portée de p : (offset dans light_grid,
// nombre). La liste d'une cellule est CONSERVATRICE — toute lampe de
// poids non nul y figure, les sommes et les pdf ne changent pas d'un
// bit ; seule la boucle raccourcit (vide dans la nature, quelques
// dizaines au village au lieu des ~200 résidentes).
fn light_list(p: vec3f) -> vec2u {
    let dim = light_grid[3];
    if dim == 0u {
        return vec2u(0xFFFFFFFFu, u.light_count); // liste identité
    }
    let inv = bitcast<f32>(light_grid[2]);
    let cx = i32(floor((p.x - bitcast<f32>(light_grid[0])) * inv));
    let cz = i32(floor((p.z - bitcast<f32>(light_grid[1])) * inv));
    if cx < 0 || cz < 0 || cx >= i32(dim) || cz >= i32(dim) {
        return vec2u(0u, 0u); // hors de la boîte : aucune lampe ne porte
    }
    let base = 4u + 2u * (u32(cz) * dim + u32(cx));
    return vec2u(light_grid[base], light_grid[base + 1u]);
}

// L'index GLOBAL de la k-ième lampe de la liste.
fn light_at(l: vec2u, k: u32) -> u32 {
    if l.x == 0xFFFFFFFFu {
        return k;
    }
    return light_grid[l.x + k];
}

// La somme des poids — le dénominateur de la probabilité de sélection.
fn light_total_weight(p: vec3f) -> f32 {
    let l = light_list(p);
    var total = 0.0;
    for (var k = 0u; k < l.y; k++) {
        total += light_weight(p, light_at(l, k));
    }
    return total;
}

// Au-delà de ce nombre de lampes dans la liste locale, la sélection ne
// PARCOURT plus la liste : deux passes sur ~270 ampoules à chaque impact
// (somme des poids, puis marche de CDF) faisaient l'essentiel du noyau
// sur la place de fête de Gap. Elle tire quelques lampes au hasard et
// en élit une au poids (un RIS de présélection, voir trace_path) — coût
// constant, quel que soit le nombre de lampes. En deçà, l'ancienne
// sélection exacte, au bit près.
// (u.probe bit 14 : la sélection exacte partout, pour l'A/B du banc.)
const LIGHT_EXACT_MAX: u32 = 16u;
// Les tirages de la présélection : par candidat au premier impact (×
// ris_candidates), puis pour le candidat unique des rebonds suivants.
const LIGHT_PRESELECT_FIRST: u32 = 4u;
const LIGHT_PRESELECT_NEXT: u32 = 8u;

fn light_exact(count: u32) -> bool {
    return count <= LIGHT_EXACT_MAX || (u.probe & 16384u) != 0u;
}

// La NORME de sélection au point p : la somme des poids (≥ 0) quand la
// liste se parcourt, sinon −N (N lampes dans la liste, signe négatif =
// « pas de somme »). Voir light_sel.
fn light_sel_norm(p: vec3f) -> f32 {
    let l = light_list(p);
    if light_exact(l.y) {
        return light_total_weight(p);
    }
    return -f32(l.y);
}

// La probabilité de sélection d'une lampe QUE LE MIS COMPARE au lobe
// GGX, aux deux sites jumeaux (viser la lampe / la toucher par rebond).
// Liste parcourue : la vraie, poids/somme. Sinon 1/N — une approximation
// assumée : les poids MIS restent une partition de l'unité tant que les
// deux sites évaluent LA MÊME fonction de (point, lampe), donc sans
// biais ; seul le partage entre les deux stratégies est moins fin.
fn light_sel(p: vec3f, li: u32, norm: f32) -> f32 {
    if norm < 0.0 {
        return -1.0 / norm;
    }
    return light_weight(p, li) / max(norm, 1e-8);
}

// Une direction tirée dans le disque solaire (ombres douces).
fn sample_sun_dir(state: ptr<function, u32>) -> vec3f {
    let to_sun = -light_dir();
    let t = make_tangent(to_sun);
    let b = cross(to_sun, t);
    // Le soleil réglé par l'heure (Gap) a presque sa vraie taille (le
    // vrai : 0,0047 rad) : une fente de 25 cm y lâche une lame de lumière
    // nette, pas une traînée. L'historique garde son disque large — les
    // références des tests vivent dessous.
    let custom = u.sun_x != 0.0 || u.sun_y != 0.0 || u.sun_z != 0.0;
    let r = select(SUN_ANGULAR_RADIUS, SUN_ANGULAR_RADIUS_HOUR, custom) * sqrt(rand(state));
    let phi = 6.2831853 * rand(state);
    return normalize(to_sun + t * (r * cos(phi)) + b * (r * sin(phi)));
}

// ---------------------------------------------------- intersections -----

// Sous ce seuil, un texel de découpe alpha est un TROU : le rayon passe.
// 0.5 est la convention glTF (alphaCutoff par défaut).
const ALPHA_CUTOFF: f32 = 0.5;

// La part du soleil qu'une FEUILLE à contre-jour laisse traverser en
// diffus (lame mince, teintée par son albédo — le vert lumineux des
// canopées). Le feuillage restant opaque aux rayons d'ombre, seules
// les feuilles que le soleil atteint par l'arrière s'allument : la
// profondeur de la couronne fait l'atténuation, gratuitement.
const LEAF_TRANSLUCENCY: f32 = 0.35;

// La ROCHE des pentes, décidée PAR PIXEL sur la normale interpolée —
// sombre et chaude : le gris neutre 0.33 posé PAR FACE virait au blanc
// en plein soleil et faisait des carrés à toutes les échelles (48 m
// des chaînes, 3-6 m des niveaux L1/L2 du plateau).
const ROCK_ALBEDO: vec3f = vec3f(0.20, 0.18, 0.16);

// Les FLAQUES : sur sol VRAIMENT plat (l'eau calme est de niveau — sur
// une pente même douce elle lit « film plastique »), un bruit dédié
// creuse des miroirs d'eau épars de 1-3 m — albédo assombri (sol
// mouillé), rugosité d'eau calme, relief aplani.
fn puddle_mask(wp: vec2f, ny: f32) -> f32 {
    // u.puddles = 0 : sol sec partout (le monde nu).
    return u.puddles
        * smoothstep(0.68, 0.74, gnoise(wp * 0.35 + vec2f(37.0, 91.0)))
        * smoothstep(0.985, 0.995, ny);
}

struct Hit {
    ok: bool,
    t: f32,
    normal: vec3f,
    albedo: vec3f,
    reflectivity: f32,
    metallic: f32,
    transmission: f32,
    roughness: f32,
    emission: vec3f,
    // Lumière émise par la TEXTURE de la surface (les rayures des
    // personnages) : contrairement aux lampes, la surface reste de la
    // matière — le chemin continue, le glow s'ajoute.
    glow: vec3f,
    // Pour les motion vectors : QUEL triangle, et OÙ dessus (barycentrique).
    // -1 = pas un triangle (sol, sphère, ciel) ; -2 = déjà résolu (voie
    // matérielle, qui résout dans sa branche — elle a besoin de la
    // transformation de l'instance touchée).
    tri: i32,
    // L'index RÉEL du triangle dans le buffer, quelle que soit la voie
    // (-1 si l'impact n'est pas un triangle). `tri` ne peut pas servir :
    // il vaut -2 en voie matérielle. Les vues de diagnostic en ont besoin
    // pour retrouver la géométrie touchée.
    prim_id: i32,
    // Le GROUPE de maillage touché : la base d'attributs de l'instance
    // TLAS (voie matérielle) — un niveau de terrain posé, un bouquet,
    // les props d'un chunk, une espèce. Les voies logicielles, cuites,
    // n'ont pas de groupes : repli sur l'index du triangle.
    group: u32,
    bu: f32,
    bv: f32,
    // Où ce point de surface était à la frame PRÉCÉDENTE (espace monde).
    prev_pos: vec3f,
    prev_valid: bool,
    // L'impact est tombé dans un TROU d'une découpe alpha : la surface
    // n'existe pas ici, le rayon doit continuer derrière.
    masked_out: bool,
    // Du FEUILLAGE (alpha_mask = 2) : lame mince translucide — le
    // soleil dans le dos traverse en diffus (contre-jour vert).
    foliage: bool,
    // La FACE tourne le dos au rayon — jugé sur la normale GÉOMÉTRIQUE
    // (le produit vectoriel des arêtes), pas l'interpolée : en rasante
    // par-dessus une crête grossière, la face est vue de face mais sa
    // normale lissée penche à l'opposé — la retourner peignait des
    // FENTES NOIRES le long des crêtes (captures d'Anthony, 2026-08-23).
    backface: bool,
    // Le RELÈVEMENT de l'origine des rayons secondaires : sur un
    // maillage grossier, la corde passe SOUS la surface lisse — un
    // rayon d'ombre parti de la corde bute sur le pli d'à côté et
    // peint des bandes d'ombre en lame de couteau le long des crêtes
    // (le « shadow terminator » ; Hanika, Ray Tracing Gems II). On
    // projette le point d'impact sur les plans tangents des trois
    // sommets et on interpole : l'origine remonte au niveau de la
    // surface INTERPOLÉE, l'ombre suit le relief lisse.
    lift: vec3f,
};

struct TriHit {
    t: f32,
    u: f32,
    v: f32,
};

// Möller–Trumbore : l'impact en coordonnées barycentriques (u, v).
fn hit_triangle(ro: vec3f, rd: vec3f, tri: TrianglePos) -> TriHit {
    var miss: TriHit;
    miss.t = -1.0;
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let pvec = cross(rd, e2);
    let det = dot(e1, pvec);
    if abs(det) < 1e-8 {
        return miss;
    }
    let inv_det = 1.0 / det;
    let tvec = ro - tri.v0;
    let bu = dot(tvec, pvec) * inv_det;
    if bu < 0.0 || bu > 1.0 {
        return miss;
    }
    let qvec = cross(tvec, e1);
    let bv = dot(rd, qvec) * inv_det;
    if bv < 0.0 || bu + bv > 1.0 {
        return miss;
    }
    var hit: TriHit;
    hit.t = dot(e2, qvec) * inv_det;
    hit.u = bu;
    hit.v = bv;
    return hit;
}

// AABB par la méthode des slabs.
fn hit_aabb(ro: vec3f, inv_rd: vec3f, aabb_min: vec3f, aabb_max: vec3f, t_max: f32) -> f32 {
    let t0 = (aabb_min - ro) * inv_rd;
    let t1 = (aabb_max - ro) * inv_rd;
    let t_near = min(t0, t1);
    let t_far = max(t0, t1);
    let t_enter = max(max(t_near.x, t_near.y), max(t_near.z, 0.0));
    let t_exit = min(min(t_far.x, t_far.y), t_far.z);
    if t_exit < t_enter || t_enter > t_max {
        return -1.0;
    }
    return t_enter;
}


// La boucle chaude : positions seules, et RIEN d'autre. Les attributs de
// l'impact retenu sont résolus une fois la traversée terminée.
fn test_triangle(ro: vec3f, rd: vec3f, index: u32, best: ptr<function, Hit>) {
    let h = hit_triangle(ro, rd, tri_pos[index]);
    if h.t > RAY_T_MIN && h.t < (*best).t {
        (*best).ok = true;
        (*best).t = h.t;
        (*best).tri = i32(index);
        (*best).bu = h.u;
        (*best).bv = h.v;
    }
}

// L'index d'un impact matériel dans le buffer d'attributs : chaque
// instance du TLAS PORTE la base de ses attributs dans custom_data —
// (base << 1) | skinné. Plus d'offsets câblés : les chunks du monde
// entrent et sortent de la résidence sans que le shader n'en sache rien.
fn hw_tri_index(custom: u32, primitive: u32) -> u32 {
    return (custom >> 1u) + primitive;
}

// Ce point du triangle est-il un TROU de découpe alpha ? Lecture du canal
// alpha de la texture de base, aux UV de l'impact. Ne coûte que sur les
// triangles marqués — le décor et la peau répondent sans toucher la texture.
// Un impact que le rayon d'OMBRE doit enjamber : trou de découpe alpha,
// ou surface TRANSMISSIVE (verre, eau) — les « ombres transparentes »
// de production. Physiquement le verre dévie et atténue la lumière ;
// l'ignorer est le compromis standard, sinon tout ce qui vit sous
// l'eau ne reçoit AUCUNE lumière directe (vu au bac : les pieds du
// personnage invisibles, le fond noir perdait contre 7 % de reflet
// de ciel).
fn masked_transparent(index: u32, bu: f32, bv: f32) -> bool {
    let tri = triangles[index];
    if tri.transmission > 0.5 {
        return true;
    }
    if tri.alpha_mask < 0.5 || tri.textured < 0.5 {
        return false;
    }
    // Le FEUILLAGE (alpha_mask = 2) est opaque aux rayons d'ombre : pas
    // de lecture de texture, pas de marche de trou en trou. Les rayons
    // visibles, eux, gardent la découpe (masked_out à l'impact).
    if tri.alpha_mask > 1.5 {
        return false;
    }
    let w0 = 1.0 - bu - bv;
    let uv = tri.uv0 * w0 + tri.uv1 * bu + tri.uv2 * bv;
    let a = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(tri.textured), 0.0).a;
    return a < ALPHA_CUTOFF;
}

// La portée des rayons de intersect_scene. Infinie, sauf quand
// l'instrument du banc la raccourcit (u.probe).
var<private> g_t_max: f32 = 1e30;

fn intersect_scene(ro: vec3f, rd: vec3f) -> Hit {
    var best: Hit;
    best.ok = false;
    best.t = g_t_max;
    best.tri = -1;
    best.prim_id = -1;
    best.metallic = 0.0;
    best.transmission = 0.0;
    best.emission = vec3f(0.0);
    best.glow = vec3f(0.0);
    best.prev_valid = false;
    best.masked_out = false;
    best.foliage = false;
    best.backface = false;
    best.lift = vec3f(0.0);

    if u.traversal == 2u {
        // La voie matérielle : les cœurs RT répondent directement.
        var rq: ray_query;
        rayQueryInitialize(
            &rq,
            acc_struct,
            RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, RAY_T_MIN, best.t, ro, rd),
        );
        rayQueryProceed(&rq);
        let hit = rayQueryGetCommittedIntersection(&rq);
        if hit.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
            // Résolution COMPLÈTE ici : l'instance touchée porte sa
            // transformation (object_to_world), indispensable pour
            // ramener normales et positions du repère LOCAL du personnage
            // au repère MONDE. custom_data : 0 = décor (déjà en monde),
            // n ≥ 1 = espèce n−1 (attributs à son offset dans le groupé).
            let custom = hit.instance_custom_data;
            let skinned = (custom & 1u) == 1u;
            let index = hw_tri_index(custom, hit.primitive_index);
            let tri = triangles[index];
            let prev = prev_triangles[index];
            let bu = hit.barycentrics.x;
            let bv = hit.barycentrics.y;
            let w0 = 1.0 - bu - bv;

            var n = normalize(tri.n0 * w0 + tri.n1 * bu + tri.n2 * bv);
            var prev_pos = prev.v0 * w0 + prev.v1 * bu + prev.v2 * bv;
            let uv = tri.uv0 * w0 + tri.uv1 * bu + tri.uv2 * bv;
            // Le relief s'applique en repère LOCAL, AVANT la rotation
            // d'instance : le repère tangent se construit sur les arêtes
            // du triangle, qui sont locales ici. L'appliquer après aurait
            // mélangé arêtes locales et normale monde — invisible tant
            // que seul le décor (jamais instancié) portait une carte.
            //
            // Débranché dans les fours 1 et 2 : une normale perturbée
            // envoie une fraction des rayons sous la surface géométrique —
            // perte d'énergie CONNUE des shading normals (~3 % ici), un
            // artefact de modélisation, pas de transport. Les fours sont
            // des instruments : ils mesurent le transport seul.
            let is_ground = u.ground_layer > 0.5 && tri.textured == u.ground_layer;
            let ground_fade = select(0.0, smoothstep(45.0, 75.0, hit.t), is_ground);
            // Le masque herbe/terre, par pixel sur la position monde.
            var gmask = 0.0;
            var puddle = 0.0;
            let ny_geo = n.y;
            let n_geo = n;
            // La normale GÉOMÉTRIQUE de la face (en LOCAL pour une
            // instance animée — tournée monde plus bas, avec l'autre).
            var face_n = normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
            // L'empreinte du pixel en texels : le niveau de mip de
            // toutes les lectures de cet impact.
            let mip = mip_level(tri, hit.t, abs(dot(face_n, rd)));
            if is_ground && u.dirt_base > 0.5 {
                let wp = (ro + rd * hit.t).xz;
                gmask = ground_mask(wp);
                // L'eau ne tient que sur une FACE plate : au passage
                // d'une crête, la normale interpolée frôle 1.0 (le
                // sommet est localement plat) alors que la face est
                // raide — sur les mailles grossières du lointain, des
                // miroirs noirs en FENTES le long des crêtes (captures
                // d'Anthony, 2026-08-23).
                puddle = puddle_mask(wp, min(ny_geo, abs(face_n.y)));
            }
            // Le relief : la couche du set DOMINANT — le fondu des
            // albédos couvre la frontière, le saut ne se voit pas.
            var normal_layer = tri.normal_tex;
            if gmask > 0.5 {
                normal_layer = u.dirt_normal;
            }
            if normal_layer > 0.5 && ground_fade < 0.99
                && (u.furnace == 0u || u.furnace == 3u) {
                n = apply_normal_map(tri, n, uv, normal_layer, mip);
                // L'eau calme d'une flaque est PLATE : le relief du sol
                // se noie à proportion.
                n = normalize(mix(n, n_geo, puddle));
            }
            if skinned {
                // Du local au monde : la rotation de l'instance pour la
                // normale, la transformation complète pour la position.
                // (Les chunks, eux, vivent déjà en monde : identité.)
                // (Piège classique des deux étages — voir le pense-bête
                // dans bvh.rs : c'est exactement ce que le test « cuit vs
                // instancié » vérifie au pixel près.)
                let o2w = hit.object_to_world;
                let rot = mat3x3f(o2w[0].xyz, o2w[1].xyz, o2w[2].xyz);
                n = normalize(rot * n);
                face_n = normalize(rot * face_n);
                prev_pos = (o2w * vec4f(prev_pos, 1.0)).xyz;
            }
            best.backface = dot(face_n, rd) > 0.0;
            if !skinned {
                // Le relèvement anti-terminateur (voir struct Hit) —
                // sommets en espace monde ici ; une instance animée est
                // fine, sa corde colle à la surface : rien à relever.
                let pw = ro + rd * hit.t;
                let l0 = pw - dot(pw - tri.v0, tri.n0) * tri.n0;
                let l1 = pw - dot(pw - tri.v1, tri.n1) * tri.n1;
                let l2 = pw - dot(pw - tri.v2, tri.n2) * tri.n2;
                let up = l0 * w0 + l1 * bu + l2 * bv - pw;
                // Vers l'EXTÉRIEUR seulement : jamais enfoncer l'origine.
                let out_n = select(face_n, -face_n, best.backface);
                if dot(up, out_n) > 0.0 {
                    best.lift = up;
                }
            }

            var albedo = tri.albedo;
            var glow = vec3f(0.0);
            var alpha = 1.0;
            if tri.textured > 0.5 {
                var texel = vec4f(1.0);
                if ground_fade < 1.0 {
                    texel = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(tri.textured), mip);
                    if gmask > 0.001 {
                        let dirt = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(u.dirt_base), mip);
                        texel = mix(texel, dirt, gmask);
                    }
                }
                // Au carré : la terre claire dominait le mélange à
                // l'œil — les cœurs de plaques restent terre, les
                // lisières redeviennent herbe.
                let far = mix(GROUND_FAR_COLOR, DIRT_FAR_COLOR, gmask * gmask);
                albedo *= mix(texel.rgb, far, ground_fade);
                alpha = texel.a;
            }
            if is_ground {
                // La ROCHE par pixel (pente de la normale interpolée,
                // en dégradé) puis l'eau des FLAQUES qui fonce le sol.
                let rock_w = 1.0 - smoothstep(0.72, 0.82, ny_geo);
                albedo = mix(albedo, ROCK_ALBEDO, rock_w);
                albedo = mix(albedo, albedo * 0.4, puddle);
            }
            var emission = tri.emission;
            if tri.emissive_tex > 0.5 {
                let etex = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(tri.emissive_tex), mip).rgb;
                if emission.r + emission.g + emission.b > 0.0 {
                    // Matériau émissif de SCÈNE : facteur × texture —
                    // l'abat-jour garde son dégradé, la matière brille
                    // mais RESTE de la matière, le chemin continue.
                    // Émission nue = lampe : le chemin s'y arrêterait,
                    // et le MIS lirait l'aire et l'index détournés
                    // qu'une vraie lampe transporte.
                    glow = emission * etex;
                    emission = vec3f(0.0);
                } else {
                    // Les rayures du personnage : facteur absent du
                    // modèle, le boost historique fait la couleur.
                    glow = EMISSIVE_BOOST * etex;
                }
            } else if tri.emissive_tex < -0.5 {
                // Marqueur -1 : GLOW constant (pas de texture émissive).
                glow = tri.emission;
                emission = vec3f(0.0);
            }
            var roughness = tri.roughness;
            var rough_layer = tri.rough_tex;
            if gmask > 0.5 {
                rough_layer = u.dirt_rough;
            }
            if rough_layer > 0.5 && ground_fade < 0.99 {
                roughness *= textureSampleLevel(
                    data_tex, base_sampler, uv, tex_layer(rough_layer), mip).r;
            }
            // L'eau calme d'une flaque : un quasi-miroir.
            roughness = mix(roughness, 0.04, puddle);

            best.ok = true;
            best.t = hit.t;
            best.tri = -2; // déjà résolu
            best.prim_id = i32(index);
            best.group = custom >> 1u;
            best.bu = bu;
            best.bv = bv;
            best.normal = n;
            best.albedo = albedo;
            best.reflectivity = tri.reflectivity;
            best.metallic = tri.metallic;
            best.transmission = tri.transmission;
            best.roughness = roughness;
            best.emission = emission;
            best.glow = glow;
            best.prev_pos = prev_pos;
            best.prev_valid = true;
            best.masked_out = tri.alpha_mask > 0.5 && alpha < ALPHA_CUTOFF;
            best.foliage = tri.alpha_mask > 1.5;
        }
    } else if u.traversal == 1u {
        let safe_rd = select(rd, vec3f(1e-8), abs(rd) < vec3f(1e-8));
        let inv_rd = 1.0 / safe_rd;
        // Taille calibrée : l'arbre (coupe médiane) est équilibré, sa
        // profondeur est ~log2(n/4) ≈ 14 pour 40k triangles. Une pile
        // trop grande gaspille des registres GPU → moins de threads
        // résidents → tout ralentit.
        var stack: array<u32, 20>;
        var sp = 0u;
        var node_idx = 0u;
        // La racine se teste une fois ; ensuite, chaque nœud interne teste
        // les boîtes de ses DEUX enfants et descend d'abord dans la plus
        // PROCHE — l'impact qu'on y trouve raccourcit best.t, ce qui
        // permet très souvent d'élaguer l'autre enfant sans le visiter.
        if hit_aabb(ro, inv_rd, bvh[0].aabb_min, bvh[0].aabb_max, best.t) >= 0.0 {
            loop {
                let node = bvh[node_idx];
                var descend = false;
                if node.count > 0u {
                    for (var j = node.left_or_first; j < node.left_or_first + node.count; j++) {
                        test_triangle(ro, rd, tri_order[j], &best);
                    }
                } else {
                    let left = node_idx + 1u;
                    let right = node.left_or_first;
                    let lnode = bvh[left];
                    let rnode = bvh[right];
                    let tl = hit_aabb(ro, inv_rd, lnode.aabb_min, lnode.aabb_max, best.t);
                    let tr = hit_aabb(ro, inv_rd, rnode.aabb_min, rnode.aabb_max, best.t);
                    if tl >= 0.0 && tr >= 0.0 {
                        // Les deux : la plus proche d'abord, l'autre en attente.
                        if tl <= tr {
                            node_idx = left;
                            stack[sp] = right;
                        } else {
                            node_idx = right;
                            stack[sp] = left;
                        }
                        sp += 1u;
                        descend = true;
                    } else if tl >= 0.0 {
                        node_idx = left;
                        descend = true;
                    } else if tr >= 0.0 {
                        node_idx = right;
                        descend = true;
                    }
                }
                if !descend {
                    if sp == 0u {
                        break;
                    }
                    sp -= 1u;
                    node_idx = stack[sp];
                }
            }
        }
    } else {
        // L'oracle géométrie : chaque triangle, un par un.
        for (var i = 0u; i < u.triangle_count; i++) {
            test_triangle(ro, rd, i, &best);
        }
    }

    // (Le sol analytique en damier a vécu : le TERRAIN est un maillage
    // comme les autres, généré par chunk sur la fonction d'altitude.)

    // L'impact retenu est un triangle des voies LOGICIELLES (la voie
    // matérielle a déjà tout résolu dans sa branche) : lecture unique des
    // attributs complets. Ici tout est en espace monde (scène cuite).
    if best.tri >= 0 {
        best.prim_id = best.tri;
        best.group = u32(best.tri);
        let tri = triangles[u32(best.tri)];
        let w0 = 1.0 - best.bu - best.bv;
        best.normal = normalize(tri.n0 * w0 + tri.n1 * best.bu + tri.n2 * best.bv);
        var albedo = tri.albedo;
        best.glow = vec3f(0.0);
        let uv = tri.uv0 * w0 + tri.uv1 * best.bu + tri.uv2 * best.bv;
        var alpha = 1.0;
        let is_ground = u.ground_layer > 0.5 && tri.textured == u.ground_layer;
        let ground_fade = select(0.0, smoothstep(45.0, 75.0, best.t), is_ground);
        var gmask = 0.0;
        var puddle = 0.0;
        let ny_geo = best.normal.y;
        let n_geo = best.normal;
        let face_n = normalize(cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
        best.backface = dot(face_n, rd) > 0.0;
        let mip = mip_level(tri, best.t, abs(dot(face_n, rd)));
        {
            // Le relèvement anti-terminateur (voir struct Hit).
            let pw = ro + rd * best.t;
            let l0 = pw - dot(pw - tri.v0, tri.n0) * tri.n0;
            let l1 = pw - dot(pw - tri.v1, tri.n1) * tri.n1;
            let l2 = pw - dot(pw - tri.v2, tri.n2) * tri.n2;
            let up = l0 * w0 + l1 * best.bu + l2 * best.bv - pw;
            let out_n = select(face_n, -face_n, best.backface);
            if dot(up, out_n) > 0.0 {
                best.lift = up;
            }
        }
        if is_ground && u.dirt_base > 0.5 {
            let wp = (ro + rd * best.t).xz;
            gmask = ground_mask(wp);
            // FACE plate exigée — même garde que la voie matérielle.
            puddle = puddle_mask(wp, min(ny_geo, abs(face_n.y)));
        }
        if tri.textured > 0.5 {
            var texel = vec4f(1.0);
            if ground_fade < 1.0 {
                texel = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(tri.textured), mip);
                if gmask > 0.001 {
                    let dirt = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(u.dirt_base), mip);
                    texel = mix(texel, dirt, gmask);
                }
            }
            let far = mix(GROUND_FAR_COLOR, DIRT_FAR_COLOR, gmask * gmask);
            albedo *= mix(texel.rgb, far, ground_fade);
            alpha = texel.a;
        }
        if is_ground {
            // La ROCHE par pixel puis les FLAQUES — même contrat que la
            // voie matérielle ci-dessus.
            let rock_w = 1.0 - smoothstep(0.72, 0.82, ny_geo);
            albedo = mix(albedo, ROCK_ALBEDO, rock_w);
            albedo = mix(albedo, albedo * 0.4, puddle);
        }
        best.masked_out = tri.alpha_mask > 0.5 && alpha < ALPHA_CUTOFF;
        best.foliage = tri.alpha_mask > 1.5;
        var emission = tri.emission;
        if tri.emissive_tex > 0.5 {
            let etex = textureSampleLevel(base_tex, base_sampler, uv, tex_layer(tri.emissive_tex), mip).rgb;
            if emission.r + emission.g + emission.b > 0.0 {
                // Scène : facteur × texture — même contrat que la voie
                // matérielle ci-dessus (matière qui brille, pas une lampe).
                best.glow = emission * etex;
                emission = vec3f(0.0);
            } else {
                best.glow = EMISSIVE_BOOST * etex;
            }
        } else if tri.emissive_tex < -0.5 {
            // Marqueur -1 : GLOW constant, matière qui brille.
            best.glow = tri.emission;
            emission = vec3f(0.0);
        }
        var normal_layer = tri.normal_tex;
        if gmask > 0.5 {
            normal_layer = u.dirt_normal;
        }
        if normal_layer > 0.5 && ground_fade < 0.99
            && (u.furnace == 0u || u.furnace == 3u) {
            best.normal = apply_normal_map(tri, best.normal, uv, normal_layer, mip);
            // L'eau calme d'une flaque est PLATE : relief noyé.
            best.normal = normalize(mix(best.normal, n_geo, puddle));
        }
        best.albedo = albedo;
        best.reflectivity = tri.reflectivity;
        best.metallic = tri.metallic;
        best.transmission = tri.transmission;
        best.roughness = tri.roughness;
        var rough_layer = tri.rough_tex;
        if gmask > 0.5 {
            rough_layer = u.dirt_rough;
        }
        if rough_layer > 0.5 && ground_fade < 0.99 {
            best.roughness *= textureSampleLevel(
                data_tex, base_sampler, uv, tex_layer(rough_layer), mip).r;
        }
        // L'eau calme d'une flaque : un quasi-miroir.
        best.roughness = mix(best.roughness, 0.04, puddle);
        best.emission = emission;
        let prev = prev_triangles[u32(best.tri)];
        best.prev_pos = prev.v0 * w0 + prev.v1 * best.bu + prev.v2 * best.bv;
        best.prev_valid = true;
    }
    return best;
}

// La traversée VISIBLE : celle que le chemin appelle. Si l'impact le plus
// proche tombe dans un trou de découpe alpha, on repart juste derrière et
// on recommence — de trou en trou, jusqu'à une vraie surface (ou le ciel).
// Borné : au-delà de 8 couches percées, la dernière fait office de mur.
fn intersect_scene_alpha(ro: vec3f, rd: vec3f) -> Hit {
    var o = ro;
    var t_off = 0.0;
    var h: Hit;
    for (var k = 0; k < 8; k++) {
        h = intersect_scene(o, rd);
        if !(h.ok && h.masked_out) {
            break;
        }
        let step = h.t + 1e-3;
        o += rd * step;
        t_off += step;
    }
    h.t += t_off;
    return h;
}

// Le test d'ombre : y a-t-il QUELQUE CHOSE entre le point et la source,
// à moins de t_max ? Contrairement à intersect_scene, on n'a pas besoin
// de l'impact LE PLUS PROCHE — le premier venu suffit pour dire « bouché »,
// et on s'arrête là. C'est ~2× moins cher, et les rayons d'ombre sont
// majoritaires dans une scène éclairée par des lampes.
fn occluded_within(ro: vec3f, rd: vec3f, t_max: f32) -> bool {
    if u.traversal == 2u {
        // Rayon d'ombre matériel : « premier impact et stop ».
        var rq: ray_query;
        rayQueryInitialize(
            &rq,
            acc_struct,
            RayDesc(
                RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT,
                0xFFu,
                RAY_T_MIN,
                t_max,
                ro,
                rd,
            ),
        );
        rayQueryProceed(&rq);
        let first = rayQueryGetCommittedIntersection(&rq);
        if first.kind == RAY_QUERY_INTERSECTION_TRIANGLE {
            let idx = hw_tri_index(first.instance_custom_data, first.primitive_index);
            if !masked_transparent(idx, first.barycentrics.x, first.barycentrics.y) {
                return true;
            }
            // Le « premier venu » est un trou de découpe alpha. Impossible
            // d'avancer par-dessus lui : ce premier venu n'est pas forcément
            // le plus proche, on enjamberait peut-être un occulteur solide.
            // On repart en mode « plus proche d'abord » et on marche de trou
            // en trou.
            var o = ro;
            var remaining = t_max;
            // 32 pas, épuisement = PAS bouché : la voie logicielle ignore
            // les trous sans aucune limite — un plafond à 8 qui concluait
            // « bouché » sur-ombrait la crinière de la chèvre (dizaines de
            // cartons superposés en rasant) et l'oracle hw/sw le voyait :
            // biais de 14/255 sur ses blocs, immuable au spp.
            for (var k = 0; k < 32; k++) {
                var rq2: ray_query;
                rayQueryInitialize(
                    &rq2,
                    acc_struct,
                    RayDesc(RAY_FLAG_FORCE_OPAQUE, 0xFFu, RAY_T_MIN, remaining, o, rd),
                );
                rayQueryProceed(&rq2);
                let hit = rayQueryGetCommittedIntersection(&rq2);
                if hit.kind != RAY_QUERY_INTERSECTION_TRIANGLE {
                    return false;
                }
                let i2 = hw_tri_index(hit.instance_custom_data, hit.primitive_index);
                if !masked_transparent(i2, hit.barycentrics.x, hit.barycentrics.y) {
                    return true;
                }
                let step = hit.t + 1e-3;
                o += rd * step;
                remaining -= step;
                if remaining <= 1e-3 {
                    return false;
                }
            }
            return false; // épuisé : on tranche comme la voie logicielle
        }
    } else if u.traversal == 1u {
        let safe_rd = select(rd, vec3f(1e-8), abs(rd) < vec3f(1e-8));
        let inv_rd = 1.0 / safe_rd;
        // Taille calibrée : l'arbre (coupe médiane) est équilibré, sa
        // profondeur est ~log2(n/4) ≈ 14 pour 40k triangles. Une pile
        // trop grande gaspille des registres GPU → moins de threads
        // résidents → tout ralentit.
        var stack: array<u32, 20>;
        var sp = 0u;
        var node_idx = 0u;
        loop {
            let node = bvh[node_idx];
            var descend = false;
            if hit_aabb(ro, inv_rd, node.aabb_min, node.aabb_max, t_max) >= 0.0 {
                if node.count > 0u {
                    for (var j = node.left_or_first; j < node.left_or_first + node.count; j++) {
                        let idx = tri_order[j];
                        let h = hit_triangle(ro, rd, tri_pos[idx]);
                        // Un trou de découpe alpha ne bouche pas : on
                        // l'ignore et on continue — pas besoin d'ordre,
                        // n'importe quel impact SOLIDE suffit.
                        if h.t > RAY_T_MIN && h.t < t_max && !masked_transparent(idx, h.u, h.v) {
                            return true; // bouché — inutile de chercher mieux
                        }
                    }
                } else {
                    // Pas de tri par distance ici : n'importe quel impact
                    // fait l'affaire, l'ordre de visite est indifférent.
                    stack[sp] = node.left_or_first;
                    sp += 1u;
                    node_idx += 1u;
                    descend = true;
                }
            }
            if !descend {
                if sp == 0u {
                    break;
                }
                sp -= 1u;
                node_idx = stack[sp];
            }
        }
    } else {
        for (var i = 0u; i < u.triangle_count; i++) {
            let h = hit_triangle(ro, rd, tri_pos[i]);
            if h.t > RAY_T_MIN && h.t < t_max && !masked_transparent(i, h.u, h.v) {
                return true;
            }
        }
    }
    return false;
}

// ----------------------------------------------- l'échantillon de lampe -

// Tout ce qu'il faut savoir du point d'ombrage pour évaluer une lampe :
// le repère local, les couches du matériau, la probabilité du lobe.
struct ShadePoint {
    p: vec3f,
    n: vec3f,
    tang: vec3f,
    bitan: vec3f,
    vl: vec3f,
    fresnel: vec3f,
    albedo: vec3f,
    f0: vec3f,
    alpha: f32,
    rough: f32,
    p_spec: f32,
    total_w: f32,
}

// Un échantillon de lampe évalué SANS rayon d'ombre : sa contribution
// (BRDF complet × cosinus × émission, MIS spéculaire compris), sa cible
// p̂ (la luminance de cette contribution), et la géométrie du rayon
// d'ombre qui la validerait. C'est la brique commune du RIS et de la
// réutilisation temporelle : un réservoir d'hier se REJOUE ici, au point
// d'aujourd'hui.
struct LightSample {
    contrib: vec3f,
    p_hat: f32,
    dir: vec3f,
    dist: f32,
    // La probabilité de la SÉLECTION PONDÉRÉE en angle solide — le
    // dénominateur du RIS et le poids MIS face au lobe GGX.
    sel_w: f32,
    geom: f32,
}

// La cible GÉOMÉTRIQUE approchée p̃ : ce que le point x (normale nrm)
// reçoit de l'échantillon (li, uv) — cosinus des deux côtés, émission,
// aire, 1/d² — SANS le BRDF. Elle ne sert qu'aux poids MIS de la fusion
// de réservoirs : une partition de l'unité reste SANS BIAIS quelle que
// soit l'approximation, pourvu qu'elle s'annule là où le domaine ne
// peut pas produire l'échantillon (lampe sous l'horizon : cos ≤ 0).
// C'est la COUVERTURE — et c'est exactement ce que des poids constants
// violaient : −3,9 % mesuré, le « darkening » de la section 4.2 de
// Wyman & Panteleev.
fn geom_target(x: vec3f, nrm: vec3f, li: u32, luv: vec2f) -> f32 {
    let light = lights[li];
    let lp = light.corner + light.edge1 * luv.x + light.edge2 * luv.y;
    let cross_e = cross(light.edge1, light.edge2);
    let area = length(cross_e);
    let to_l = lp - x;
    let d2 = max(dot(to_l, to_l), 1e-4);
    let ldir = to_l * inverseSqrt(d2);
    let cos_s = dot(nrm, ldir);
    if cos_s <= 0.0 {
        return 0.0;
    }
    let cos_l = abs(dot(cross_e / max(area, 1e-6), ldir));
    return luminance(light.emission) * cos_s * cos_l * area / d2
        * light_window(d2, light.range);
}

fn eval_light_sample(sp: ShadePoint, li: u32, lu: f32, lv: f32) -> LightSample {
    var out: LightSample;
    out.p_hat = 0.0;
    let light = lights[li];
    let lp = light.corner + light.edge1 * lu + light.edge2 * lv;
    let cross_e = cross(light.edge1, light.edge2);
    let area = length(cross_e);
    let light_n = cross_e / max(area, 1e-6);

    let to_light = lp - sp.p;
    let dist = length(to_light);
    let ldir = to_light / max(dist, 1e-6);
    let cos_surface = dot(sp.n, ldir);
    // La lampe éclaire des deux côtés (abs) — panneau lumineux.
    let cos_light = abs(dot(light_n, ldir));
    // Hors PORTÉE : p̂ = 0, cohérent avec light_weight et geom_target —
    // le réservoir ne peut pas transporter d'échantillon hors fenêtre.
    let window = light_window(dist * dist, light.range);
    if cos_surface <= 0.0 || cos_light <= 0.0 || window <= 0.0 {
        return out; // p̂ = 0 : le réservoir n'en voudra pas
    }
    let ll = vec3f(dot(ldir, sp.tang), dot(ldir, sp.bitan), cos_surface);
    let hl = normalize(sp.vl + ll);
    let f_h = fresnel_schlick(sp.f0, max(dot(sp.vl, hl), 0.0));
    let g2 = 1.0 / (1.0 + smith_lambda(sp.vl, sp.alpha) + smith_lambda(ll, sp.alpha));
    let f_s = f_h * ggx_d(hl.z, sp.alpha) * g2
        / max(4.0 * sp.vl.z * ll.z, 1e-6)
        * ms_compensation(f_h, sp.vl.z, sp.rough);
    let f_d = (vec3f(1.0) - sp.fresnel) * sp.albedo / 3.14159265;

    // La conversion géométrique surface → angle solide, et le poids MIS
    // du terme SPÉCULAIRE (contre le lobe GGX) — avec la pdf de la
    // sélection pondérée : la même formule que le site jumeau (l'impact
    // direct d'une lampe après rebond), pour que les deux poids d'un
    // même point somment exactement à 1. Le diffus garde le poids 1.
    let geom = dist * dist / max(cos_light * area, 1e-6);
    let sel_w = light_sel(sp.p, li, sp.total_w);
    let pdf_light = sel_w * geom;
    let pdf_spec = sp.p_spec * ggx_vndf_pdf(sp.vl, ll, sp.alpha);
    let w_s = pdf_light * pdf_light
        / max(pdf_light * pdf_light + pdf_spec * pdf_spec, 1e-8);

    out.contrib = (f_d + f_s * w_s) * cos_surface * light.emission * window;
    out.p_hat = luminance(out.contrib);
    out.dir = ldir;
    out.dist = dist;
    out.sel_w = sel_w;
    out.geom = geom;
    return out;
}

// ------------------------------------------------------- le chemin ------

// Suit UN chemin de lumière : caméra → surface → rebond → … → ciel.
// `throughput` = la fraction d'énergie qui survit aux rebonds (chaque
// surface mate absorbe 1 - albedo).
// `first`/`first_valid` : l'impact caméra DÉJÀ résolu par le G-buffer.
// En mode DLSS le jitter est imposé : le rayon du chemin est EXACTEMENT
// rd0 — le retracer doublait le rayon le plus coûteux de la frame pour
// retrouver le même impact au bit près.
// `res_write` : l'emplacement du réservoir de CE pixel dans la page du
// jour ; `prev_px` : le pixel d'hier, reprojeté par le motion vector
// ((-1,-1) = pas d'historique) — le tap temporel le lit tel quel, le
// tap spatial pioche autour. Ne servent qu'au premier rebond, et
// seulement quand la réutilisation temporelle est active.
fn trace_path(
    ro_in: vec3f,
    rd_in: vec3f,
    state: ptr<function, u32>,
    first: Hit,
    first_valid: bool,
    res_write: u32,
    prev_px: vec2i,
) -> vec3f {
    var ro = ro_in;
    var rd = rd_in;
    var radiance = vec3f(0.0);
    var throughput = vec3f(1.0);
    // Le plafond de rebonds n'est presque jamais atteint : la roulette
    // russe (en bas de boucle) termine les chemins AVANT, sans biais —
    // fini le « 3 rebonds et on coupe » qui assombrissait les intérieurs.
    // Le four SPÉCULAIRE mesure UN rebond, pas un chemin entier : la
    // question posée à un BRDF est « d'une surface éclairée de partout,
    // repart-il autant qu'il arrive ? ». Enchaîner les rebonds dans une
    // pièce fermée composerait la perte de chacun et n'accuserait plus
    // le lobe mais la longueur du chemin.
    var max_bounces = select(u.max_bounces, 64u, u.furnace == 1u);
    if u.furnace == 2u {
        max_bounces = 1u;
    }
    // Le chemin s'est-il éteint sous la surface ? C'est une perte RÉELLE
    // du lobe, à ne pas confondre avec un budget de rebonds épuisé.
    var dead = false;
    // Le carnet du CACHE DE RADIANCE : jusqu'à DEUX sommets diffus
    // (position, normale, throughput et radiance déjà accumulée à
    // l'arrivée) — en fin de chemin, ce qui s'est ajouté APRÈS un
    // sommet, ramené à son throughput, est la radiance sortante qu'on
    // y dépose. Deux et pas plus : ces tableaux privés vivent dans les
    // registres de CHAQUE thread du megakernel, cache éteint compris —
    // le multi-rebond profond s'assemble de toute façon par
    // rétroaction (le dépôt d'un sommet contient les terminaisons en
    // cache de sa propre suite).
    var cache_ok = u.furnace == 0u && (u.restir & 8u) != 0u;
    var cv_count = 0u;
    var cv_pos: array<vec3f, 2>;
    var cv_nrm: array<vec3f, 2>;
    var cv_thr: array<vec3f, 2>;
    var cv_snap: array<vec3f, 2>;
    // Le MIS (multiple importance sampling) : les lampes sont comptées
    // par DEUX stratégies — l'échantillonnage direct (viser la lampe) et
    // le rebond BRDF (la toucher en suivant la matière). Chacune excelle
    // là où l'autre échoue : la première sur les surfaces mates, la
    // seconde sur les reflets nets, où viser la lampe ne tombe presque
    // jamais dans le lobe. Compter les deux doublerait l'énergie ;
    // n'en garder qu'une au drapeau (l'ancien `last_bounce_specular`)
    // produisait des fireflies. Le MIS PONDÈRE : chaque contribution est
    // multipliée par la part de sa propre probabilité dans le total, et
    // la somme des deux poids vaut exactement 1 — sans biais, et chaque
    // chemin est porté par la stratégie la plus sûre.
    //
    // Le MIS est apparié PAR LOBE, pas sur le BSDF entier : pour une
    // surface mate face à une grande lampe, la NEE seule est déjà
    // quasi parfaite — la diluer vers des impacts aléatoires triplait le
    // moutonnement (mesuré). Le transport DIFFUS garde donc le vieux
    // partage net (NEE poids 1, impact direct poids 0) ; seul le
    // transport SPÉCULAIRE — celui des fireflies — est partagé entre ses
    // deux stratégies.
    //
    // `prev_pdf` : la probabilité (en angle solide) du rebond précédent.
    // -1 : rayon caméra (poids 1). -2 : rebond diffus (poids 0, la NEE a
    // tout compté). > 0 : rebond spéculaire, pdf = p_spec × pdf_vndf.
    var prev_pdf = -1.0;

    // Le chemin n'a-t-il fait jusqu'ici que des rebonds NETS (miroir,
    // verre, eau) ? Alors ce qu'il touche est VU tel quel par le pixel :
    // un personnage dans un miroir est une image, pas de l'éclairage
    // indirect. Le cache de radiance n'a pas le droit de le terminer —
    // ses cellules de 50 cm s'y lisaient en aplats (le reflet « aux
    // couleurs aplaties » d'Anthony, et le sol en bandes sur le chrome).
    // Le premier rebond diffus ou flou lève le drapeau.
    var sharp_chain = true;

    // Le chemin s'est-il ÉCHAPPÉ au ciel ? Le ciel est alors déjà compté
    // dans la boucle — la clôture du four spéculaire ne doit pas le
    // recompter. (Bug dormant depuis la naissance du four : dans la pièce
    // fermée, aucun rayon caméra ne voyait le ciel — l'esplanade nocturne
    // l'a réveillé, +24 % sur la bande de ciel, mesuré à la carte.)
    var escaped = false;

    // Le SPLIT DE L'EAU : au rayon primaire, l'eau ne tire PAS au sort
    // reflet/réfraction — elle trace LES DEUX, pondérées par le Fresnel
    // exact (F et 1−F : l'espérance ne change pas d'un iota). Le tirage
    // équilibré restait un pile ou face : à 1 échantillon par frame,
    // chaque pixel d'eau livrait au débruiteur SOIT le ciel SOIT le
    // fond — deux populations que DLSS ne sait pas fondre, il élit la
    // dominante (vu au bac : « que le fond » à l'aplomb, « que le
    // ciel » de côté — le bain d'étain). Ici les deux couches existent
    // dans CHAQUE frame : le ciel se reflète ET on voit le fond, sans
    // bruit de sélection. Le prix — un second segment de chemin pour
    // les pixels d'eau seulement. La branche reflet attend son tour
    // dans ces registres ; le segment 2 la rejoue à la fin du premier.
    var split_valid = false;
    var split_ro = vec3f(0.0);
    var split_rd = vec3f(0.0);
    var split_thr = vec3f(0.0);
    var seg_start = 0u;

    loop { // un segment de chemin par tour : le principal, puis le reflet
    for (var bounce = seg_start; bounce < max_bounces; bounce++) {
        var hit: Hit;
        if bounce == 0u && first_valid {
            hit = first;
        } else {
            if (u.probe & 1u) != 0u {
                g_t_max = 50.0;
            }
            hit = intersect_scene_alpha(ro, rd);
            g_t_max = 1e30;
        }
        // La BRUME du segment (sauf celui de la caméra, traité à part
        // dans main) : ce qu'elle renvoie s'ajoute, ce qu'elle cache
        // s'atténue — reflets, rebonds et rayons qui partent au ciel.
        if bounce > 0u && (u.fog_density > 0.0 || u.air_density > 0.0 || u.rayleigh > 0.0) {
            let fs = fog_segment(ro, rd, select(1e30, hit.t, hit.ok));
            radiance += throughput * fs.inscatter;
            throughput *= fs.transmittance;
        }
        if !hit.ok {
            radiance += throughput * sky_radiance(rd);
            escaped = true;
            break;
        }
        if (u.probe & 2u) != 0u && bounce >= 1u {
            radiance += throughput * hit.albedo * 1e-6;
            break;
        }
        // Une CAMÉRA DANS LA MATIÈRE (le rayon primaire émerge d'un dos
        // de surface) produit des chemins absurdes — tunnels à travers
        // les dalles, rayons d'ombre nés dans la pierre. Les afficher
        // est sans gravité (une frame bizarre), mais les DÉPOSER
        // empoisonne le cache pour tout le monde : mesuré dans la pièce
        // noire, 2 393 pixels de plein soleil après une traversée de
        // mur pendant la chauffe. Un tel chemin ne touche pas au cache.
        if bounce == 0u && dot(hit.normal, rd) > 0.0 {
            cache_ok = false;
        }

        // Le glow des textures émissives : de la lumière que la NEE ne
        // sait PAS viser (elle est peinte sur la surface) — donc toujours
        // comptée, aucun double comptage possible. La surface reste de la
        // matière : le chemin continue. Coupé dans le four blanc (ce
        // serait de l'énergie ajoutée, la mesure doit rester pure).
        if u.furnace == 0u {
            radiance += throughput * hit.glow;
        }

        // Une lampe : elle émet, elle n'a pas de matière. (Sauf en mode
        // four blanc, où elle redevient une surface blanche ordinaire —
        // sinon elle absorberait des chemins et fausserait la mesure.)
        if u.furnace == 0u && hit.emission.r + hit.emission.g + hit.emission.b > 0.0 {
            var w = 1.0;
            if prev_pdf < -1.5 {
                w = 0.0; // rebond diffus : la NEE a déjà tout compté
            } else if prev_pdf >= 0.0 && u.light_count > 0u {
                // La probabilité que l'échantillonnage direct avait de
                // viser CE point : 1/(aire × nb de lampes) en surface,
                // convertie en angle solide vu du rebond précédent.
                // (L'aire du panneau voyage dans le champ `roughness` de
                // ses triangles — inutilisé pour une lampe.)
                let cos_l = max(abs(dot(hit.normal, rd)), 1e-4);
                // La probabilité que la sélection pondérée avait, DEPUIS
                // LE REBOND PRÉCÉDENT (`ro`), de viser cette lampe : son
                // index voyage dans `reflectivity`, son aire dans
                // `roughness` — deux champs qu'une lampe n'utilise pas.
                let li = u32(hit.reflectivity + 0.5);
                let p_sel = light_sel(ro, li, light_sel_norm(ro));
                let pdf_light = p_sel * hit.t * hit.t
                    / (cos_l * max(hit.roughness, 1e-4));
                // Power heuristic (β = 2) : écrase le poids de la
                // stratégie minoritaire, donc les échantillons rares et
                // violents — les fireflies.
                w = prev_pdf * prev_pdf
                    / max(prev_pdf * prev_pdf + pdf_light * pdf_light, 1e-8);
            }
            radiance += throughput * hit.emission * w;
            break;
        }

        // Le VERRE : une surface delta — le rayon se reflète ou TRAVERSE
        // en se pliant (Snell), au choix du Fresnel. Pas de NEE ici (on
        // ne sait pas viser une lampe à travers une réfraction), pas de
        // couche diffuse. Les caustiques — la lumière concentrée par les
        // bords — sortent toutes seules du transport, en payant leur
        // prix en bruit. Hors des fours 1 et 2, qui mesurent leurs
        // couches à eux.
        if hit.transmission > 0.5 && (u.furnace == 0u || u.furnace == 3u) {
            let p = ro + rd * hit.t;
            var n = hit.normal;
            // L'EAU (marqueur transmission = 2) : des RIDULES analytiques
            // — la géométrie reste plate, la normale ondule. Trois
            // trains de vagues sinusoïdales (longueurs 30 à 90 cm,
            // amplitudes 8 à 20 mm), la normale est le gradient exact :
            // n = normalize(N + (-∂H/∂x, 0, -∂H/∂z)). Le Fresnel et la
            // réfraction suivent : reflets qui dansent, caustiques
            // vraies sur le damier du fond. Animées par le temps de la
            // scène — déterministes dans les tests (temps figé).
            if hit.transmission > 1.5 {
                let xz = p.xz;
                var slope = vec2f(0.0);
                // (direction × 2π/λ, amplitude, pulsation). Pentes
                // douces (~0,05 typique) : à 0,012 × 14 le bac zébrait
                // comme de la tôle ondulée — vu sur capture.
                let k1 = vec2f(0.86, 0.51) * 10.5;
                slope += k1 * 0.004 * cos(dot(k1, xz) - 2.0 * u.time);
                let k2 = vec2f(-0.57, 0.82) * 18.0;
                slope += k2 * 0.0022 * cos(dot(k2, xz) - 3.1 * u.time + 1.7);
                let k3 = vec2f(0.29, -0.96) * 5.7;
                slope += k3 * 0.008 * cos(dot(k3, xz) - 1.3 * u.time + 4.0);
                n = normalize(n + vec3f(-slope.x, 0.0, -slope.y));
            }
            // De quel côté du verre sommes-nous ? La normale géométrique
            // le dit AVANT d'être retournée face au rayon.
            let entering = dot(rd, hit.normal) < 0.0;
            if !entering {
                n = -n;
            }
            // L'indice : 1,5 pour le verre, 1,33 pour l'EAU (elle plie
            // moins — avec 1,5 un bassin paraissait trop peu profond).
            let ior = select(1.5, 1.33, hit.transmission > 1.5);
            let eta = select(ior, 1.0 / ior, entering);
            let cos_i = max(dot(-rd, n), 0.0);
            let f = fresnel_schlick(vec3f(0.04), cos_i).x;
            let refr = refract(rd, n, eta);
            // refract() rend le vecteur nul en réflexion totale interne
            // (l'angle rasant sous l'eau où la surface devient miroir).
            if dot(refr, refr) < 1e-8 {
                rd = reflect(rd, n);
                ro = p + n * SHADOW_BIAS;
            } else {
                // Le tirage reflet/réfraction est ÉQUILIBRÉ, pas au taux
                // du Fresnel : à l'aplomb f ≈ 2 % — un pixel sur
                // cinquante portait le reflet du ciel, invisible ; en
                // rasant l'inverse, et le débruiteur écrasait la
                // minorité (l'eau « bain d'étain » d'Anthony, vu au
                // bac). Chaque branche garde ≥ 25 % des chemins et le
                // throughput se re-pondère (f/q, (1−f)/(1−q)) :
                // l'espérance est EXACTE, seule la répartition du bruit
                // change — les deux couches existent à chaque angle,
                // c'est ce que l'œil attend de l'eau.
                // (u.probe bit 11 : le verre tire à pile ou face au
                // rayon primaire, l'ancien comportement, pour l'A/B.)
                let split_here = bounce == 0u
                    && (hit.transmission > 1.5 || (u.probe & 2048u) == 0u);
                if split_here {
                    // L'EAU et le VERRE au rayon primaire : le SPLIT (voir la
                    // déclaration en tête de fonction). La branche
                    // reflet part avec le poids F — sa contribution
                    // visible (le ciel, la lumière directe du premier
                    // impact) se calcule AVANT toute roulette russe :
                    // déterministe, zéro bruit de sélection.
                    split_valid = true;
                    split_rd = reflect(rd, n);
                    split_ro = p + n * SHADOW_BIAS;
                    split_thr = throughput * f;
                    rd = normalize(refr);
                    ro = p - n * SHADOW_BIAS; // on passe DE L'AUTRE côté
                    throughput *= hit.albedo * (1.0 - f);
                } else {
                    var q = clamp(f, 0.25, 0.75);
                    // Dans l'ÉPAISSEUR du verre (la face de sortie d'un
                    // bloc, les rebonds internes), plus d'équilibrage :
                    // ce n'est plus une couche que l'œil doit voir à
                    // chaque image mais du bruit pur — un quart des
                    // chemins partait en rebond interne quand la physique
                    // en demande 4 %. Le tirage suit le Fresnel (borné
                    // pour que le poids reste fini).
                    // (u.probe bit 12 : l'ancien tirage équilibré.)
                    if hit.transmission < 1.5 && (u.probe & 4096u) == 0u {
                        q = clamp(f, 0.02, 0.98);
                    }
                    if rand(state) < q {
                        rd = reflect(rd, n);
                        ro = p + n * SHADOW_BIAS;
                        throughput *= f / q;
                    } else {
                        rd = normalize(refr);
                        ro = p - n * SHADOW_BIAS; // on passe DE L'AUTRE côté
                        // la teinte du verre, et le poids du tirage
                        throughput *= hit.albedo * ((1.0 - f) / (1.0 - q));
                    }
                }
            }
            prev_pdf = -1.0; // delta : la NEE ne concurrence jamais
            // La roulette russe s'applique AUSSI aux chaînes de verre :
            // sans elle, tout chemin qui touche le bloc courait jusqu'au
            // plafond de rebonds (réflexions internes comprises) — mesuré
            // à la moitié des fps de la scène.
            if u.furnace == 0u && bounce >= 1u {
                let p_survive = clamp(
                    0.75 * max(throughput.r, max(throughput.g, throughput.b)),
                    0.05,
                    0.90,
                );
                if rand(state) >= p_survive {
                    break;
                }
                throughput /= p_survive;
            }
            continue;
        }

        // Le modèle « metallic/roughness » (celui du glTF et de tous les
        // moteurs actuels). Un même `albedo` sert deux rôles opposés :
        //  - sur un DIÉLECTRIQUE (plastique, pierre, peau) il colore la
        //    couche diffuse, et le reflet reste blanc et faible (F0≈0,04) ;
        //  - sur un MÉTAL, il n'y a plus de couche diffuse du tout, et
        //    c'est le REFLET qui prend cette couleur (F0 = albedo).
        // Voilà pourquoi l'or est jaune : il ne « peint » pas, il filtre
        // ce qu'il réfléchit.
        var base = hit.albedo;
        var metallic = hit.metallic;
        if u.furnace == 1u {
            base = vec3f(1.0);
            metallic = 0.0;
        } else if u.furnace == 2u {
            // Four SPÉCULAIRE : un miroir parfait (F0 = 1) à la rugosité
            // du matériau touché, sans couche diffuse. C'est exactement
            // un métal blanc — le four ordinaire, lui, met le Fresnel à
            // zéro et ne regarde donc jamais ce lobe.
            base = vec3f(1.0);
            metallic = 1.0;
        }
        var f0 = mix(vec3f(hit.reflectivity), base, metallic);
        let albedo = base * (1.0 - metallic);
        if u.furnace == 2u {
            f0 = vec3f(1.0);
        }

        // L'origine des rayons SECONDAIRES est RELEVÉE au niveau de la
        // surface lisse (hit.lift, voir struct Hit) : l'ombre suit le
        // relief interpolé, plus la corde du maillage grossier.
        let p = ro + rd * hit.t + hit.lift;
        var n = hit.normal;
        // Face au rayon — mais le recto-verso se juge sur la normale
        // GÉOMÉTRIQUE (hit.backface), pas sur l'interpolée : en rasante
        // par-dessus une crête grossière, la face est vue de FACE alors
        // que sa normale lissée penche à l'opposé. La retourner rendait
        // le pixel aveugle au soleil ET au ciel — les FENTES NOIRES des
        // crêtes. Ici on la COUCHE au bord de l'hémisphère visible : la
        // continuité avec les pixels voisins est préservée.
        if hit.backface {
            n = -n; // vraie face arrière (feuille, paroi vue de dos)
        }
        let n_dot_rd = dot(n, rd);
        if n_dot_rd > 0.0 {
            n = normalize(n - rd * (n_dot_rd + 1e-4));
        }

        // Le Fresnel de Schlick : la part spéculaire n'est pas une
        // constante, elle MONTE en incidence rasante (regarde une table
        // vernie de loin : elle devient miroir). C'est la pondération
        // d'entrée de la couche spéculaire — la couche diffuse, en
        // dessous, ne reçoit que le reste (1 - F).
        var fresnel = vec3f(0.0);
        if u.furnace != 1u {
            fresnel = fresnel_schlick(f0, max(dot(-rd, n), 0.0));
        }

        // Le repère tangent et les grandeurs partagées par la NEE et le
        // rebond : la NEE doit désormais évaluer le lobe spéculaire (et
        // sa pdf, pour le MIS), il lui faut donc le même repère local.
        let alpha = max(hit.roughness * hit.roughness, 1e-3);
        let tang = make_tangent(n);
        let bitan = cross(n, tang);
        let to_local = mat3x3f(tang, bitan, n);
        let v = -rd;
        let vl = vec3f(dot(v, tang), dot(v, bitan), dot(v, n));

        // Quelle couche visiter au rebond ? On compare ce que chacune
        // transporte. Le bornage à [0,05 ; 0,95] n'a de sens que si les
        // DEUX comptent : sur un métal, la couche diffuse est vide, et y
        // envoyer 5 % des chemins les tuerait.
        let w_spec = luminance(fresnel);
        let w_diff = luminance(albedo) * (1.0 - luminance(fresnel));
        var p_spec = 0.0;
        if w_spec + w_diff > 1e-6 {
            p_spec = w_spec / (w_spec + w_diff);
            if w_diff > 1e-6 && w_spec > 1e-6 {
                p_spec = clamp(p_spec, 0.05, 0.95);
            }
        }

        // Le CACHE DE RADIANCE, aux sommets à dominante diffuse (un lobe
        // spéculaire est directionnel, une cellule ne l'est pas) :
        //  - au 2ᵉ rebond et au-delà, une cellule MÛRE termine le chemin
        //    — sa valeur remplace NEE + tous les rebonds restants (elle
        //    les contient, dépôts d'hier compris : le multi-rebond
        //    s'auto-construit) ;
        //  - sinon, le sommet s'inscrit au carnet : il recevra en dépôt
        //    tout ce que le chemin ajoute après lui. Le 1ᵉʳ rebond ne
        //    lit jamais (le direct + ReSTIR y font le travail propre),
        //    mais il dépose.
        if (u.probe & 64u) != 0u && bounce >= 1u && p_spec >= 0.5 {
            radiance += throughput * albedo * 1e-6;
            break;
        }
        if (u.probe & 16u) != 0u && bounce >= 1u {
            radiance += throughput * albedo * 1e-6;
            break;
        }
        //
        // « Diffus » se juge aussi à la RUGOSITÉ : en incidence rasante
        // le Fresnel fait passer p_spec au-dessus de 0,5 même sur de la
        // terre, et ces sommets échappaient au cache — or presque tous
        // les rebonds sol → sol sont rasants. Ils traçaient leur rebond
        // complet (ombre du soleil, lampes, suite) : ~2,5 ms de noyau
        // en 1280×709, mesuré au banc. Sur une surface rugueuse le lobe
        // spéculaire est large, la valeur du cache en tient lieu.
        // (u.probe bit 7 : l'ancien critère, pour l'A/B du banc.)
        let cache_diffuse = p_spec < 0.5
            || (hit.roughness >= CACHE_ROUGH_MIN && (u.probe & 128u) == 0u);
        // (u.probe bit 8 : le cache lit aussi derrière les miroirs,
        // l'ancien comportement, pour l'A/B du banc.)
        let cache_seen = !sharp_chain || (u.probe & 256u) != 0u;
        if cache_ok && cache_diffuse && cache_seen && bounce >= 1u {
            // Le sommet s'inscrit au carnet AVANT toute terminaison :
            // un chemin qui se termine dépose la valeur lue (la cellule
            // s'auto-entretient — sans ça, une cellule mûre ne recevait
            // plus rien, vieillissait et se faisait évincer, cycle sans
            // fin), un chemin qui continue dépose ce qu'il aura vu.
            if cv_count < 2u {
                cv_pos[cv_count] = p;
                cv_nrm[cv_count] = n;
                cv_thr[cv_count] = throughput;
                cv_snap[cv_count] = radiance;
                cv_count++;
            }
            // Terminer DÈS LE PREMIER rebond : tout l'éclairage indirect
            // diffus vient du cache — au 2ᵉ rebond, la roulette russe
            // avait déjà tué la plupart des chemins et le cache coûtait
            // plus qu'il ne rapportait (+2,6 % de frame, mesuré). Mais
            // 5 % des chemins IGNORENT le cache et tracent pour de
            // vrai : sans eux, une cellule ne réapprendrait jamais (les
            // terminaisons lui re-déposent sa propre valeur — un point
            // fixe que seuls les chemins complets tirent vers le monde
            // réel quand les lumières changent).
            if rand(state) >= 0.05 {
                let cached = cache_lookup(p, n);
                if cached.w > 0.0 || (u.probe & 32u) != 0u {
                    radiance += throughput * cached.rgb;
                    if (u.probe & 8u) != 0u {
                        cv_count = 0u;
                    }
                    break;
                }
            }
        }

        // L'évaluation du BRDF complet pour une direction imposée (celle
        // d'une lampe) : couche diffuse pondérée par (1 − F), plus le
        // lobe GGX — F, D et G2 au complet cette fois, rien ne s'annule.
        // C'est la moitié « viser la lampe » du MIS, celle qui manquait
        // aux reflets : sans elle, un reflet de lampe dans le métal
        // n'existait que si un rayon GGX tombait dessus par chance.

        // Lumière directe, en deux familles de sources (hors four blanc) :
        if u.furnace == 0u {
            // 1. Le soleil : un rayon vers un point aléatoire de son
            //    disque. Le tirage EST la pénombre. Pas de poids MIS : le
            //    ciel ne contient pas le disque solaire, un rayon BRDF ne
            //    peut donc pas le compter une deuxième fois.
            if u.sun_enabled == 1u {
                let sun_dir = sample_sun_dir(state);
                let n_dot_l = dot(n, sun_dir);
                let sun_reach = select(1e30, 50.0, (u.probe & 4u) != 0u);
                if n_dot_l > 0.0 && !occluded_within(p + n * SHADOW_BIAS, sun_dir, sun_reach) {
                    let sl = vec3f(dot(sun_dir, tang), dot(sun_dir, bitan), n_dot_l);
                    let sh = normalize(vl + sl);
                    let f_sun = fresnel_schlick(f0, max(dot(vl, sh), 0.0));
                    let f_s = f_sun
                        * ggx_d(sh.z, alpha)
                        / max(4.0 * vl.z * (1.0 + smith_lambda(vl, alpha) + smith_lambda(sl, alpha)) * sl.z, 1e-6)
                        * ms_compensation(f_sun, vl.z, hit.roughness);
                    let f_d = (vec3f(1.0) - fresnel) * albedo / 3.14159265;
                    radiance += throughput * (f_d + f_s) * n_dot_l
                        * sun_energy() * 3.14159265;
                } else if hit.foliage && n_dot_l < 0.0
                    && !occluded_within(p - n * SHADOW_BIAS, sun_dir, 1e30) {
                    // FEUILLE À CONTRE-JOUR : une part du soleil traverse
                    // la lame mince en diffus, teintée par l'albédo. Pas
                    // de spéculaire (il vit du bon côté). Le rayon
                    // d'ombre part du DOS — la feuille, opaque aux
                    // ombres, s'éclipserait elle-même depuis la face.
                    let f_d = (vec3f(1.0) - fresnel) * albedo / 3.14159265;
                    radiance += throughput * f_d * LEAF_TRANSLUCENCY * (-n_dot_l)
                        * sun_energy() * 3.14159265;
                }
            }

            // 2. Les lampes, par RIS (Resampled Importance Sampling — le
            //    rez-de-chaussée de ReSTIR). Au premier impact, M
            //    candidats (une lampe par la CDF pondérée + un point sur
            //    sa surface) sont évalués SANS rayon d'ombre : BRDF
            //    complet, cosinus, émission, poids MIS — tout sauf la
            //    visibilité. Un réservoir n'en garde qu'UN, proportionnel
            //    à sa contribution, et le seul rayon d'ombre du rebond
            //    part vers lui. Même budget de rayons qu'avant, mais ils
            //    partent vers les lampes qui comptent VRAIMENT (le BRDF
            //    et l'orientation, que la sélection lum·aire/d² ignore).
            //    Aux rebonds suivants, moins visibles, M = 1 : le vieil
            //    estimateur, à l'arrondi près. L'étage suivant de ReSTIR
            //    — réutiliser les réservoirs des voisins et de la frame
            //    d'avant — se branchera ici.
            let llist = light_list(p);
            // La norme de sélection (voir light_sel_norm) : la somme des
            // poids si la liste est courte, sinon −N sans rien parcourir.
            let exact = light_exact(llist.y);
            var total_w = -f32(llist.y);
            if exact {
                total_w = 0.0;
                for (var k = 0u; k < llist.y; k++) {
                    total_w += light_weight(p, light_at(llist, k));
                }
            }
            if u.light_count > 0u && llist.y > 0u && (total_w > 1e-8 || !exact) {
                let m_candidates = select(1u, u.ris_candidates, bounce == 0u);
                // DEUX familles de candidats, mariées par MIS-RIS :
                //  - le candidat 0 vient de la sélection PONDÉRÉE (une
                //    marche de CDF — le filet de sécurité : la lampe
                //    dominante est presque toujours proposée) ;
                //  - les suivants sont tirés UNIFORMÉMENT (O(1) chacun —
                //    six marches de CDF coûtaient +33 % de frame, mesuré).
                // Chaque poids se divise par le MÉLANGE des deux
                // stratégies (heuristique d'équilibre, MIS-RIS de
                // Talbot) : c'est ce dénominateur partagé qui garde
                // l'estimateur sans biais malgré les provenances mixtes.
                // Le dénominateur des candidats UNIFORMES : la taille de
                // la liste locale (le tirage se fait dedans — les lampes
                // hors liste ont un poids strictement nul, le support ne
                // change pas).
                let n_lights = f32(llist.y);
                let sp = ShadePoint(
                    p, n, tang, bitan, vl,
                    fresnel, albedo, f0,
                    alpha, hit.roughness, p_spec, total_w,
                );
                // Le réservoir : l'échantillon retenu (lampe + point),
                // sa contribution, sa cible p̂, la somme des poids.
                var r_li = 0u;
                var r_lu = 0.0;
                var r_lv = 0.0;
                var r_s: LightSample;
                r_s.p_hat = 0.0;
                var w_sum = 0.0;
                for (var c = 0u; c < m_candidates; c++) {
                    var li = 0u;
                    // L'inverse de la probabilité de sélection quand la
                    // liste ne se parcourt pas (poids de contribution
                    // sans biais de la présélection).
                    var w_pre = 0.0;
                    if !exact {
                        // La PRÉSÉLECTION : K lampes tirées uniformément
                        // dans la liste, UNE élue au poids lum·aire/d²
                        // (réservoir en flux). Son poids de contribution
                        // W = N·Σw / (K·w_élue) tient lieu de 1/pdf : le
                        // RIS enchaîné reste sans biais sans jamais
                        // connaître la somme sur toute la liste.
                        let k_pre = select(LIGHT_PRESELECT_NEXT, LIGHT_PRESELECT_FIRST, bounce == 0u);
                        var sum_pre = 0.0;
                        var w_li = 0.0;
                        for (var j = 0u; j < k_pre; j++) {
                            let cand = light_at(llist, min(u32(rand(state) * n_lights), llist.y - 1u));
                            let wj = light_weight(p, cand);
                            sum_pre += wj;
                            if rand(state) * sum_pre < wj {
                                li = cand;
                                w_li = wj;
                            }
                        }
                        if w_li <= 0.0 {
                            continue; // aucune lampe tirée ne porte jusqu'ici
                        }
                        w_pre = n_lights * sum_pre / (f32(k_pre) * w_li);
                    } else if c == 0u {
                        // La marche de CDF pondérée, sur la liste locale.
                        var pick = rand(state) * total_w;
                        li = light_at(llist, llist.y - 1u);
                        for (var k = 0u; k < llist.y; k++) {
                            let cand = light_at(llist, k);
                            let wi = light_weight(p, cand);
                            if pick < wi {
                                li = cand;
                                break;
                            }
                            pick -= wi;
                        }
                    } else {
                        li = light_at(llist, min(u32(rand(state) * n_lights), llist.y - 1u));
                    }
                    let lu = rand(state);
                    let lv = rand(state);
                    let s = eval_light_sample(sp, li, lu, lv);
                    if s.p_hat <= 0.0 {
                        continue; // poids RIS nul : le réservoir n'en veut pas
                    }
                    // Le poids RIS : p̂ sur le MÉLANGE des stratégies de
                    // proposition — 1 tirage pondéré + (M−1) uniformes.
                    // Avec M = 1 le mélange se réduit à la pondérée seule
                    // et tout l'estimateur redevient l'ancien, exactement.
                    let q_mix = (s.sel_w + f32(m_candidates - 1u) / n_lights) * s.geom;
                    var w_ris = s.p_hat / max(q_mix, 1e-8);
                    if !exact {
                        // Les M candidats sortent tous de la présélection :
                        // une seule stratégie, 1/pdf = W / géométrie, et
                        // le « ÷ M » du mélange.
                        w_ris = s.p_hat * w_pre / (max(s.geom, 1e-8) * f32(m_candidates));
                    }
                    w_sum += w_ris;
                    // Le réservoir garde ce candidat avec la probabilité
                    // w/somme — un seul survivant, sans stocker les autres.
                    if rand(state) * w_sum < w_ris {
                        r_li = li;
                        r_lu = lu;
                        r_lv = lv;
                        r_s = s;
                    }
                }
                // Le réservoir du jour, en convention (W, M) : W = somme
                // des poids / p̂ (le « ÷ M » du MIS-RIS vit déjà dans
                // chaque dénominateur), M = la confiance (les candidats
                // que ce réservoir résume).
                var r_w = 0.0;
                if r_s.p_hat > 0.0 {
                    r_w = w_sum / r_s.p_hat;
                }
                var r_m = f32(m_candidates);
                let restir_on = bounce == 0u && (u.restir & 1u) != 0u;
                // L'historique ne s'applique qu'aux surfaces à dominante
                // DIFFUSE. Sur un métal poli, la cible p̂ est une aiguille
                // (le lobe GGX) : chaque pixel figerait SON point brillant
                // — des paillettes stables, vues sur les pylônes — et
                // « les lobes étroits limitent radicalement les voisins
                // utiles » (ibid.). Tirage frais par frame.
                let temporal = restir_on && p_spec < 0.5;
                // VISIBILITY REUSE À LA NAISSANCE (Bitterli et al. 2020) :
                // le candidat frais paie UN rayon d'ombre AVANT d'entrer
                // en mémoire — occlus, son poids tombe à zéro et il ne
                // gagnera ni la fusion ni la page de demain. Sans ça, un
                // pixel dont la lampe dominante est masquée (mur derrière
                // un pilier) élit cette lampe frame après frame : le point
                // frais re-flotte SUR la lampe élue, mais si la LAMPE
                // entière est invisible, le pixel reste noir toute sa
                // mémoire — les points noirs collants des captures, que
                // DLSS répand en plaques (collance 39 %, grain ×1,44 à
                // travers DLSS, mesurés sonde spawn). Testé à la naissance,
                // chaque échantillon ne paie sa visibilité qu'UNE fois :
                // pas la rétroaction du kill à l'ombrage (+7,6 %, mesuré),
                // où survivre k frames exigeait k rayons d'ombre gagnants.
                // La mémoire converge alors vers la lampe secondaire qui
                // VOIT le pixel, et l'éclairage se stabilise au bon
                // niveau au lieu d'alterner noir incrusté / étincelle.
                if temporal && r_s.p_hat > 0.0 && r_w > 0.0
                    && occluded_within(
                        p + n * SHADOW_BIAS,
                        r_s.dir,
                        r_s.dist - 2.0 * SHADOW_BIAS,
                    )
                {
                    r_w = 0.0;
                }

                // RÉUTILISATION SPATIO-TEMPORELLE (ReSTIR, la recette
                // complète de Wyman & Panteleev) : DEUX taps dans la page
                // d'hier — ce point reprojeté (temporel), et un voisin au
                // hasard autour (spatial, le « filtre stochastique » qui
                // dissout le bruit figé que le débruiteur prenait pour du
                // signal). La fusion utilise les poids MIS DE TALBOT :
                // chaque échantillon est pesé par la part de SON domaine
                // dans le mélange, évaluée par la cible géométrique p̃ au
                // point de CHAQUE domaine — le point d'un tap se
                // reconstruit depuis son réservoir (rayon caméra d'hier ×
                // distance stockée). Des poids constants violaient la
                // couverture (« ce voisin n'aurait jamais pu produire cet
                // échantillon ») : −3,9 %, mesuré, avant de lire le papier.
                if temporal && prev_px.x >= 0 && (u.restir & 2u) == 0u {
                    // La page d'hier commence à l'autre moitié du buffer.
                    let npix = u.size.x * u.size.y;
                    let read_base = select(npix, 0u, (u.frame_index & 1u) == 1u);

                    // Les entrées de la fusion : domaine (point, normale,
                    // confiance) + échantillon (lampe, uv, W, p̂ rejoué au
                    // point courant). L'entrée 0 est le réservoir FRAIS.
                    var dom_x: array<vec3f, 3>;
                    var dom_n: array<vec3f, 3>;
                    var dom_m: array<f32, 3>;
                    var in_s: array<LightSample, 3>;
                    var in_li: array<u32, 3>;
                    var in_uv: array<vec2f, 3>;
                    var in_w: array<f32, 3>;
                    dom_x[0] = p;
                    dom_n[0] = n;
                    // Le domaine frais garde sa confiance M = 6 MÊME tué
                    // à la naissance : masquer ses échecs (M = 0 quand il
                    // meurt) cache à la fusion que presque toute la masse
                    // p̂ est occludée ici — mesuré +10,1 % de luminance
                    // (la même signature que le feedback du tap spatial).
                    // Dans les zones presque entièrement masquées, il
                    // reste une VARIANCE basse fréquence (rares survivants
                    // frais au W gonflé par la masse occludée, plaque
                    // d'une tuile sur la carte de chaleur) — ni le plafond
                    // ×2 ni l'ombrage au point mémoire ne l'ont bougée,
                    // mesurés : c'est le partage SPATIAL des réservoirs
                    // qui la résoudra (le voisin tient déjà la lampe
                    // visible), pas un réglage du temporel.
                    dom_m[0] = f32(m_candidates);
                    in_s[0] = r_s;
                    in_li[0] = r_li;
                    in_uv[0] = vec2f(r_lu, r_lv);
                    in_w[0] = r_w;
                    var count = 1u;
                    // UN tap ici : le temporel. L'étage SPATIAL vit dans
                    // sa propre passe (spatial_main, bit 2) qui apparie
                    // les réservoirs de la page du JOUR après le rendu —
                    // piocher un voisin dans la page d'HIER re-fusionnait
                    // des chaînes trans-frames comptées indépendantes
                    // (+10 % nu, +5,2 % avec la carte de duplication,
                    // mesurés) alors que l'architecture du papier fait sa
                    // réutilisation spatiale DANS la frame, par paires
                    // réciproques (ReSTIR PT Enhanced, §3).
                    for (var tap = 0u; tap < 1u; tap++) {
                        var px2 = prev_px;
                        if tap == 1u {
                            // Le tap SPATIAL : un voisin dans un disque
                            // autour du pixel reprojeté.
                            let ang = 6.2831853 * rand(state);
                            let rad = RESTIR_SPATIAL_RADIUS * sqrt(rand(state));
                            px2 += vec2i(vec2f(cos(ang), sin(ang)) * rad);
                        }
                        if px2.x < 0 || px2.y < 0
                            || px2.x >= i32(u.size.x) || px2.y >= i32(u.size.y)
                        {
                            continue;
                        }
                        let flat2 = u32(px2.y) * u.size.x + u32(px2.x);
                        let idx = read_base + flat2;
                        let prev = reservoirs[idx];
                        let p_w = prev.d0.y;
                        // Confiance BORNÉE (20 frames, la valeur du
                        // papier), et ADAPTATIVE : elle fond avec le taux
                        // de copies mesuré autour de ce réservoir (carte
                        // de duplication) — un échantillon déjà dupliqué
                        // sur ses voisins ne doit plus peser comme s'il
                        // était indépendant, c'est la boucle du +10 %.
                        // D^0,1 : la réduction mord dès les premières
                        // copies (α = 0,1 du papier), plancher 1 frame.
                        // Sans tap spatial la carte n'est pas entretenue
                        // (passe non lancée) : plafond plein. AVEC
                        // l'étage spatial, la mémoire de base est plus
                        // courte (10 frames) : chaque frame de mémoire
                        // re-compose les corrélations que les paires
                        // essaiment — chaîne plus courte, interaction
                        // plus faible.
                        let dscore = select(0.0, dup_map[flat2], (u.restir & 4u) != 0u);
                        let base_cap = select(20.0, 5.0, (u.restir & 4u) != 0u);
                        let cap = mix(base_cap, 1.0, pow(dscore, 0.1));
                        let p_m = min(prev.d0.z, cap * f32(u.ris_candidates));
                        let p_li = u32(prev.d0.w + 0.5);
                        if p_m <= 0.0 || p_w <= 0.0 || p_li >= u.light_count {
                            continue;
                        }
                        // Les HEURISTIQUES DE SIMILARITÉ (production) :
                        // même orientation (~25°), même profondeur
                        // (±10 %) — « les voisins qui apportent un grand
                        // biais apportent aussi un grand bruit ». Écarter
                        // sur les attributs du POINT ne biaise pas, et ça
                        // valide aussi le temporel aux désocclusions.
                        if dot(n, prev.d1.xyz) < 0.906
                            || abs(prev.d1.w - hit.t) > 0.1 * hit.t
                        {
                            continue;
                        }
                        let p_uv = unpack2x16unorm(bitcast<u32>(prev.d0.x));
                        let s_prev = eval_light_sample(sp, p_li, p_uv.x, p_uv.y);
                        if s_prev.p_hat <= 0.0 {
                            continue;
                        }
                        // Le POINT du domaine source, reconstruit : le
                        // rayon de la caméra d'HIER à travers son pixel,
                        // long de la distance stockée.
                        let ndcx = (f32(px2.x) + 0.5) / f32(u.size.x) * 2.0 - 1.0;
                        let ndcy = 1.0 - (f32(px2.y) + 0.5) / f32(u.size.y) * 2.0;
                        let dirp = normalize(u.prev_forward
                            + ndcx * u.prev_half_w * u.prev_right
                            + ndcy * u.prev_half_h * u.prev_up);
                        dom_x[count] = u.prev_eye + dirp * prev.d1.w;
                        dom_n[count] = prev.d1.xyz;
                        dom_m[count] = p_m;
                        in_s[count] = s_prev;
                        in_li[count] = p_li;
                        in_uv[count] = p_uv;
                        in_w[count] = p_w;
                        count += 1u;
                    }

                    // La fusion MIS : m_i = M_i·p̃_i(y_i) / Σ_k M_k·p̃_k(y_i),
                    // w_i = m_i × p̂(y_i) × W_i — et le réservoir garde un
                    // gagnant au prorata. Seule entrée (pas d'historique) :
                    // m = 1 et tout se réduit exactement au frais.
                    var w_merge = 0.0;
                    var win = 0u;
                    for (var i = 0u; i < count; i++) {
                        if in_s[i].p_hat <= 0.0 || in_w[i] <= 0.0 {
                            continue;
                        }
                        var denom = 0.0;
                        for (var k = 0u; k < count; k++) {
                            denom += dom_m[k]
                                * geom_target(dom_x[k], dom_n[k], in_li[i], in_uv[i]);
                        }
                        let m_i = dom_m[i]
                            * geom_target(dom_x[i], dom_n[i], in_li[i], in_uv[i])
                            / max(denom, 1e-12);
                        let w_i = m_i * in_s[i].p_hat * in_w[i];
                        w_merge += w_i;
                        if w_i > 0.0 && rand(state) * w_merge < w_i {
                            win = i;
                        }
                    }
                    r_s = in_s[win];
                    r_li = in_li[win];
                    r_lu = in_uv[win].x;
                    r_lv = in_uv[win].y;
                    r_m = dom_m[0] + select(0.0, dom_m[1], count > 1u)
                        + select(0.0, dom_m[2], count > 2u);
                    if r_s.p_hat > 0.0 {
                        r_w = w_merge / r_s.p_hat;
                    } else {
                        r_w = 0.0;
                    }
                }

                // Le rayon d'ombre, pour le seul survivant. Un gagnant
                // occlus contribue zéro — mais ICI son réservoir survit
                // tel quel : tuer à l'ombrage conditionne l'historique
                // sur la visibilité à CHAQUE frame (survivre k frames =
                // gagner k rayons d'ombre), et c'est un vrai biais —
                // mesuré à +7,6 % de luminance (tuer W) et +6,1 % (tuer
                // M) sur la moyenne convergée. La visibilité ne se paie
                // qu'UNE fois par échantillon : à sa naissance, plus haut.
                if r_s.p_hat > 0.0 && r_w > 0.0 {
                    var shade = r_s;
                    var shade_scale = r_w;
                    if temporal {
                        // L'OMBRAGE RETIRE UN POINT FRAIS sur la lampe
                        // élue, à chaque frame. Le réservoir mémorise SON
                        // point (la chaîne n'y touche pas), mais briller
                        // avec lui FIGEAIT aussi le rayon d'ombre : un
                        // gagnant occlus = un pixel noir incrusté toute
                        // sa mémoire, une pénombre = un motif stable — le
                        // poivre-et-sel que le débruiteur garde, vu à
                        // l'écran. Avec un point frais, la MAGNITUDE
                        // reste celle, stable, du réservoir (W × p̂ se
                        // conserve : le ratio p̂mémoire/p̂frais
                        // renormalise), mais visibilité et pénombre
                        // RE-FLOTTENT frame après frame — le bruit que
                        // DLSS fond. Prix : les pénombres se moyennent
                        // sur le panneau (léger adoucissement).
                        let fu = rand(state);
                        let fv = rand(state);
                        let s2 = eval_light_sample(sp, r_li, fu, fv);
                        if s2.p_hat > 0.0 {
                            shade = s2;
                            shade_scale = r_w * r_s.p_hat / s2.p_hat;
                        }
                    }
                    if !occluded_within(
                        p + n * SHADOW_BIAS,
                        shade.dir,
                        shade.dist - 2.0 * SHADOW_BIAS,
                    ) {
                        radiance += throughput * shade.contrib * shade_scale;
                    }
                    // Un gagnant occlus contribue zéro, et son réservoir
                    // survit TEL QUEL — l'échantillon a déjà payé sa
                    // visibilité une fois, à sa naissance ; la re-payer
                    // ici serait le biais mesuré (+7,6 % / +6,1 %).
                }
                // Même hors merge (surface spéculaire), on écrit le
                // réservoir FRAIS : la page du jour ne garde jamais de
                // données périmées pour le pixel voisin de demain. La
                // normale et la distance partent avec — les heuristiques
                // de similarité de demain jugeront sur pièces.
                if restir_on {
                    reservoirs[res_write] = Reservoir(
                        vec4f(
                            bitcast<f32>(pack2x16unorm(vec2f(r_lu, r_lv))),
                            r_w,
                            r_m,
                            f32(r_li),
                        ),
                        vec4f(n, hit.t),
                    );
                }
            }
        }

        // Le rebond : couche spéculaire ou couche diffuse, tirée au sort.
        if rand(state) < p_spec {
            // La couche spéculaire, en GGX. On tire une micro-normale
            // visible, le rayon s'y réfléchit, et l'estimateur se réduit
            // à G2/G1 — tout le reste (D, la pdf, le cosinus) s'annule
            // exactement, c'est le cadeau de l'échantillonnage VNDF.
            let hl = sample_ggx_vndf(vl, alpha, rand(state), rand(state));
            let ll = reflect(-vl, hl);
            if ll.z <= 0.0 {
                dead = true; // réfléchi SOUS la surface : le chemin meurt là
                break;
            }
            // Le Fresnel se prend sur la MICRO-normale, pas sur celle de
            // la surface : c'est elle que le rayon voit réellement.
            let f_h = fresnel_schlick(f0, max(dot(vl, hl), 0.0));
            let lam_v = smith_lambda(vl, alpha);
            let lam_l = smith_lambda(ll, alpha);
            let g2_over_g1 = (1.0 + lam_v) / (1.0 + lam_v + lam_l);
            throughput *= f_h * g2_over_g1 * ms_compensation(f_h, vl.z, hit.roughness)
                / p_spec;
            // La pdf de CE tirage — celle que le MIS opposera à la lampe
            // si ce rayon en touche une.
            prev_pdf = p_spec * ggx_vndf_pdf(vl, ll, alpha);
            rd = normalize(to_local * ll);
            // Un reflet flou étale le chemin ; un reflet net (le même
            // seuil que le guide de mouvement des reflets) le garde vu.
            if hit.roughness > 0.4 {
                sharp_chain = false;
            }
        } else {
            // Couche diffuse. La pondération de couche (1 − F) et la
            // probabilité de tirage (1 − p_spec) s'annulent quand la
            // seconde n'est pas bornée — d'où le simple `albedo`.
            throughput *= albedo * ((vec3f(1.0) - fresnel) / max(1.0 - p_spec, 1e-4));
            prev_pdf = -2.0; // diffus : l'impact direct d'une lampe vaudra 0
            rd = cosine_hemisphere(n, state);
            sharp_chain = false;
        }
        ro = p + n * SHADOW_BIAS;

        // La roulette russe : un chemin est tué au hasard — et les
        // survivants amplifiés d'autant. L'espérance est EXACTE : on coupe
        // le calcul sans perdre d'énergie, en ajoutant un peu de variance.
        if u.furnace != 0u {
            // Four blanc : survie fixe élevée après 8 rebonds.
            if bounce >= 8u {
                if rand(state) > 0.95 {
                    break;
                }
                throughput /= 0.95;
            }
        } else if bounce >= 1u {
            // Temps réel : la survie suit l'énergie restante — un chemin
            // qui ne transporte presque plus rien meurt vite. Le facteur
            // 0.75 durcit la roulette : plus de bruit par image, mais le
            // débruiteur s'en charge — et chaque rebond économisé se paie
            // en fps. Toujours sans biais : les survivants compensent.
            let p_survive = clamp(
                0.75 * max(throughput.r, max(throughput.g, throughput.b)),
                0.05,
                0.90,
            );
            if rand(state) >= p_survive {
                break;
            }
            throughput /= p_survive;
        }
    }
    // Fin de SEGMENT — les DÉPÔTS du cache, MAINTENANT : pour chaque
    // sommet du carnet, ce que le chemin a rapporté APRÈS lui, ramené à
    // son throughput — un estimateur sans biais de la radiance sortante
    // du sommet (la roulette russe est déjà dans les contributions,
    // l'espérance tient). Déposer PAR SEGMENT est vital : la branche
    // reflet du split n'est PAS la suite de ces sommets — comptée dans
    // leur suffixe, elle inventerait de l'énergie dans le cache. Canal
    // à throughput nul : rien à dire, on dépose zéro.
    for (var k = 0u; k < cv_count; k++) {
        let suffix = radiance - cv_snap[k];
        let t = max(cv_thr[k], vec3f(1e-6));
        cache_deposit(
            cv_pos[k],
            cv_nrm[k],
            select(suffix / t, vec3f(0.0), cv_thr[k] < vec3f(1e-6)),
        );
    }
    cv_count = 0u;
    if !split_valid {
        break;
    }
    // Le segment 2 : la branche REFLET de l'eau, depuis ses registres.
    // Il démarre à bounce = 1 — le reflet est déjà un rebond : pas de
    // ReSTIR ni de M = 6 (le domaine du réservoir de ce pixel est la
    // surface de l'eau, pas ce que son reflet touche), roulette russe
    // active dès le premier impact, APRÈS son éclairage direct.
    ro = split_ro;
    rd = split_rd;
    throughput = split_thr;
    sharp_chain = true; // le reflet de l'eau est une image, lui aussi
    prev_pdf = -1.0; // rebond delta : un impact direct de lampe compte plein
    escaped = false;
    seg_start = 1u;
    split_valid = false;
    } // fin des segments

    if u.furnace == 2u && !dead && !escaped {
        // Après l'unique rebond mesuré, le ciel blanc uniforme. Ce qui
        // reste dans `throughput` EST le rendement du lobe : 1 = parfait.
        // (Sauf si le chemin s'est échappé : le ciel est déjà compté.)
        radiance += throughput;
    }
    return radiance;
}

// Projette un point du monde en coordonnées de PIXEL (le repère que
// veulent les motion vectors de DLSS).
fn screen_pos(world: vec3f) -> vec2f {
    let dir = world - u.eye;
    let z = max(dot(dir, u.forward), 1e-4);
    let x_ndc = dot(dir, u.right) / (z * u.half_w);
    let y_ndc = dot(dir, u.up) / (z * u.half_h);
    return vec2f(
        (x_ndc + 1.0) * 0.5 * f32(u.size.x),
        (1.0 - y_ndc) * 0.5 * f32(u.size.y),
    );
}

// La même projection, avec la caméra d'HIER.
fn screen_pos_prev(world: vec3f) -> vec2f {
    let dir = world - u.prev_eye;
    let z = max(dot(dir, u.prev_forward), 1e-4);
    let x_ndc = dot(dir, u.prev_right) / (z * u.prev_half_w);
    let y_ndc = dot(dir, u.prev_up) / (z * u.prev_half_h);
    return vec2f(
        (x_ndc + 1.0) * 0.5 * f32(u.size.x),
        (1.0 - y_ndc) * 0.5 * f32(u.size.y),
    );
}

// Compression des hautes lumières vers l'écran (courbe « ACES » approchée,
// la même famille que celle des appareils photo et des moteurs récents).
fn tonemap(x: vec3f) -> vec3f {
    let v = x * 0.8; // exposition
    return clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
}

// --------------------------------------------- vues de diagnostic ------

// Une couleur tranchée par entier, pour distinguer des voisins d'un coup
// d'œil. Deux indices consécutifs doivent donner des teintes ÉLOIGNÉES,
// sinon un maillage régulier se lit comme un dégradé.
fn hash_color(id: u32) -> vec3f {
    var h = id * 2654435761u;
    h ^= h >> 15u;
    h *= 2246822519u;
    h ^= h >> 13u;
    let r = f32((h >> 0u) & 255u) / 255.0;
    let g = f32((h >> 8u) & 255u) / 255.0;
    let b = f32((h >> 16u) & 255u) / 255.0;
    // On évite les couleurs trop sombres, illisibles sur fond noir.
    return 0.25 + 0.75 * vec3f(r, g, b);
}

// Bleu → vert → rouge, pour lire une grandeur scalaire.
fn heat(x: f32) -> vec3f {
    let t = clamp(x, 0.0, 1.0);
    return clamp(
        vec3f(3.0 * t - 1.4, 1.0 - abs(2.0 * t - 1.0) * 1.6, 1.4 - 3.0 * t),
        vec3f(0.0),
        vec3f(1.0),
    );
}

// La couleur d'un pixel dans une vue de diagnostic. Toutes court-circuitent
// l'éclairage : c'est la GÉOMÉTRIE et les matériaux qu'on inspecte, pas le
// transport de lumière.
// Le point d'impact, reconstruit depuis l'origine de la caméra.
fn ro_dbg(hit: Hit, rd: vec3f) -> vec3f {
    return u.eye + rd * hit.t;
}

// Le mouvement à l'écran de ce qu'un reflet NET montre (le guide
// « specular motion vectors » de DLSS Ray Reconstruction), en pixels,
// de la frame précédente vers celle-ci. `n` : la normale tournée vers
// l'œil ; `hit2` : ce que touche le rayon réfléchi (reflection_hit).
fn reflection_motion(prim: Hit, rd0: vec3f, n: vec3f, hit2: Hit) -> vec2f {
    let surf = u.eye + rd0 * prim.t;
    let origin = surf + n * SHADOW_BIAS;
    let refl = reflect(rd0, n);
    // Ce que le reflet touche, aujourd'hui et hier. Le ciel est un point
    // à l'infini dans la direction réfléchie ; sol et décor n'ont pas de
    // position d'hier, ils sont immobiles.
    var seen = origin + refl * 1e5;
    var was = seen;
    if hit2.ok {
        seen = origin + refl * hit2.t;
        was = select(seen, hit2.prev_pos, hit2.prev_valid);
    }
    // Ce que le pixel montre n'est PAS l'objet mais son IMAGE dans le
    // miroir : le point symétrique de l'objet par rapport au plan de la
    // surface (pour un miroir plan, c'est le point sur le rayon caméra
    // prolongé de la longueur du reflet). C'est cette image-là que DLSS
    // doit suivre — son guide demande le mouvement des « géométries
    // virtuellement réfléchies ». Projeter l'objet lui-même (la version
    // d'avant) donnait le mouvement de l'objet vu en direct : faux dès que
    // la caméra bouge, le reflet nageait (mesuré par tests/mirror.rs :
    // pire que pas de guide du tout). Le plan d'hier passe par la position
    // d'hier de la surface ; sa rotation éventuelle est négligée.
    let surf_prev = select(surf, prim.prev_pos, prim.prev_valid);
    // (u.probe bit 9 : l'ancien calcul, pour l'A/B à travers DLSS —
    // l'objet lui-même, et le mouvement de la surface pour le ciel.)
    if (u.probe & 512u) != 0u {
        if !hit2.ok {
            return screen_pos_prev(surf_prev) - screen_pos(surf);
        }
        return screen_pos_prev(was) - screen_pos(seen);
    }
    let image = seen - 2.0 * dot(seen - surf, n) * n;
    let image_prev = was - 2.0 * dot(was - surf_prev, n) * n;
    return screen_pos_prev(image_prev) - screen_pos(image);
}

// Ce que touche le rayon réfléchi au point `prim` vu selon `rd0`.
fn reflection_hit(prim: Hit, rd0: vec3f, n: vec3f) -> Hit {
    return intersect_scene_alpha(u.eye + rd0 * prim.t + n * SHADOW_BIAS, reflect(rd0, n));
}

// Les guides MATIÈRE d'un impact pour le débruiteur : albédo diffus,
// albédo spéculaire, rugosité. `n` : la normale tournée vers d'où vient
// le rayon `rd`.
struct Guides {
    diffuse: vec3f,
    specular: vec3f,
    roughness: f32,
}

fn surface_guides(h: Hit, n: vec3f, rd: vec3f) -> Guides {
    var g: Guides;
    // Un métal n'a pas d'albédo diffus : sa couleur est celle de son
    // reflet. Le débruiteur doit le savoir, sinon il traite le reflet
    // comme du bruit sur une surface colorée.
    g.diffuse = h.albedo * (1.0 - h.metallic) * (1.0 - h.reflectivity);
    g.specular = mix(vec3f(h.reflectivity), h.albedo, h.metallic);
    // Une surface TRANSMISSIVE (verre, eau) : ce que le pixel montre est
    // un mélange reflet/derrière. Depuis le split de l'eau, ce mélange
    // est STABLE et ses proportions sont connues — le Fresnel exact de
    // l'incidence : F de reflet (spéculaire), (1 − F) de derrière teinté
    // (diffus). Le débruiteur reçoit les vraies parts au lieu d'un « tout
    // spéculaire » forfaitaire qui écrasait la couche minoritaire.
    if h.transmission > 0.5 {
        let f_w = fresnel_schlick(vec3f(0.04), max(dot(-rd, n), 0.0)).x;
        g.specular = vec3f(f_w);
        g.diffuse = h.albedo * (1.0 - f_w);
    }
    // Clampée : les triangles de LAMPE transportent leur aire dans ce
    // champ (pour le MIS) — le débruiteur n'a pas à la voir.
    g.roughness = clamp(h.roughness, 0.0, 1.0);
    // Une LAMPE : ses champs matière transportent l'INDEX (reflectivity)
    // et l'AIRE (roughness) pour le MIS — pas des albédos. Sans ce
    // garde-fou, le débruiteur recevait « albédo spéculaire = index »,
    // « rugosité = aire » : des guides absurdes sur chaque lanterne — et
    // des traînées de lumières au moindre mouvement (le saut d'Anthony).
    // Une lampe est de l'émission pure : sa CHROMATICITÉ en albédo diffus
    // (la démodulation reste stable), zéro spéculaire, rugosité pleine.
    if h.emission.r + h.emission.g + h.emission.b > 0.0 {
        let peak = max(h.emission.r, max(h.emission.g, h.emission.b));
        g.diffuse = h.emission / max(peak, 1e-4);
        g.specular = vec3f(0.0);
        g.roughness = 1.0;
    }
    return g;
}

// Ce qu'on voit À TRAVERS un verre : le trajet du rayon réfracté, suivi
// d'interface en interface (entrée, sortie, verre suivant…) jusqu'à la
// première surface qui n'est pas du verre — ou le ciel.
struct Through {
    // Le dernier impact (ok = false : le ciel), le rayon qui y mène.
    hit: Hit,
    ro: vec3f,
    rd: vec3f,
    // La longueur du trajet AVANT ce dernier segment, depuis l'œil.
    len: f32,
    // La teinte prise en traversant.
    tint: vec3f,
}

fn glass_through(prim: Hit, rd0: vec3f) -> Through {
    var t: Through;
    t.hit = prim;
    t.ro = u.eye;
    t.rd = rd0;
    t.len = 0.0;
    t.tint = vec3f(1.0);
    // 6 interfaces : un bloc en compte 2, deux blocs alignés 4 ; au-delà
    // le dernier verre touché tient lieu de surface.
    for (var k = 0; k < 6; k++) {
        let p = t.ro + t.rd * t.hit.t;
        t.len += t.hit.t;
        var n = t.hit.normal;
        let entering = dot(t.rd, n) < 0.0;
        if !entering {
            n = -n;
        }
        let refr = refract(t.rd, n, select(1.5, 1.0 / 1.5, entering));
        if dot(refr, refr) < 1e-8 {
            // Réflexion totale interne : le rayon reste dans le verre.
            t.rd = reflect(t.rd, n);
            t.ro = p + n * SHADOW_BIAS;
        } else {
            t.rd = normalize(refr);
            t.ro = p - n * SHADOW_BIAS;
            t.tint *= t.hit.albedo;
        }
        t.hit = intersect_scene_alpha(t.ro, t.rd);
        if !t.hit.ok || t.hit.transmission < 0.5 {
            break;
        }
    }
    return t;
}

// Le mouvement à l'écran de ce qu'on voit à travers un verre, en pixels,
// de la frame précédente vers celle-ci. L'image de l'objet est prise sur
// le rayon caméra, à la longueur du trajet réfracté (un verre plan décale
// l'image de moins que son épaisseur) ; si l'objet a bougé, son image
// bouge d'autant.
fn through_motion(t: Through, rd0: vec3f) -> vec2f {
    var total = t.len + 1e5; // le ciel : un point à l'infini
    var moved = vec3f(0.0);
    if t.hit.ok {
        total = t.len + t.hit.t;
        let seen = t.ro + t.rd * t.hit.t;
        moved = select(seen, t.hit.prev_pos, t.hit.prev_valid) - seen;
    }
    let image = u.eye + rd0 * total;
    return screen_pos_prev(image + moved) - screen_pos(image);
}

// Le VERRE (pas l'eau, qui garde son traitement) : transmission = 1.
fn is_glass(h: Hit) -> bool {
    return h.transmission > 0.5 && h.transmission < 1.5;
}

// La rugosité en dessous de laquelle un métal est un MIROIR pour le
// débruiteur (voir le remplacement de surface dans main) : le chrome
// poli (0,02) et le miroir (0) y sont, le cuivre (0,12) non.
const MIRROR_ROUGH_MAX: f32 = 0.05;

// Le reflet de ce point est-il assez NET pour avoir un mouvement propre
// (surface peu rugueuse et bien réfléchissante) ? Le seuil couvre le
// cube d'or (rugosité 0,35).
fn reflection_is_sharp(roughness: f32, specular: vec3f) -> bool {
    return roughness <= 0.4 && luminance(specular) > 0.1;
}

fn debug_color(hit: Hit, rd: vec3f) -> vec3f {
    if !hit.ok {
        return vec3f(0.02);
    }
    // Éclairage d'appoint, pour que le relief reste lisible.
    var n = hit.normal;
    if dot(n, rd) > 0.0 {
        n = -n;
    }
    let shade = 0.35 + 0.65 * max(dot(n, normalize(vec3f(0.4, 0.8, 0.45))), 0.0);

    switch u.debug_view {
        // 1 — le maillage. En ray tracing l'arête est gratuite : les
        // barycentriques disent déjà à quelle distance du bord on est.
        // L'épaisseur du trait est ramenée à la taille d'un PIXEL à cette
        // distance, sinon les triangles lointains virent au noir plein.
        case 1u: {
            if hit.prim_id < 0 {
                return vec3f(shade * 0.35);
            }
            let d = min(min(hit.bu, hit.bv), 1.0 - hit.bu - hit.bv);
            let tri = triangles[u32(hit.prim_id)];
            let area = 0.5 * length(cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
            let pixel = 2.0 * u.half_w * hit.t / f32(u.size.x);
            let width = clamp(pixel / max(sqrt(area), 1e-6), 0.002, 0.5);
            // Sous le pixel, un fil de fer n'a plus de sens : tout devient
            // arête et l'image vire à l'aplat. On efface donc le trait à
            // mesure qu'il déborde — la surface réapparaît, et la
            // saturation elle-même devient l'information (« ici, c'est
            // plus fin que l'écran »). La vue densité prend le relais.
            let fade = clamp(1.0 - width / 0.35, 0.0, 1.0);
            let fond = vec3f(shade * 0.35);
            return select(fond, mix(fond, vec3f(1.0, 0.85, 0.2), fade), d < width);
        }
        // 2 — la DENSITÉ : la taille du triangle touché, en échelle
        // logarithmique. Bleu = grand (peu de triangles), rouge = fin.
        // C'est la vue qui montre où la subdivision adaptative a dépensé
        // son budget.
        case 2u: {
            if hit.prim_id < 0 {
                return vec3f(0.1);
            }
            let tri = triangles[u32(hit.prim_id)];
            let area = 0.5 * length(cross(tri.v1 - tri.v0, tri.v2 - tri.v0));
            // De 1 mm² (rouge) à 1 m² (bleu).
            let x = (log2(max(area, 1e-9)) + 20.0) / 20.0;
            return heat(1.0 - x) * shade;
        }
        // 3 — les GROUPES de maillage : une couleur par AMAS de 128
        // triangles consécutifs À L'INTÉRIEUR de l'instance touchée
        // (le terrain émet ses cellules par blocs de 8×8 = 128
        // triangles exactement — des meshlets carrés, à la Nanite).
        // L'identité d'amas est arithmétique : (index − base)/128,
        // aucune table. Le sel par la base garde des couleurs
        // distinctes entre instances voisines. (Voies logicielles,
        // cuites : base = index → une couleur par triangle, repli.)
        case 3u: {
            if hit.prim_id < 0 {
                return vec3f(0.1);
            }
            let local = u32(hit.prim_id) - hit.group;
            return hash_color(hit.group + local / 128u) * shade;
        }
        case 4u: { return n * 0.5 + 0.5; }
        case 5u: {
            if hit.prim_id < 0 {
                return vec3f(0.1);
            }
            let tri = triangles[u32(hit.prim_id)];
            let w0 = 1.0 - hit.bu - hit.bv;
            let uv = tri.uv0 * w0 + tri.uv1 * hit.bu + tri.uv2 * hit.bv;
            return vec3f(fract(uv), 0.0);
        }
        case 6u: { return hit.albedo; }
        case 7u: { return heat(clamp(hit.roughness, 0.0, 1.0)); }
        // 8 — le mouvement de ce qui se REFLÈTE. Vert = le reflet bouge
        // (et le débruiteur doit le savoir), noir = rien de net à
        // refléter ici. Sur un miroir immobile devant une scène animée,
        // c'est vert alors que le motion vector de la surface est nul :
        // toute la raison d'être de ce second jeu de vecteurs.
        case 8u: {
            let m = reflection_motion(hit, rd, n, reflection_hit(hit, rd, n));
            return vec3f(min(abs(m.x) * 0.1, 1.0), min(length(m) * 0.1, 1.0), 0.0);
        }
        // 9 — le même mouvement, en CLAIR pour les tests : rouge et vert
        // = x et y en pixels (÷ 64, centrés sur 0,5), bleu = 1 là où le
        // reflet est net, donc là où ce guide part vraiment vers DLSS.
        case 9u: {
            // Un verre vu assez de face : c'est ce qu'on voit À TRAVERS
            // que le débruiteur suit (voir main).
            if is_glass(hit) && fresnel_schlick(vec3f(0.04), max(dot(-rd, n), 0.0)).x <= 0.5 {
                let t = glass_through(hit, rd);
                let m = through_motion(t, rd);
                // Bleu seulement là où le rayon ressort PARALLÈLE à son
                // entrée (il a traversé deux faces opposées). Près d'une
                // arête il sort par une face voisine : le bloc y fait
                // prisme, l'image y est tordue et son mouvement n'a pas
                // de formule simple — le guide y reste une approximation,
                // que les tests ne jugent pas.
                let straight = dot(t.rd, rd) > 0.995;
                return vec3f(
                    clamp(m / 64.0 + 0.5, vec2f(0.0), vec2f(1.0)),
                    select(0.0, 1.0, straight),
                );
            }
            let spec = mix(vec3f(hit.reflectivity), hit.albedo, hit.metallic);
            let lamp = hit.emission.r + hit.emission.g + hit.emission.b > 0.0;
            if lamp || hit.transmission > 0.5
                || !reflection_is_sharp(clamp(hit.roughness, 0.0, 1.0), spec) {
                return vec3f(0.5, 0.5, 0.0);
            }
            let m = reflection_motion(hit, rd, n, reflection_hit(hit, rd, n));
            return vec3f(clamp(m / 64.0 + 0.5, vec2f(0.0), vec2f(1.0)), 1.0);
        }
        // 10 — CE QUE le reflet montre, peint d'un DAMIER 3D : chaque
        // cube de 50 cm du monde reçoit une couleur tranchée, et le pixel
        // prend celle du cube que touche le rayon réfléchi (gris uni = le
        // ciel). Déterministe, sans bruit, et contrasté PARTOUT — même sur
        // le sable, où l'albédo ne dirait rien : avec la vue 9, de quoi
        // vérifier que le guide recolle bien le reflet d'une image sur la
        // suivante (tests/mirror.rs).
        case 10u: {
            var origin = ro_dbg(hit, rd) + n * SHADOW_BIAS;
            var refl = reflect(rd, n);
            var h2: Hit;
            if is_glass(hit) {
                // Le verre : le damier de ce qu'on voit à travers.
                let t = glass_through(hit, rd);
                origin = t.ro;
                refl = t.rd;
                h2 = t.hit;
            } else {
                h2 = intersect_scene_alpha(origin, refl);
            }
            if !h2.ok {
                return vec3f(0.5);
            }
            let cell = vec3i(floor((origin + refl * h2.t) / 0.5));
            let id = bitcast<u32>(cell.x) * 0x8da6b343u
                ^ bitcast<u32>(cell.y) * 0xd8163841u
                ^ bitcast<u32>(cell.z) * 0xcb1ab31fu;
            return hash_color(id);
        }
        default: { return vec3f(0.0); }
    }
}

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= u.size.x || gid.y >= u.size.y {
        return;
    }
    let pixel_index = gid.y * u.size.x + gid.x;
    // La graine : pixel + numéro d'image, brassés.
    var state = pixel_index * 9781u + u.frame_index * 26699u + 1u;

    // Le décalage sous-pixel imposé par DLSS. ATTENTION au sens : DLSS
    // annule ce décalage pour recombiner ses images — un signe inversé et
    // il le DOUBLE au lieu de l'annuler (image qui tremble). Convention
    // alignée sur Bevy (même auteur que dlss_wgpu) : le contenu se déplace
    // de +jitter.x vers la droite et +jitter.y vers le BAS de l'écran —
    // notre grille d'échantillonnage bouge donc à l'opposé sur les deux axes.
    let fjx = select(0.5, 0.5 - u.jitter.x, u.jitter_fixed == 1u);
    let fjy = select(0.5, 0.5 - u.jitter.y, u.jitter_fixed == 1u);

    // L'impact caméra du pixel, résolu UNE fois : le G-buffer s'en sert,
    // et en mode DLSS (jitter imposé → le chemin part du même rayon) le
    // premier rebond du chemin le réutilise au lieu de le retracer.
    let cx = (f32(gid.x) + fjx) / f32(u.size.x) * 2.0 - 1.0;
    let cy = 1.0 - (f32(gid.y) + fjy) / f32(u.size.y) * 2.0;
    let rd0 = normalize(u.forward + cx * u.half_w * u.right + cy * u.half_h * u.up);
    let prim = intersect_scene_alpha(u.eye, rd0);

    // Motion vector : le point touché sait où il était HIER (prev_pos,
    // résolu par la traversée, transformations d'instance comprises).
    // Calculé AVANT le chemin : la réutilisation temporelle de ReSTIR
    // reprojette le réservoir d'hier avec — le G-buffer le range ensuite.
    var mv = vec2f(0.0);
    if prim.ok && prim.prev_valid {
        let cur_pos = u.eye + rd0 * prim.t;
        mv = screen_pos_prev(prim.prev_pos) - screen_pos(cur_pos);
    } else if prim.ok {
        // Le sol : immobile — le mouvement vient de la caméra.
        let cur_pos = u.eye + rd0 * prim.t;
        mv = screen_pos_prev(cur_pos) - screen_pos(cur_pos);
    } else {
        // Le CIEL. « C'est juste une image » — justement : un motion
        // vector nul dit au débruiteur « ce pixel n'a pas bougé »,
        // alors qu'en tournant la caméra la skybox défile à l'écran.
        // DLSS mélangeait donc chaque pixel de ciel avec l'historique
        // d'un AUTRE point du ciel : la traînée. Le ciel est un point
        // à l'infini : on projette un point très loin sur le rayon —
        // la rotation compte, la translation devient négligeable.
        let far_pos = u.eye + rd0 * 1e6;
        mv = screen_pos_prev(far_pos) - screen_pos(far_pos);
    }

    // Les deux pages du réservoir ReSTIR : on écrit celle du jour
    // (parité de la frame), on lit celle d'hier — au pixel où CE point
    // de surface se trouvait, dit le motion vector.
    let npix = u.size.x * u.size.y;
    let parity = u.frame_index & 1u;
    let res_write = select(pixel_index, pixel_index + npix, parity == 1u);
    var prev_px = vec2i(-1, -1);
    if (u.restir & 1u) != 0u {
        let prev_f = vec2f(f32(gid.x) + 0.5, f32(gid.y) + 0.5) + mv;
        let pxp = vec2i(floor(prev_f));
        if pxp.x >= 0 && pxp.y >= 0 && pxp.x < i32(u.size.x) && pxp.y < i32(u.size.y) {
            prev_px = pxp;
        }
    }

    var sample_sum = vec3f(0.0);
    for (var s = 0u; s < u.samples_per_frame; s++) {
        // Le rayon part d'un point décalé DANS le pixel (pas son centre) :
        // aléatoire pour l'accumulation (anti-aliasing gratuit), ou imposé
        // par DLSS qui a besoin de connaître le décalage exact.
        var jx = rand(&state);
        var jy = rand(&state);
        if u.jitter_fixed == 1u {
            jx = fjx;
            jy = fjy;
        }
        let px = (f32(gid.x) + jx) / f32(u.size.x) * 2.0 - 1.0;
        let py = 1.0 - (f32(gid.y) + jy) / f32(u.size.y) * 2.0;
        let rd = normalize(u.forward + px * u.half_w * u.right + py * u.half_h * u.up);
        // Seul le premier échantillon touche le réservoir (en temps réel
        // il n'y en a qu'un).
        let read = select(vec2i(-1, -1), prev_px, s == 0u);
        sample_sum += trace_path(u.eye, rd, &state, prim, u.jitter_fixed == 1u, res_write, read);
    }
    // Le SOLEIL DANS L'AIR des premiers mètres (voir near_sun) : bruité,
    // il entre dans l'image que DLSS débruite — pas dans la couche de
    // brume posée par-dessus. Divisé par la transmittance du pixel, que
    // la pose de la brume remultipliera.
    if u.fog_grid == 1u {
        let t = select(1e30, prim.t, prim.ok);
        let ns = near_sun(gid, rd0, t, &state);
        let tr = max(fog_grid_at(gid, min(t, u.fog_grid_far)).a, 0.05);
        sample_sum += ns / tr * f32(u.samples_per_frame);
    }

    // Le G-buffer pour DLSS : ce que le premier impact révèle de la
    // surface. Profondeur, motion vectors (le déplacement écran du point
    // touché depuis la frame précédente), normale+rugosité, albedos.
    {
        let px = vec2i(i32(gid.x), i32(gid.y));

        // Profondeur : linéaire (distance le long de l'axe caméra) pour
        // Ray Reconstruction, ou repliée en [0,1] pour Super Resolution.
        var view_z = u.far;
        if prim.ok {
            view_z = clamp(prim.t * dot(rd0, u.forward), u.near, u.far);
        }
        var depth = (u.far * (view_z - u.near)) / (view_z * (u.far - u.near));
        if u.depth_linear == 1u {
            depth = view_z;
        }
        textureStore(out_depth, px, vec4f(depth, 0.0, 0.0, 0.0));

        // Motion vectors : calculés en tête de main() (la reprojection
        // des réservoirs ReSTIR en avait besoin avant le chemin).
        textureStore(out_mv, px, vec4f(mv, 0.0, 0.0));

        // Normale + rugosité, albedos : les guides du débruiteur.
        // La rugosité est désormais la VRAIE rugosité du matériau — le
        // débruiteur ne prendra plus un reflet net pour du bruit.
        var n = vec3f(0.0);
        var diffuse = vec3f(0.0);
        var specular = vec3f(0.0);
        var roughness = 1.0;
        if prim.ok {
            n = prim.normal;
            if dot(n, rd0) > 0.0 {
                n = -n;
            }
            let g = surface_guides(prim, n, rd0);
            diffuse = g.diffuse;
            specular = g.specular;
            roughness = g.roughness;
        }
        textureStore(out_normal_rough, px, vec4f(n, roughness));
        textureStore(out_diffuse, px, vec4f(diffuse, 1.0));
        textureStore(out_specular, px, vec4f(specular, 1.0));

        // Le mouvement DU REFLET. Un rayon de plus, dans la direction
        // spéculaire : ce qu'il touche est ce que le pixel montre
        // réellement, et c'est SON déplacement qui compte pour le
        // débruiteur, pas celui du miroir.
        //
        // On ne le calcule que là où le reflet est net (surface peu
        // rugueuse et bien réfléchissante). Ailleurs le reflet est si
        // flou qu'il n'a pas de mouvement propre identifiable, et le
        // motion vector de la surface reste le bon. Le seuil doit couvrir
        // le cube d'or (rugosité 0.35) : un `< 0.35` strict excluait
        // exactement le cas qui a motivé ce tampon.
        // Rayon tiré SEULEMENT si Ray Reconstruction consomme ce tampon
        // (depth_linear est son marqueur exact) : en SR, sans DLSS, au
        // banc ou en capture, c'était un rayon par pixel jeté au vent.
        var spec_mv = mv;
        if u.depth_linear == 1u && prim.ok && reflection_is_sharp(roughness, specular) {
            let hit2 = reflection_hit(prim, rd0, n);
            spec_mv = reflection_motion(prim, rd0, n, hit2);

            // Le REMPLACEMENT DE SURFACE des miroirs. Pour le débruiteur,
            // un miroir décrit par sa propre surface est une plaque
            // lisse et unie couverte d'un signal bruité : rien ne lui dit
            // où sont les bords, les textures, les objets du reflet — il
            // lisse tout (le reflet « flouté » d'Anthony, même caméra
            // posée). On lui décrit donc ce que le miroir MONTRE, comme
            // si la plaque était une fenêtre sur le monde reflété :
            // albédos et rugosité de l'objet reflété (teintés par le
            // miroir), sa normale retournée par le plan du miroir, la
            // profondeur de son image (trajet caméra → miroir → objet),
            // et le mouvement de cette image. Réservé aux métaux
            // quasi parfaits : dès que le reflet s'étale, la surface
            // elle-même redevient la bonne description.
            // (u.probe bit 10 : sans remplacement, pour l'A/B.)
            if prim.metallic > 0.5 && roughness <= MIRROR_ROUGH_MAX && (u.probe & 1024u) == 0u {
                let tint = specular;
                var m_n = vec3f(0.0);
                var m_g = Guides(vec3f(0.0), vec3f(0.0), 1.0);
                var m_z = u.far;
                if hit2.ok {
                    let refl = reflect(rd0, n);
                    var n2 = hit2.normal;
                    if dot(n2, refl) > 0.0 {
                        n2 = -n2;
                    }
                    let g2 = surface_guides(hit2, n2, refl);
                    m_g = Guides(g2.diffuse * tint, g2.specular * tint, g2.roughness);
                    m_n = n2 - 2.0 * dot(n2, n) * n;
                    m_z = clamp((prim.t + hit2.t) * dot(rd0, u.forward), u.near, u.far);
                }
                textureStore(out_depth, px, vec4f(m_z, 0.0, 0.0, 0.0));
                textureStore(out_mv, px, vec4f(spec_mv, 0.0, 0.0));
                textureStore(out_normal_rough, px, vec4f(m_n, m_g.roughness));
                textureStore(out_diffuse, px, vec4f(m_g.diffuse, 1.0));
                textureStore(out_specular, px, vec4f(m_g.specular, 1.0));
            }
        }
        // Le REMPLACEMENT DE SURFACE du verre, même idée que pour le
        // miroir : décrite par sa propre surface, une vitre est pour le
        // débruiteur une plaque unie dont le contenu change sans raison
        // dès que la caméra bouge — il jette son historique et met une
        // seconde à se reposer (la « transparence lente à se stabiliser »
        // d'Anthony). Un pixel de verre montre DEUX choses, et le
        // débruiteur n'accepte qu'UNE description : celle de la couche
        // qui domine. Vu assez de face (Fresnel ≤ 0,5), c'est ce qu'on
        // voit À TRAVERS — albédos de la surface derrière, teintés par le
        // verre, sa normale, la profondeur et le mouvement de son image ;
        // le reflet garde son propre guide de mouvement. En rasant, le
        // reflet domine : la description est celle du miroir.
        // (u.probe bit 13 : la vitre décrite par sa surface, pour l'A/B.)
        if u.depth_linear == 1u && prim.ok && is_glass(prim) && (u.probe & 8192u) == 0u {
            let f_w = fresnel_schlick(vec3f(0.04), max(dot(-rd0, n), 0.0)).x;
            let hit_r = reflection_hit(prim, rd0, n);
            spec_mv = reflection_motion(prim, rd0, n, hit_r);
            var g_n = vec3f(0.0);
            var g_m = Guides(vec3f(0.0), vec3f(0.0), roughness);
            var g_z = u.far;
            var g_mv = spec_mv;
            if f_w <= 0.5 {
                let t = glass_through(prim, rd0);
                g_mv = through_motion(t, rd0);
                g_m.specular = vec3f(f_w);
                if t.hit.ok {
                    var n2 = t.hit.normal;
                    if dot(n2, t.rd) > 0.0 {
                        n2 = -n2;
                    }
                    let g2 = surface_guides(t.hit, n2, t.rd);
                    let kept = t.tint * (1.0 - f_w);
                    g_m = Guides(g2.diffuse * kept, g2.specular * kept + f_w, g2.roughness);
                    g_n = n2;
                    g_z = clamp((t.len + t.hit.t) * dot(rd0, u.forward), u.near, u.far);
                }
            } else if hit_r.ok {
                let refl = reflect(rd0, n);
                var n2 = hit_r.normal;
                if dot(n2, refl) > 0.0 {
                    n2 = -n2;
                }
                let g2 = surface_guides(hit_r, n2, refl);
                g_m = Guides(g2.diffuse * f_w, g2.specular * f_w, g2.roughness);
                g_n = n2 - 2.0 * dot(n2, n) * n;
                g_z = clamp((prim.t + hit_r.t) * dot(rd0, u.forward), u.near, u.far);
            }
            textureStore(out_depth, px, vec4f(g_z, 0.0, 0.0, 0.0));
            textureStore(out_mv, px, vec4f(g_mv, 0.0, 0.0));
            textureStore(out_normal_rough, px, vec4f(g_n, g_m.roughness));
            textureStore(out_diffuse, px, vec4f(g_m.diffuse, 1.0));
            textureStore(out_specular, px, vec4f(g_m.specular, 1.0));
        }
        textureStore(out_spec_mv, px, vec4f(spec_mv, 0.0, 0.0));

        // Une vue de diagnostic remplace l'image : elle est DÉTERMINISTE
        // (aucun échantillonnage), donc ni accumulation ni tone mapping.
        // On alimente quand même l'accumulateur, pour que le retour au
        // mode normal reparte d'une base propre.
        if u.debug_view != 0u {
            let c = debug_color(prim, rd0);
            accum[pixel_index] = vec4f(c, 1.0);
            textureStore(out_hdr, px, vec4f(c, 1.0));
            textureStore(out_tex, px, vec4f(c, 1.0));
            return;
        }
    }

    // Accumulation : rgb = somme, a = nombre d'échantillons.
    var total = vec4f(sample_sum, f32(u.samples_per_frame));
    if u.reset == 0u {
        total += accum[pixel_index];
    }
    accum[pixel_index] = total;

    var mean = total.rgb / max(total.a, 1.0);
    // La BRUME du rayon caméra : jusqu'à la première surface (ou à
    // l'infini pour le ciel). Avec DLSS-RR, elle part par l'entrée
    // transparence — DLSS débruite les surfaces SANS elle, puis la pose
    // par-dessus. Sinon, on la mélange ici. (L'accumulateur garde la
    // surface seule : la brume est déterministe, rien à moyenner.)
    {
        var fs = fog_segment(u.eye, rd0, select(1e30, prim.t, prim.ok));
        if u.fog_grid == 1u {
            // La GRILLE : la brume jusqu'à la surface (ou jusqu'au bout de
            // la grille), lue dans le cumul à la profondeur du pixel. Au-
            // delà de la grille, la brume lisse de l'étape 1.
            let t = select(1e30, prim.t, prim.ok);
            let g = fog_grid_at(gid, min(t, u.fog_grid_far));
            var inscatter = g.rgb;
            var trans = clamp(g.a, 0.0, 1.0);
            if t > u.fog_grid_far {
                let rest = fog_segment(u.eye + rd0 * u.fog_grid_far, rd0, t - u.fog_grid_far);
                inscatter += trans * rest.inscatter;
                trans *= rest.transmittance;
            }
            fs.inscatter = inscatter;
            fs.transmittance = trans;
        }
        let alpha = 1.0 - fs.transmittance;
        if u.fog_overlay == 1u {
            textureStore(out_fog, vec2i(i32(gid.x), i32(gid.y)), vec4f(fs.inscatter, alpha));
        } else {
            mean = mean * fs.transmittance + fs.inscatter;
        }
    }
    // La version linéaire HDR (pré-tone mapping) : c'est elle que DLSS
    // veut. ÉCRÊTÉE à 12 : une lampe non bornée (émission jusqu'à 28)
    // laisse des COMÈTES dans l'historique du débruiteur dès que la
    // caméra bouge devant un fond sombre et lointain (le ciel — vu au
    // saut, sonde dump_traine_dlss). Le tone mapping sature bien avant
    // 12 : l'écrêtage est invisible à l'image, seule l'énergie que le
    // débruiteur traîne disparaît. L'accumulateur, lui, garde le brut —
    // les mesures des tests ne passent pas par ici.
    textureStore(
        out_hdr,
        vec2i(i32(gid.x), i32(gid.y)),
        vec4f(min(mean, vec3f(12.0)), 1.0),
    );
    // Le four blanc se mesure en linéaire, et à MI-ÉCHELLE (×0.5) : le
    // bruit de la roulette russe oscille autour de 1.0, et un clamp à 1.0
    // couperait sa moitié haute — perte d'énergie fantôme dans la mesure
    // elle-même. À 0.5, rien n'écrête ; le test re-multiplie par 2.
    let out = select(tonemap(mean), clamp(mean * 0.5, vec3f(0.0), vec3f(1.0)), u.furnace != 0u);
    textureStore(out_tex, vec2i(i32(gid.x), i32(gid.y)), vec4f(out, 1.0));
}

// La passe de DUPLICATION (avant le rendu) : pour chaque pixel de la
// page d'HIER — celle que la fusion du jour va lire — compter les
// voisins du 17×17 qui portent une COPIE de son échantillon (même lampe,
// mêmes bits d'uv : la réutilisation copie l'échantillon tel quel).
// Le score D ∈ [0,1] nourrit le plafond de confiance adaptatif de la
// fusion : cCap = lerp(défaut, 1, D^0,1) — ReSTIR PT Enhanced, §5.
// Sans copies (D = 0), la carte est inerte et le plafond reste plein.
@compute @workgroup_size(8, 8)
fn dedup_main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= u.size.x || gid.y >= u.size.y {
        return;
    }
    let pixel_index = gid.y * u.size.x + gid.x;
    if (u.restir & 4u) == 0u {
        dup_map[pixel_index] = 0.0;
        return;
    }
    let npix = u.size.x * u.size.y;
    let read_base = select(npix, 0u, (u.frame_index & 1u) == 1u);
    let center = reservoirs[read_base + pixel_index];
    if center.d0.y <= 0.0 || center.d0.z <= 0.0 {
        dup_map[pixel_index] = 0.0;
        return;
    }
    let key_uv = bitcast<u32>(center.d0.x);
    let key_li = u32(center.d0.w + 0.5);
    // ÉCHANTILLONNAGE au pas de 2 : 81 taps couvrent la même fenêtre
    // 17×17 que les 289 d'origine — D est une FRACTION de voisins
    // porteurs de copie, le sous-échantillonnage en est un estimateur
    // sans biais, et cCap ne le lit qu'à la puissance 0,1. Mesuré à la
    // topbar : la passe pesait 2,5 ms sur 18 — plus que l'étage spatial
    // entier, pour une carte de confiance.
    var copies = 0u;
    for (var dy = -8; dy <= 8; dy += 2) {
        for (var dx = -8; dx <= 8; dx += 2) {
            if dx == 0 && dy == 0 {
                continue;
            }
            let px = vec2i(i32(gid.x) + dx, i32(gid.y) + dy);
            if px.x < 0 || px.y < 0 || px.x >= i32(u.size.x) || px.y >= i32(u.size.y) {
                continue;
            }
            let r = reservoirs[read_base + u32(px.y) * u.size.x + u32(px.x)];
            if r.d0.y > 0.0
                && bitcast<u32>(r.d0.x) == key_uv
                && u32(r.d0.w + 0.5) == key_li
            {
                copies++;
            }
        }
    }
    dup_map[pixel_index] = f32(copies) / 80.0;
}

// ------------------------------------------------- l'étage spatial ------
//
// La passe SPATIALE (après le rendu, bit 2) : la réutilisation entre
// pixels de la MÊME frame, en GATHER par pixel avec un voisin CHOISI —
// la sélection de voisins guidée par COMPATIBILITÉ (Junkins, Kettunen,
// Lin, Ramamoorthi, Wyman — HPG 2026, best paper) : K candidats dans
// le disque de réutilisation, un score de compatibilité GÉOMÉTRIQUE
// chacun — position et normale, JAMAIS l'échantillon : la sélection
// reste indépendante des valeurs portées, l'estimateur reste sans
// biais — et UN voisin tiré au poids (réservoir pondéré, A-Chao).
//
// Remplace le schéma involutif (paires réciproques, offset GLOBAL par
// frame, ReSTIR PT Enhanced §3) : il gaspillait sa frame entière
// quand la paire tombait sur une garde binaire (bords : ~rien à
// fusionner), et corrélait TOUS les pixels au même décalage. Son A/B
// du jour, sonde spawn via DLSS-RR : grain relatif 99 %, papillotement
// 171 % — et sa variante « deux fusions par frame » essayée puis
// retirée (grain 99 % inchangé, papillotement 192 %).
//
// Écritures : le gather LIT la page du JOUR et ÉCRIT la page d'HIER
// (déjà consommée par le rendu — un scratch gratuit), la passe de
// recopie la remet dans la page du jour. Sans ce détour, lire le
// réservoir d'un voisin pendant qu'un autre thread l'écrit déchire
// les 32 octets.
//
// La fusion : MIS de Talbot par paire, cible GÉOMÉTRIQUE p̃ seule
// (cosinus, émission, aire, portée, 1/d² — pas de BRDF) : tout vient
// des réservoirs (le point se reconstruit par le rayon caméra × la
// distance stockée), aucune lecture de G-buffer. Le domaine étranger
// du dénominateur (p̃_B de l'échantillon propre) s'évalue SANS rayon
// de visibilité — l'involution l'avait « gratuit » par réciprocité,
// ici il coûterait un 2ᵉ rayon ; c'est un choix de cible du domaine
// étranger, pas un biais. Le résultat n'éclaire pas la frame
// courante : il nourrit le tap temporel de la SUIVANTE.
@compute @workgroup_size(8, 8)
fn spatial_main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= u.size.x || gid.y >= u.size.y {
        return;
    }
    if (u.restir & 4u) == 0u {
        return;
    }
    let a = vec2i(gid.xy);
    let npix = u.size.x * u.size.y;
    let base = select(0u, npix, (u.frame_index & 1u) == 1u);
    let scratch = npix - base;
    let pi = u32(a.y) * u.size.x + u32(a.x);
    let ra = reservoirs[base + pi];
    // Réservoir invalide (ciel, spéculaire, lampe renumérotée) :
    // recopié tel quel, la passe de recopie le rapportera.
    if ra.d0.y <= 0.0 || ra.d0.z <= 0.0 || u32(ra.d0.w + 0.5) >= u.light_count {
        reservoirs[scratch + pi] = ra;
        return;
    }
    let xa = u.eye + camera_ray(a) * ra.d1.w;
    // Le CHOIX du voisin : 8 candidats dans le disque 1-8 px, score
    // exp(−|Δx|/s) × (n·n')⁸ avec s l'empreinte MONDE du disque à
    // cette profondeur (l'échelle du papier). Pas de garde binaire :
    // un candidat incompatible pèse ~0, un pixel de bord trouve quand
    // même le voisin qui lui ressemble.
    var state = pi * 9781u + u.frame_index * 6151u + 33u;
    let scale = max(16.0 * u.half_h / f32(u.size.y) * ra.d1.w, 1e-3);
    var sel_sum = 0.0;
    var rb = ra;
    var b = a;
    for (var k = 0u; k < 8u; k++) {
        let rr = 1.0 + 7.0 * sqrt(rand(&state));
        let ph = 6.2831853 * rand(&state);
        let o = vec2i(i32(round(cos(ph) * rr)), i32(round(sin(ph) * rr)));
        let c = a + o;
        if (o.x == 0 && o.y == 0)
            || c.x < 0 || c.y < 0 || c.x >= i32(u.size.x) || c.y >= i32(u.size.y) {
            continue;
        }
        let rc = reservoirs[base + u32(c.y) * u.size.x + u32(c.x)];
        if rc.d0.y <= 0.0 || rc.d0.z <= 0.0 || u32(rc.d0.w + 0.5) >= u.light_count {
            continue;
        }
        let xc = u.eye + camera_ray(c) * rc.d1.w;
        let ns = max(dot(ra.d1.xyz, rc.d1.xyz), 0.0);
        let w = exp(-distance(xa, xc) / scale) * pow(ns, 8.0);
        if w <= 1e-6 {
            continue;
        }
        sel_sum += w;
        if rand(&state) * sel_sum < w {
            rb = rc;
            b = c;
        }
    }
    if sel_sum <= 0.0 || (b.x == a.x && b.y == a.y) {
        reservoirs[scratch + pi] = ra;
        return;
    }
    let li_a = u32(ra.d0.w + 0.5);
    let li_b = u32(rb.d0.w + 0.5);
    let xb = u.eye + camera_ray(b) * rb.d1.w;
    let uv_a = unpack2x16unorm(bitcast<u32>(ra.d0.x));
    let uv_b = unpack2x16unorm(bitcast<u32>(rb.d0.x));
    // Confiances bornées comme au temporel (plafond 20 frames).
    let cap = 20.0 * f32(u.ris_candidates);
    let ma = min(ra.d0.z, cap);
    let mb = min(rb.d0.z, cap);
    // Les quatre évaluations croisées de la cible géométrique.
    let pa_ya = geom_target(xa, ra.d1.xyz, li_a, uv_a);
    let pb_ya = geom_target(xb, rb.d1.xyz, li_a, uv_a);
    var pa_yb = geom_target(xa, ra.d1.xyz, li_b, uv_b);
    let pb_yb = geom_target(xb, rb.d1.xyz, li_b, uv_b);
    // La VISIBILITÉ de l'échantillon ENTRANT, payée ici comme à la
    // naissance : sans elle, la fusion croit que le voisin « aide »
    // même quand sa lampe est masquée depuis ce pixel (p̃ ignore
    // l'ombre) et le W gonfle de cette aide fantôme — +3,5 % mesuré
    // sans ces rayons. UN rayon, occlus ⇒ le candidat entrant ne pèse
    // rien (l'échantillon propre a déjà payé le sien à sa naissance,
    // on ne le re-teste pas : ce serait le biais du kill à l'ombrage).
    if pa_yb > 0.0 {
        let lightb = lights[li_b];
        let lpb = lightb.corner + lightb.edge1 * uv_b.x + lightb.edge2 * uv_b.y;
        let tob = lpb - xa;
        let db = length(tob);
        if occluded_within(xa + ra.d1.xyz * SHADOW_BIAS, tob / max(db, 1e-6), db - 2.0 * SHADOW_BIAS) {
            pa_yb = 0.0;
        }
    }
    // La fusion vue de A : son échantillon contre celui du voisin élu,
    // chacun pesé par la part de son domaine (m de Talbot), cible
    // évaluée en A. La confiance de sortie ne s'ADDITIONNE pas : les
    // deux réservoirs partagent des ancêtres via le temporel (oracle
    // sans historique : −1,1 %, fusion saine ; somme : +2,7 % — la
    // corrélation, pas la passe).
    let m_new = max(ma, mb);
    let w_own = ma * pa_ya / max(ma * pa_ya + mb * pb_ya, 1e-12) * pa_ya * ra.d0.y;
    let w_in = mb * pb_yb / max(ma * pa_yb + mb * pb_yb, 1e-12) * pa_yb * rb.d0.y;
    let w_sum = w_own + w_in;
    if w_sum <= 0.0 {
        reservoirs[scratch + pi] = ra;
        return;
    }
    var d0 = vec4f(ra.d0.x, w_sum / pa_ya, m_new, ra.d0.w);
    if rand(&state) * w_sum < w_in && pa_yb > 0.0 {
        d0 = vec4f(rb.d0.x, w_sum / pa_yb, m_new, rb.d0.w);
    }
    reservoirs[scratch + pi] = Reservoir(d0, ra.d1);
}

// La RECOPIE scratch → page du jour, après le gather. Dispatch séparé
// (une autre passe de calcul) : toutes les écritures du gather doivent
// être posées avant qu'on rapporte.
@compute @workgroup_size(8, 8)
fn spatial_copy_main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= u.size.x || gid.y >= u.size.y {
        return;
    }
    if (u.restir & 4u) == 0u {
        return;
    }
    let npix = u.size.x * u.size.y;
    let base = select(0u, npix, (u.frame_index & 1u) == 1u);
    let scratch = npix - base;
    let pi = gid.y * u.size.x + gid.x;
    reservoirs[base + pi] = reservoirs[scratch + pi];
}

// Le rayon caméra du JOUR à travers un pixel (centre) — la passe
// spatiale reconstruit les points d'ombrage avec.
fn camera_ray(px: vec2i) -> vec3f {
    let ndcx = (f32(px.x) + 0.5) / f32(u.size.x) * 2.0 - 1.0;
    let ndcy = 1.0 - (f32(px.y) + 0.5) / f32(u.size.y) * 2.0;
    return normalize(u.forward + ndcx * u.half_w * u.right + ndcy * u.half_h * u.up);
}

// La RÉSOLUTION du cache de radiance (avant le rendu) : replier les
// accumulateurs de la frame passée dans la valeur résolue (moyenne
// pondérée par le nombre d'échantillons, confiance plafonnée — une
// EMA dont le pas s'adapte : cellule jeune = grands pas, cellule mûre
// = lissage), remettre les accumulateurs à zéro, vieillir et ÉVICTER
// les cellules qui n'ont rien reçu depuis 300 frames (lumières ou
// géométrie changées, caméra partie ailleurs — la place se libère).
@compute @workgroup_size(256)
fn cache_resolve_main(@builtin(global_invocation_id) gid: vec3u) {
    let i = gid.x;
    if i >= CACHE_TABLE_SIZE {
        return;
    }
    if atomicLoad(&radiance_cache[i].tag) == 0u {
        return;
    }
    let n = atomicExchange(&radiance_cache[i].an, 0u);
    let r = atomicExchange(&radiance_cache[i].ar, 0u);
    let g = atomicExchange(&radiance_cache[i].ag, 0u);
    let b = atomicExchange(&radiance_cache[i].ab, 0u);
    if n == 0u {
        radiance_cache[i].age += 1u;
        if radiance_cache[i].age > 300u {
            atomicStore(&radiance_cache[i].tag, 0u);
            radiance_cache[i].packed_rg = 0u;
            radiance_cache[i].packed_bc = 0u;
            radiance_cache[i].age = 0u;
        }
        return;
    }
    let fresh = vec3f(f32(r), f32(g), f32(b)) / (1024.0 * f32(n));
    let rg = unpack2x16float(radiance_cache[i].packed_rg);
    let bc = unpack2x16float(radiance_cache[i].packed_bc);
    let old = vec3f(rg.x, rg.y, bc.x);
    let conf = bc.y;
    // Confiance plafonnée à 1024 échantillons : au-delà, l'EMA glisse
    // à pas constant — le cache suit les lumières qui bougent au lieu
    // de fossiliser sa première impression.
    let conf_new = min(conf + f32(n), 1024.0);
    let blended = mix(old, fresh, f32(n) / max(conf + f32(n), 1.0));
    radiance_cache[i].packed_rg = pack2x16float(blended.rg);
    radiance_cache[i].packed_bc = pack2x16float(vec2f(blended.b, conf_new));
    radiance_cache[i].age = 0u;
}
