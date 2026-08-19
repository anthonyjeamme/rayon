// Le raytracer v0 — volontairement simple et lent.
//
// C'est un COMPUTE shader : pas de triangles, pas de rastérisation. Le GPU
// lance ce programme une fois par pixel, et chaque invocation répond à la
// question : « qu'est-ce que ce pixel voit ? »
//
// Le principe tient en trois lignes :
//   1. lancer un rayon depuis l'œil à travers le pixel ;
//   2. trouver le PREMIER objet qu'il touche (le plus proche) ;
//   3. calculer la couleur en ce point : lumière directe ? ombre ? reflet ?
//
// Tout ce que la rastérisation obtient par des astuces (ombres, reflets)
// tombe ici naturellement : une ombre, c'est juste un rayon de plus vers
// la lampe ; un reflet, un rayon de plus qui rebondit.

struct RtUniforms {
    // La caméra, décomposée pour fabriquer les rayons :
    eye: vec3f,      time: f32,
    right: vec3f,    half_w: f32,   // demi-largeur du plan image (tan du fov)
    up: vec3f,       half_h: f32,
    forward: vec3f,  sphere_count: u32,
    size: vec2u,     triangle_count: u32,
    // 1 = parcours BVH, 0 = brute force (l'oracle, gardé pour toujours :
    // les deux DOIVENT produire la même image).
    use_bvh: u32,
};
@group(0) @binding(0) var<uniform> u: RtUniforms;

struct Sphere {
    center: vec3f,
    radius: f32,
    albedo: vec3f,        // la couleur propre de la surface
    reflectivity: f32,    // 0 = mat, 1 = miroir parfait
};
@group(0) @binding(1) var<storage, read> spheres: array<Sphere>;

// L'image de sortie : on écrit les pixels nous-mêmes, un par un.
@group(0) @binding(2) var out_tex: texture_storage_2d<rgba8unorm, write>;

struct Triangle {
    v0: vec3f,
    v1: vec3f,
    v2: vec3f,
    // Normales par sommet, interpolées sur la surface (smooth shading).
    n0: vec3f,
    n1: vec3f,
    n2: vec3f,
    albedo: vec3f,
    reflectivity: f32,
};
@group(0) @binding(3) var<storage, read> triangles: array<Triangle>;

// L'arbre d'accélération, à plat (voir crates/engine/src/bvh.rs).
// count == 0 : nœud interne — enfant gauche = index + 1, droit = left_or_first.
// count > 0 : feuille — triangles [left_or_first, left_or_first + count).
struct BvhNode {
    aabb_min: vec3f,
    left_or_first: u32,
    aabb_max: vec3f,
    count: u32,
};
@group(0) @binding(4) var<storage, read> bvh: array<BvhNode>;

// ---------------------------------------------------------------- scène --

const GROUND_Y: f32 = -1.0;
const MAX_BOUNCES: u32 = 3u;

fn light_dir() -> vec3f {
    // Direction DE la lumière (elle descend). Un « soleil » : tous les
    // rayons sont parallèles, comme une lampe infiniment lointaine.
    return normalize(vec3f(-0.45, -1.0, -0.25));
}

// Position animée d'une sphère : un flottement vertical, chacune déphasée.
fn sphere_center(i: u32) -> vec3f {
    let s = spheres[i];
    return s.center + vec3f(0.0, 0.15 * sin(u.time * 1.3 + f32(i) * 1.9), 0.0);
}

// ---------------------------------------------------- intersections -----

// Ce que le rayon a rencontré. t = distance le long du rayon (l'objet le
// plus proche est celui au plus petit t positif).
struct Hit {
    ok: bool,
    t: f32,
    normal: vec3f,
    albedo: vec3f,
    reflectivity: f32,
};

// Rayon contre sphère : on résout ||o + t·d - centre||² = r², une simple
// équation du second degré. Discriminant négatif = le rayon passe à côté.
fn hit_sphere(ro: vec3f, rd: vec3f, center: vec3f, radius: f32) -> f32 {
    let oc = ro - center;
    let b = dot(oc, rd);
    let c = dot(oc, oc) - radius * radius;
    let disc = b * b - c;
    if disc < 0.0 {
        return -1.0;
    }
    let t = -b - sqrt(disc); // la plus proche des deux solutions
    return t;
}

// Rayon contre triangle : l'algorithme de Möller–Trumbore, LE classique
// du domaine (c'est aussi ce que les cœurs RT des cartes NVIDIA câblent
// en silicium). Idée : exprimer le point d'impact en coordonnées
// barycentriques (u, v) — « à quel point suis-je proche de chaque
// sommet » — et vérifier qu'il tombe bien DANS le triangle :
// u ≥ 0, v ≥ 0, u + v ≤ 1.
// t < 0 = raté. u et v sont les coordonnées barycentriques de l'impact —
// on les garde : elles servent aussi à interpoler les normales.
struct TriHit {
    t: f32,
    u: f32,
    v: f32,
};

fn hit_triangle(ro: vec3f, rd: vec3f, tri: Triangle) -> TriHit {
    var miss: TriHit;
    miss.t = -1.0;
    let e1 = tri.v1 - tri.v0;
    let e2 = tri.v2 - tri.v0;
    let pvec = cross(rd, e2);
    let det = dot(e1, pvec);
    if abs(det) < 1e-8 {
        return miss; // rayon dans le plan du triangle
    }
    let inv_det = 1.0 / det;
    let tvec = ro - tri.v0;
    let u = dot(tvec, pvec) * inv_det;
    if u < 0.0 || u > 1.0 {
        return miss;
    }
    let qvec = cross(tvec, e1);
    let v = dot(rd, qvec) * inv_det;
    if v < 0.0 || u + v > 1.0 {
        return miss;
    }
    var hit: TriHit;
    hit.t = dot(e2, qvec) * inv_det;
    hit.u = u;
    hit.v = v;
    return hit;
}

// Rayon contre boîte (AABB) : la méthode des « slabs ». Pour chaque axe,
// l'intervalle de t pendant lequel le rayon est entre les deux faces ;
// si les trois intervalles se recouvrent, le rayon traverse la boîte.
// Retourne -1.0 si raté ou plus loin que t_max (inutile de descendre :
// on a déjà trouvé plus proche).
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

// Rayon contre le sol (plan horizontal y = GROUND_Y).
fn hit_ground(ro: vec3f, rd: vec3f) -> f32 {
    if abs(rd.y) < 1e-5 {
        return -1.0; // rayon parallèle au sol
    }
    return (GROUND_Y - ro.y) / rd.y;
}

// Teste le triangle `index` et met à jour `best` s'il est plus proche.
// Partagé par le parcours BVH et l'oracle brute force : le même code
// exactement, seule la SÉLECTION des triangles à tester change.
fn test_triangle(ro: vec3f, rd: vec3f, index: u32, best: ptr<function, Hit>) {
    let tri = triangles[index];
    let h = hit_triangle(ro, rd, tri);
    if h.t > 1e-3 && h.t < (*best).t {
        // La normale lissée : le mélange des trois normales de sommets,
        // pondéré par la position de l'impact dans le triangle (u, v).
        // C'est ce qui fait paraître RONDE une surface faite de facettes.
        let n = normalize(tri.n0 * (1.0 - h.u - h.v) + tri.n1 * h.u + tri.n2 * h.v);
        (*best).ok = true;
        (*best).t = h.t;
        (*best).normal = n;
        (*best).albedo = tri.albedo;
        (*best).reflectivity = tri.reflectivity;
    }
}

// Teste la scène entière (sphères + triangles + sol) et garde l'impact
// le plus proche. Les triangles passent par le BVH — ou par l'oracle.
fn intersect_scene(ro: vec3f, rd: vec3f) -> Hit {
    var best: Hit;
    best.ok = false;
    best.t = 1e30;

    for (var i = 0u; i < u.sphere_count; i++) {
        let center = sphere_center(i);
        let t = hit_sphere(ro, rd, center, spheres[i].radius);
        if t > 1e-3 && t < best.t {
            let p = ro + rd * t;
            best.ok = true;
            best.t = t;
            best.normal = normalize(p - center);
            best.albedo = spheres[i].albedo;
            best.reflectivity = spheres[i].reflectivity;
        }
    }

    if u.use_bvh == 1u {
        // Parcours du BVH, sans récursion (interdite sur GPU) : une pile
        // d'indices de nœuds à visiter. On ne descend dans un nœud que si
        // le rayon touche sa boîte PLUS PRÈS que le meilleur impact connu.
        // Division sécurisée : un rayon pile parallèle à un axe donnerait 0.
        let safe_rd = select(rd, vec3f(1e-8), abs(rd) < vec3f(1e-8));
        let inv_rd = 1.0 / safe_rd;

        var stack: array<u32, 32>;
        var sp = 0u;       // hauteur de pile
        var node_idx = 0u; // on part de la racine

        loop {
            let node = bvh[node_idx];
            var descend = false;
            if hit_aabb(ro, inv_rd, node.aabb_min, node.aabb_max, best.t) >= 0.0 {
                if node.count > 0u {
                    // Feuille : les quelques triangles, testés pour de vrai.
                    for (var j = node.left_or_first; j < node.left_or_first + node.count; j++) {
                        test_triangle(ro, rd, j, &best);
                    }
                } else {
                    // Nœud interne : l'enfant droit attendra sur la pile,
                    // on descend d'abord à gauche.
                    stack[sp] = node.left_or_first;
                    sp += 1u;
                    node_idx += 1u;
                    descend = true;
                }
            }
            if !descend {
                if sp == 0u {
                    break; // plus rien à visiter
                }
                sp -= 1u;
                node_idx = stack[sp];
            }
        }
    } else {
        // L'oracle : chaque triangle, un par un. Lent exprès — c'est la
        // version dont la justesse est évidente, celle qui juge les autres.
        for (var i = 0u; i < u.triangle_count; i++) {
            test_triangle(ro, rd, i, &best);
        }
    }

    let t = hit_ground(ro, rd);
    if t > 1e-3 && t < best.t {
        let p = ro + rd * t;
        best.ok = true;
        best.t = t;
        best.normal = vec3f(0.0, 1.0, 0.0);
        // Un damier : les cases selon la parité de floor(x)+floor(z).
        let checker = (i32(floor(p.x)) + i32(floor(p.z))) % 2;
        best.albedo = select(vec3f(0.85), vec3f(0.25), checker == 0);
        best.reflectivity = 0.08;
    }
    return best;
}

// Le point est-il à l'ombre ? On lance un rayon VERS la lampe : si
// quelque chose se trouve sur le chemin, la lumière n'arrive pas.
//
// Le décalage `n * BIAS` évite l'« acné d'ombre » : parti pile de la
// surface, le rayon se re-toucherait lui-même (erreurs d'arrondi) et la
// surface se moucheté de faux points d'ombre. Trop petit = acné sur les
// maillages denses ; trop grand = ombres qui « décollent » des objets.
const SHADOW_BIAS: f32 = 4e-3;

fn in_shadow(p: vec3f, n: vec3f) -> bool {
    let shadow = intersect_scene(p + n * SHADOW_BIAS, -light_dir());
    return shadow.ok;
}

// Le ciel : un dégradé selon la hauteur du rayon. C'est ce que « voit »
// un rayon qui ne touche rien.
fn sky(rd: vec3f) -> vec3f {
    let t = clamp(0.5 * (rd.y + 1.0), 0.0, 1.0);
    return mix(vec3f(0.35, 0.42, 0.55), vec3f(0.05, 0.10, 0.25), t);
}

// ------------------------------------------------------------- rendu ----

@compute @workgroup_size(8, 8)
fn main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= u.size.x || gid.y >= u.size.y {
        return;
    }

    // Du pixel au rayon : coordonnées normalisées [-1, 1] (y vers le haut),
    // puis direction = avant + un peu de droite + un peu de haut.
    let px = (f32(gid.x) + 0.5) / f32(u.size.x) * 2.0 - 1.0;
    let py = 1.0 - (f32(gid.y) + 0.5) / f32(u.size.y) * 2.0;
    var ro = u.eye;
    var rd = normalize(u.forward + px * u.half_w * u.right + py * u.half_h * u.up);

    var color = vec3f(0.0);
    var throughput = vec3f(1.0); // ce qui reste d'énergie après les rebonds

    // Les reflets sans récursion (interdite sur GPU) : une boucle.
    // À chaque rebond, `throughput` s'atténue selon la réflectivité.
    for (var bounce = 0u; bounce < MAX_BOUNCES; bounce++) {
        let hit = intersect_scene(ro, rd);
        if !hit.ok {
            color += throughput * sky(rd);
            break;
        }

        let p = ro + rd * hit.t;

        // Lumière directe : loi de Lambert (plus la surface fait face à la
        // lampe, plus elle est éclairée) × ombre portée (0 ou 1).
        let facing = max(dot(hit.normal, -light_dir()), 0.0);
        var direct = facing * 1.15;
        if facing > 0.0 && in_shadow(p, hit.normal) {
            direct = 0.0;
        }
        let ambient = 0.18 * sky(hit.normal); // le ciel éclaire un peu tout

        color += throughput * (1.0 - hit.reflectivity) * hit.albedo * (direct + ambient);

        if hit.reflectivity < 0.02 {
            break; // surface mate : le trajet s'arrête ici
        }
        // Rebond miroir : le rayon repart symétriquement à la normale.
        throughput *= hit.reflectivity;
        rd = reflect(rd, hit.normal);
        ro = p + hit.normal * SHADOW_BIAS; // décollé de la surface (sinon il se re-touche)
    }

    textureStore(out_tex, vec2i(i32(gid.x), i32(gid.y)), vec4f(color, 1.0));
}
