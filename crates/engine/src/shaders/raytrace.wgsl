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
    size: vec2u,     _pad: vec2u,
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

// Rayon contre le sol (plan horizontal y = GROUND_Y).
fn hit_ground(ro: vec3f, rd: vec3f) -> f32 {
    if abs(rd.y) < 1e-5 {
        return -1.0; // rayon parallèle au sol
    }
    return (GROUND_Y - ro.y) / rd.y;
}

// Teste TOUT (chaque sphère + le sol) et garde le plus proche.
// C'est la partie « lente » : aucun tri, aucune structure d'accélération —
// exactement ce qu'un BVH accélérera plus tard.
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
fn in_shadow(p: vec3f, n: vec3f) -> bool {
    let shadow = intersect_scene(p + n * 1e-3, -light_dir());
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
        ro = p + hit.normal * 1e-3; // décollé de la surface (sinon il se re-touche)
    }

    textureStore(out_tex, vec2i(i32(gid.x), i32(gid.y)), vec4f(color, 1.0));
}
