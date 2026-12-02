// Les ray queries et les structures d'accélération sont une extension de
// wgpu : elle se déclare avant tout le reste.
enable wgpu_ray_query;

// La BRUME VOLUMÉTRIQUE (étape 2) : une grille 3D collée à la caméra
// (« froxels » : des cases taillées dans le cône de vue — x, y suivent
// l'écran, la profondeur est découpée en tranches de plus en plus
// épaisses avec la distance).
//
// Deux passes :
// 1. INJECTION, une case par fil : sa densité (la brume de hauteur,
//    modulée par un bruit 3D poussé par le vent — des bancs et des
//    trouées qui dérivent), et la lumière qu'elle renvoie vers l'œil :
//    le ciel, et le soleil SI un rayon d'ombre l'atteint — c'est là que
//    naissent les rayons de lumière entre les arbres. Mélangée à la case
//    d'hier (reprojetée) : un rayon d'ombre par case et par image
//    fourmillerait.
// 2. INTÉGRATION, une colonne par fil : on marche de la caméra vers le
//    fond en cumulant ce que la brume renvoie et ce qu'elle cache. Le
//    noyau principal lit ce cumul à la profondeur de chaque pixel.

struct FogUniforms {
    eye: vec3f,
    time: f32,
    right: vec3f,
    half_w: f32,
    up: vec3f,
    half_h: f32,
    forward: vec3f,
    frame: u32,
    prev_eye: vec3f,
    prev_half_w: f32,
    prev_right: vec3f,
    prev_half_h: f32,
    prev_up: vec3f,
    // 1 : l'historique vaut quelque chose (0 à la première image).
    history: f32,
    prev_forward: vec3f,
    // Le soleil est-il là (le jour) ?
    sun_on: f32,
    // Direction VERS le soleil.
    to_sun: vec3f,
    // Asymétrie de la diffusion (Henyey-Greenstein).
    g: f32,
    // L'éclairement du soleil (déjà teinté par sa hauteur).
    sun_energy: vec3f,
    // La densité au niveau de base (1/m).
    density: f32,
    // La lumière du ciel que reçoit la brume (moyenne).
    sky: vec3f,
    // L'épaisseur de la couche de brume (m).
    height: f32,
    // Le vent (m/s) — il pousse le bruit.
    wind: vec3f,
    // L'altitude de base de la brume (y monde).
    base: f32,
    // La grille : tranches de `near` à `far` (m), en progression
    // géométrique ; ses dimensions.
    near: f32,
    far: f32,
    // Le contraste des bancs : 0 = brume lisse, 1 = bancs francs.
    patchiness: f32,
    // L'AIR : aérosols (densité au niveau de base, 1/m) et leur
    // diffusion vers l'avant ; molécules (Rayleigh, ×1 = niveau de la
    // mer).
    air_density: f32,
    dims: vec3u,
    air_g: f32,
    rayleigh: f32,
    pad1: f32,
    pad2: f32,
    pad3: f32,
    // La POUSSIÈRE d'un volume clos (la salle aux rayons) : sa boîte, sa
    // densité (1/m, 0 = aucune), sa diffusion.
    dust_min: vec3f,
    dust_density: f32,
    dust_max: vec3f,
    dust_g: f32,
    // Les deux OUVERTURES du volume clos (rectangles à x constant) :
    // le ciel n'entre dans la poussière que par elles.
    open0_min: vec3f,
    open_count: u32,
    open0_max: vec3f,
    // L'épaisseur du mur percé (m).
    open_wall: f32,
    open1_min: vec3f,
    open_pad1: f32,
    open1_max: vec3f,
    open_pad2: f32,
};

@group(0) @binding(0) var<uniform> f: FogUniforms;
@group(0) @binding(1) var acc_struct: acceleration_structure;
@group(0) @binding(2) var history: texture_3d<f32>;
@group(0) @binding(3) var lin: sampler;
@group(0) @binding(4) var grid_out: texture_storage_3d<rgba16float, write>;

@group(1) @binding(0) var grid_in: texture_3d<f32>;
@group(1) @binding(1) var integrated: texture_storage_3d<rgba16float, write>;

const RAY_FLAG_FORCE_OPAQUE: u32 = 0x1u;
const RAY_FLAG_TERMINATE_ON_FIRST_HIT: u32 = 0x4u;

// La profondeur (distance le long du rayon) au bord de la tranche s.
fn slice_depth(s: f32) -> f32 {
    return f.near * pow(f.far / f.near, s / f32(f.dims.z));
}

// La tranche (continue) d'une profondeur.
fn depth_slice(d: f32) -> f32 {
    return f32(f.dims.z) * log(max(d, 1e-3) / f.near) / log(f.far / f.near);
}

// ------------------------------------------------------------- bruit ----

fn hash3(p: vec3i) -> f32 {
    var h = u32(p.x) * 0x8da6b343u ^ u32(p.y) * 0xd8163841u ^ u32(p.z) * 0xcb1ab31fu;
    h = (h ^ (h >> 15u)) * 0x2c1b3c6du;
    h = (h ^ (h >> 12u)) * 0x297a2d39u;
    h = h ^ (h >> 15u);
    return f32(h) * (1.0 / 4294967296.0);
}

fn vnoise3(p: vec3f) -> f32 {
    let i = vec3i(floor(p));
    let t = fract(p);
    let s = t * t * (3.0 - 2.0 * t);
    let a = mix(hash3(i), hash3(i + vec3i(1, 0, 0)), s.x);
    let b = mix(hash3(i + vec3i(0, 1, 0)), hash3(i + vec3i(1, 1, 0)), s.x);
    let c = mix(hash3(i + vec3i(0, 0, 1)), hash3(i + vec3i(1, 0, 1)), s.x);
    let d = mix(hash3(i + vec3i(0, 1, 1)), hash3(i + vec3i(1, 1, 1)), s.x);
    return mix(mix(a, b, s.y), mix(c, d, s.y), s.z);
}

// Les BANCS de brume : trois octaves, chacune poussée par le vent à sa
// propre vitesse — les grandes nappes glissent, les détails se défont
// et se refont dessus (la brume « se balade » au lieu de translater
// d'un bloc).
fn banks(p: vec3f) -> f32 {
    let w = f.wind * f.time;
    var n = 0.55 * vnoise3((p - w) * 0.012);
    n += 0.30 * vnoise3((p - w * 1.4 + vec3f(31.0, 7.0, 13.0)) * 0.031);
    n += 0.15 * vnoise3((p - w * 2.1 + vec3f(5.0, 17.0, 41.0)) * 0.083);
    return n;
}

// La densité (extinction, 1/m) en un point.
fn density_at(p: vec3f) -> f32 {
    let h = max(f.height, 1.0);
    let layer = f.density * exp(clamp(-(p.y - f.base) / h, -60.0, 60.0));
    let b = smoothstep(0.32, 0.72, banks(p));
    // Hors des bancs, un voile reste (la brume ne disparaît jamais
    // complètement) ; dans les bancs, elle s'épaissit.
    let m = mix(1.0, 0.12 + 2.4 * b, f.patchiness);
    return layer * m;
}

// Jusqu'où le noyau principal marche le soleil dans l'air pixel par
// pixel (même valeur que raytrace.wgsl).
const MARCH_FAR: f32 = 30.0;

const RAYLEIGH_RGB: vec3f = vec3f(5.8e-6, 13.5e-6, 33.1e-6);
const AIR_SCALE: f32 = 1200.0;
const RAYLEIGH_SCALE: f32 = 8000.0;

fn rayleigh_phase(cos_t: f32) -> f32 {
    return 0.0596831 * (1.0 + cos_t * cos_t);
}

fn hg_phase(cos_t: f32, g: f32) -> f32 {
    let d = 1.0 + g * g - 2.0 * g * cos_t;
    return (1.0 - g * g) / (12.566371 * pow(max(d, 1e-4), 1.5));
}

// Le soleil atteint-il ce point ?
fn sun_visible(p: vec3f) -> f32 {
    return visible_along(p, f.to_sun, 4000.0);
}

// Rien ne coupe-t-il la demi-droite de p vers `dir` (sur `len` m) ?
fn visible_along(p: vec3f, dir: vec3f, len: f32) -> f32 {
    var rq: ray_query;
    rayQueryInitialize(
        &rq,
        acc_struct,
        RayDesc(
            RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_TERMINATE_ON_FIRST_HIT,
            0xFFu,
            0.05,
            len,
            p,
            dir,
        ),
    );
    rayQueryProceed(&rq);
    let hit = rayQueryGetCommittedIntersection(&rq);
    return select(1.0, 0.0, hit.kind != RAY_QUERY_INTERSECTION_NONE);
}

// Le terme d'un coin dans l'angle solide d'un rectangle vu de face, à
// la distance d de son plan.
fn corner_angle(y: f32, z: f32, d: f32) -> f32 {
    return atan(y * z / (d * sqrt(d * d + y * y + z * z)));
}

// La part de ciel que p reçoit par UNE ouverture (rectangle à x
// constant, de lo à hi, percé dans un mur épais de `wall`) : la fraction
// de la sphère qu'elle occupe vue de p, si rien ne la cache.
//
// Un rayon tiré au hasard ne trouvait la porte qu'une fois sur cent et
// plus : chaque case clignotait — le grain de la salle (captures du
// 2026-12-02). Ici, plus de hasard dans la mesure : ce que p voit à
// travers le mur est l'intersection du rectangle intérieur et du
// rectangle extérieur (ramené sur le plan intérieur), et son angle
// solide a une formule fermée. Il ne reste qu'UN rayon, vers un point de
// cette fenêtre utile, pour ce qui passe devant (le personnage).
fn opening_sky(p: vec3f, lo: vec3f, hi: vec3f, wall: f32, h1: f32, h2: f32) -> f32 {
    let d = max(abs(lo.x - p.x), 0.05);
    // Les modules des murs débordent de 2 cm : l'ouverture réelle est un
    // peu plus étroite.
    let a_in = lo.yz - p.yz + vec2f(0.03);
    let b_in = hi.yz - p.yz - vec2f(0.03);
    let k = d / (d + wall);
    let a = max(a_in, a_in * k);
    let b = min(b_in, b_in * k);
    if a.x >= b.x || a.y >= b.y {
        return 0.0;
    }
    let omega = abs(
        corner_angle(b.x, b.y, d) - corner_angle(a.x, b.y, d)
            - corner_angle(b.x, a.y, d) + corner_angle(a.x, a.y, d)
    );
    let t = mix(a, b, vec2f(h1, h2));
    let v = vec3f(lo.x - p.x, t.x, t.y);
    let r = length(v);
    // Jusqu'à la face extérieure du mur.
    return omega / 12.566371 * visible_along(p, v / r, r / k);
}

fn ray_dir(uv: vec2f, fwd: vec3f, right: vec3f, up: vec3f, hw: f32, hh: f32) -> vec3f {
    return normalize(fwd + (uv.x * 2.0 - 1.0) * hw * right + (1.0 - uv.y * 2.0) * hh * up);
}

// --------------------------------------------------------- injection ----

@compute @workgroup_size(4, 4, 4)
fn inject_main(@builtin(global_invocation_id) gid: vec3u) {
    if any(gid >= f.dims) {
        return;
    }
    let dims = vec3f(f.dims);
    let uv = (vec2f(gid.xy) + 0.5) / dims.xy;
    let dir = ray_dir(uv, f.forward, f.right, f.up, f.half_w, f.half_h);
    // La profondeur, décalée DANS la tranche d'une image à l'autre
    // (suite de Van der Corput) : le mélange temporel moyenne la tranche
    // entière au lieu de son seul centre — pas de marches d'escalier.
    var bits = f.frame & 255u;
    var jit = 0.0;
    var base = 0.5;
    for (var i = 0u; i < 8u; i++) {
        jit += f32(bits & 1u) * base;
        bits = bits >> 1u;
        base *= 0.5;
    }
    let d = slice_depth(f32(gid.z) + jit);
    let p = f.eye + dir * d;

    // Trois couches dans la case : la brume (bancs), les aérosols et les
    // molécules — l'AIR, partout, qui rend les rayons de soleil visibles
    // même sans brume (l'air n'est jamais vide).
    let fog = select(0.0, density_at(p), f.density > 0.0);
    let air = f.air_density * exp(clamp(-(p.y - f.base) / AIR_SCALE, -60.0, 60.0));
    let ray = RAYLEIGH_RGB * f.rayleigh * exp(clamp(-(p.y - f.base) / RAYLEIGH_SCALE, -60.0, 60.0));
    // La poussière, dans sa boîte seulement.
    let in_dust = f.dust_density > 0.0 && all(p >= f.dust_min) && all(p <= f.dust_max);
    let dust = select(0.0, f.dust_density, in_dust);
    let sigma_t = fog + air + dust + (ray.x + ray.y + ray.z) / 3.0;
    // Le ciel (albédo 0,9 pour brume, aérosols et poussière)… Dans un
    // volume clos, le ciel ne passe que par les ouvertures : un rayon
    // vers une direction du ciel tirée au hasard (en cosinus), moyenné
    // d'une image à l'autre — sans lui, la poussière luirait partout.
    var sky_vis = 1.0;
    if in_dust {
        let h = hash3(vec3i(gid) + vec3i(i32(f.frame) * 7919, i32(f.frame) * 104729, 0));
        let h2 = hash3(vec3i(gid) + vec3i(31, i32(f.frame) * 15485863, 17));
        sky_vis = 0.0;
        if f.open_count > 0u {
            sky_vis += opening_sky(p, f.open0_min, f.open0_max, f.open_wall, h, h2);
            sky_vis += opening_sky(p, f.open1_min, f.open1_max, f.open_wall, h2, h);
        }
        sky_vis = min(sky_vis, 1.0);
    }
    var s = f.sky * sky_vis * (0.9 * (fog + air + dust) + ray);
    // … et le soleil, s'il atteint la case, filtré par la phase de
    // chaque couche (les aérosols renvoient surtout vers l'avant). Sauf
    // dans les MARCH_FAR premiers mètres : là, le noyau principal le
    // calcule pixel par pixel (des lames nettes, pas des cases).
    if f.sun_on > 0.5 && sigma_t > 1e-9 && d >= MARCH_FAR {
        let cos_t = dot(dir, f.to_sun);
        s += f.sun_energy * 3.14159265 * sun_visible(p) * (
            fog * 0.9 * hg_phase(cos_t, f.g)
                + air * 0.9 * hg_phase(cos_t, f.air_g)
                + dust * 0.9 * hg_phase(cos_t, f.dust_g)
                + ray * rayleigh_phase(cos_t)
        );
    }
    let cur = vec4f(s, sigma_t);

    // L'historique : la même position du monde, vue par la caméra d'hier.
    var out = cur;
    if f.history > 0.5 {
        let q = p - f.prev_eye;
        let z = dot(q, f.prev_forward);
        if z > 1e-3 {
            let x = dot(q, f.prev_right) / (z * f.prev_half_w);
            let y = dot(q, f.prev_up) / (z * f.prev_half_h);
            let puv = vec2f(x * 0.5 + 0.5, 0.5 - y * 0.5);
            let ps = depth_slice(length(q));
            if all(puv >= vec2f(0.0)) && all(puv <= vec2f(1.0)) && ps >= 0.0 && ps <= dims.z {
                let hist = textureSampleLevel(history, lin, vec3f(puv, ps / dims.z), 0.0);
                // 90 % d'hier : une dizaine d'images lissent le rayon
                // d'ombre unique de chaque case sans traîner (la brume
                // bouge lentement, la caméra reprojette).
                out = mix(cur, hist, 0.9);
            }
        }
    }
    textureStore(grid_out, gid, out);
}

// -------------------------------------------------------- intégration ----

@compute @workgroup_size(8, 8, 1)
fn integrate_main(@builtin(global_invocation_id) gid: vec3u) {
    if gid.x >= f.dims.x || gid.y >= f.dims.y {
        return;
    }
    var acc = vec3f(0.0);
    var trans = 1.0;
    var d0 = 0.0;
    for (var k = 0u; k < f.dims.z; k++) {
        let d1 = slice_depth(f32(k + 1u));
        let dt = d1 - d0;
        let c = textureLoad(grid_in, vec3u(gid.xy, k), 0);
        let s = c.rgb;
        let sigma_t = max(c.a, 0.0);
        // L'intégrale exacte d'une tranche homogène (Hillaire 2015) :
        // la lumière renvoyée dans la tranche, atténuée par la tranche
        // elle-même — juste à toute épaisseur.
        let tk = exp(-sigma_t * dt);
        var sint = s * dt;
        if sigma_t > 1e-9 {
            sint = s * (1.0 - tk) / sigma_t;
        }
        acc += trans * sint;
        trans *= tk;
        textureStore(integrated, vec3u(gid.xy, k), vec4f(acc, trans));
        d0 = d1;
    }
}
