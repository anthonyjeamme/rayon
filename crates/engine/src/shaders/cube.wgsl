// Étape 2 : la 3D. Le vertex shader ne place plus les sommets en dur :
// il reçoit chaque sommet depuis le vertex buffer, et le projette à
// l'écran en le multipliant par la matrice envoyée par le CPU.

// Les « uniforms » : des données identiques pour tous les sommets d'un
// dessin, envoyées par le CPU une fois par image. Ici, la matrice
// modèle → monde → caméra → écran, déjà toute multipliée.
struct Uniforms {
    mvp: mat4x4f,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

// Ce que le vertex shader reçoit du vertex buffer : les @location
// correspondent aux attributs déclarés côté Rust (Vertex::layout).
struct VsIn {
    @location(0) position: vec3f,
    @location(1) color: vec3f,
};

struct VsOut {
    @builtin(position) position: vec4f,
    @location(0) color: vec3f,
};

@vertex
fn vs_main(in: VsIn) -> VsOut {
    var out: VsOut;
    // Le cœur de toute la 3D temps réel : une multiplication
    // matrice × point, par sommet. Le « w » final sert à la perspective :
    // le GPU divisera x, y, z par w (les objets lointains rapetissent).
    out.position = u.mvp * vec4f(in.position, 1.0);
    out.color = in.color;
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return vec4f(in.color, 1.0);
}
