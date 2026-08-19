// Recopie plein écran : l'image calculée par le raytracer (une texture)
// vers la cible d'affichage. Un unique triangle qui déborde de l'écran
// couvre tout — plus simple et plus rapide que deux triangles en quad.

struct VsOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VsOut {
    // Trois sommets : (-1,-1), (3,-1), (-1,3) — le triangle couvre
    // largement le carré [-1,1] de l'écran, le reste est rogné.
    let x = f32(i32(index) / 2) * 4.0 - 1.0;
    let y = f32(i32(index) % 2) * 4.0 - 1.0;
    var out: VsOut;
    out.position = vec4f(x, y, 0.0, 1.0);
    // Coordonnées de texture : (0,0) en haut à gauche.
    out.uv = vec2f(0.5 * x + 0.5, 0.5 - 0.5 * y);
    return out;
}

@group(0) @binding(0) var src_tex: texture_2d<f32>;
@group(0) @binding(1) var src_sampler: sampler;

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    return textureSample(src_tex, src_sampler, in.uv);
}

// Variante pour une source HDR linéaire (la sortie de DLSS) : le tone
// mapping se fait ici, après l'upscaling.
@fragment
fn fs_tonemap(in: VsOut) -> @location(0) vec4f {
    let hdr = textureSample(src_tex, src_sampler, in.uv).rgb;
    let v = hdr * 0.8; // exposition — même valeur que dans raytrace.wgsl
    let mapped = clamp((v * (2.51 * v + 0.03)) / (v * (2.43 * v + 0.59) + 0.14), vec3f(0.0), vec3f(1.0));
    return vec4f(mapped, 1.0);
}
