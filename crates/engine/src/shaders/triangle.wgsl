// Notre tout premier shader, en WGSL (le langage de shaders de wgpu).
//
// Deux programmes vivent ici :
// - `vs_main` (vertex shader) : appelé une fois PAR SOMMET, il répond
//   « où est ce sommet à l'écran ? »
// - `fs_main` (fragment shader) : appelé une fois PAR PIXEL couvert par le
//   triangle, il répond « de quelle couleur est ce pixel ? »
//
// Les coordonnées de sortie du vertex shader sont « normalisées » (NDC) :
// x et y vont de -1 (bord gauche/bas) à +1 (bord droit/haut),
// quel que soit la taille de la fenêtre. (0,0) est le centre de l'écran.

// Ce que le vertex shader transmet au fragment shader.
struct VsOut {
    // @builtin(position) : la position à l'écran, obligatoire.
    @builtin(position) position: vec4f,
    // @location(0) : une donnée à nous — ici une couleur. Entre les trois
    // sommets, le GPU l'INTERPOLE : chaque pixel reçoit un mélange pondéré
    // des trois couleurs selon sa position dans le triangle. C'est ce qui
    // produit le dégradé.
    @location(0) color: vec3f,
};

@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> VsOut {
    // Positions et couleurs écrites en dur, indexées par le numéro du
    // sommet (0, 1, 2). Au prochain palier, elles viendront d'un buffer.
    var positions = array<vec2f, 3>(
        vec2f( 0.0,  0.6), // sommet du haut
        vec2f(-0.6, -0.6), // en bas à gauche
        vec2f( 0.6, -0.6), // en bas à droite
    );
    var colors = array<vec3f, 3>(
        vec3f(1.0, 0.25, 0.25), // rouge
        vec3f(0.25, 1.0, 0.35), // vert
        vec3f(0.3, 0.45, 1.0),  // bleu
    );

    var out: VsOut;
    out.position = vec4f(positions[index], 0.0, 1.0);
    out.color = colors[index];
    return out;
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4f {
    // `in.color` est déjà la couleur interpolée pour CE pixel.
    return vec4f(in.color, 1.0);
}
