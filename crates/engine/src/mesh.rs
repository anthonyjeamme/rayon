//! Les données géométriques : sommets et triangles.
//!
//! Fini les positions écrites en dur dans le shader : la géométrie vit
//! maintenant dans des buffers GPU. Deux buffers par maillage :
//! - le **vertex buffer** : la liste des sommets (position, couleur…) ;
//! - l'**index buffer** : les triangles, comme des triplets d'indices dans
//!   la liste des sommets. Un coin de cube est partagé par plusieurs
//!   triangles : l'indexation évite de dupliquer les données.

use bytemuck::{Pod, Zeroable};

/// Un sommet tel que le GPU le recevra, octet par octet.
///
/// `#[repr(C)]` fige l'ordre des champs en mémoire, et `Pod` (« plain old
/// data », via bytemuck) atteste que la struct peut se copier telle quelle
/// dans un buffer GPU.
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub color: [f32; 3],
}

impl Vertex {
    const ATTRIBUTES: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

    /// Décrit au pipeline comment lire le vertex buffer : la taille d'un
    /// sommet, et où trouver chaque attribut dedans.
    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBUTES,
        }
    }
}

/// Un cube de côté 2, centré sur l'origine, une couleur par face.
///
/// 24 sommets et non 8 : chaque face a sa couleur, donc un coin ne peut pas
/// être partagé entre faces (il porterait trois couleurs à la fois). On
/// duplique donc chaque coin pour chacune de ses trois faces.
///
/// L'ordre des sommets de chaque triangle est anti-horaire vu de
/// l'extérieur : c'est ce qui permet au GPU d'éliminer les faces arrière
/// (le « back-face culling » — inutile de dessiner l'intérieur du cube).
pub fn cube() -> (Vec<Vertex>, Vec<u16>) {
    // (normale de face, couleur, les 4 coins dans l'ordre anti-horaire)
    #[rustfmt::skip]
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        // +Z avant, rouge brique
        ([0.86, 0.30, 0.25], [[-1.,-1., 1.], [ 1.,-1., 1.], [ 1., 1., 1.], [-1., 1., 1.]]),
        // -Z arrière, turquoise
        ([0.20, 0.70, 0.65], [[ 1.,-1.,-1.], [-1.,-1.,-1.], [-1., 1.,-1.], [ 1., 1.,-1.]]),
        // +X droite, ambre
        ([0.90, 0.65, 0.20], [[ 1.,-1., 1.], [ 1.,-1.,-1.], [ 1., 1.,-1.], [ 1., 1., 1.]]),
        // -X gauche, violet
        ([0.55, 0.35, 0.75], [[-1.,-1.,-1.], [-1.,-1., 1.], [-1., 1., 1.], [-1., 1.,-1.]]),
        // +Y dessus, presque blanc
        ([0.92, 0.92, 0.88], [[-1., 1., 1.], [ 1., 1., 1.], [ 1., 1.,-1.], [-1., 1.,-1.]]),
        // -Y dessous, bleu ardoise
        ([0.25, 0.35, 0.55], [[-1.,-1.,-1.], [ 1.,-1.,-1.], [ 1.,-1., 1.], [-1.,-1., 1.]]),
    ];

    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (color, corners) in faces {
        let base = vertices.len() as u16;
        for position in corners {
            vertices.push(Vertex { position, color });
        }
        // Deux triangles par face : (0,1,2) et (0,2,3).
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

/// Charge un maillage glTF STATIQUE (fichier .gltf + .bin externe) en
/// triangles prêts pour la scène : normales lisses, UV, et les couches
/// de texture passées en argument (base, relief, rugosité — déjà
/// montées dans le tableau commun par l'appelant). Le maillage est
/// recalé pour que sa base repose à y = 0 : le placement n'a qu'à
/// poser l'origine au sol.
pub fn load_gltf_static(
    path: &str,
    base_layer: f32,
    normal_layer: f32,
    rough_layer: f32,
) -> anyhow::Result<Vec<crate::raytracer::Triangle>> {
    use anyhow::Context;
    let doc = gltf::Gltf::open(path).with_context(|| format!("ouverture de {path}"))?;
    let dir = std::path::Path::new(path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    // Les buffers externes (uri) : lus une fois, dans l'ordre du document.
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for buffer in doc.buffers() {
        match buffer.source() {
            gltf::buffer::Source::Uri(uri) => {
                let data = std::fs::read(dir.join(uri))
                    .with_context(|| format!("buffer {uri}"))?;
                buffers.push(data);
            }
            gltf::buffer::Source::Bin => {
                buffers.push(doc.blob.clone().context("blob GLB absent")?);
            }
        }
    }
    let mut min_y = f32::INFINITY;
    let mut tris = Vec::new();
    for mesh in doc.meshes() {
        for prim in mesh.primitives() {
            let reader = prim.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
            let positions: Vec<[f32; 3]> =
                reader.read_positions().context("positions absentes")?.collect();
            let normals: Vec<[f32; 3]> = match reader.read_normals() {
                Some(it) => it.collect(),
                None => vec![[0.0, 1.0, 0.0]; positions.len()],
            };
            let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(it) => it.into_f32().collect(),
                None => vec![[0.0, 0.0]; positions.len()],
            };
            let indices: Vec<u32> = match reader.read_indices() {
                Some(it) => it.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            for p in &positions {
                min_y = min_y.min(p[1]);
            }
            for tri in indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let mut t = crate::raytracer::Triangle::smooth(
                    positions[a].into(),
                    positions[b].into(),
                    positions[c].into(),
                    normals[a].into(),
                    normals[b].into(),
                    normals[c].into(),
                    [1.0, 1.0, 1.0],
                    0.02,
                )
                .with_uvs(uvs[a], uvs[b], uvs[c])
                .with_roughness(1.0);
                t.textured = base_layer;
                t.normal_tex = normal_layer;
                t.rough_tex = rough_layer;
                tris.push(t);
            }
        }
    }
    // La base au sol.
    if min_y.is_finite() {
        for t in &mut tris {
            t.v0[1] -= min_y;
            t.v1[1] -= min_y;
            t.v2[1] -= min_y;
        }
    }
    Ok(tris)
}

/// Charge un glTF dont les PRIMITIVES portent des matériaux différents
/// (l'arbre : feuilles découpées + tronc plein). Pour chaque primitive,
/// `map` reçoit le nom du matériau et rend (couche base, couche relief,
/// couche rugosité, alpha_mask). Aucun recalage ni redressement : les
/// packs arrivent dans tous les repères, l'appelant remet le sien.
pub fn load_gltf_by_material(
    path: &str,
    map: impl Fn(Option<&str>) -> (f32, f32, f32, f32),
) -> anyhow::Result<Vec<crate::raytracer::Triangle>> {
    use anyhow::Context;
    let doc = gltf::Gltf::open(path).with_context(|| format!("ouverture de {path}"))?;
    let dir = std::path::Path::new(path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for buffer in doc.buffers() {
        match buffer.source() {
            gltf::buffer::Source::Uri(uri) => {
                buffers.push(std::fs::read(dir.join(uri)).with_context(|| format!("buffer {uri}"))?);
            }
            gltf::buffer::Source::Bin => {
                buffers.push(doc.blob.clone().context("blob GLB absent")?);
            }
        }
    }
    let mut tris = Vec::new();
    for mesh in doc.meshes() {
        for prim in mesh.primitives() {
            let (base_layer, normal_layer, rough_layer, alpha_mask) =
                map(prim.material().name());
            let reader = prim.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
            let positions: Vec<[f32; 3]> =
                reader.read_positions().context("positions absentes")?.collect();
            let normals: Vec<[f32; 3]> = match reader.read_normals() {
                Some(it) => it.collect(),
                None => vec![[0.0, 1.0, 0.0]; positions.len()],
            };
            let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(it) => it.into_f32().collect(),
                None => vec![[0.0, 0.0]; positions.len()],
            };
            let indices: Vec<u32> = match reader.read_indices() {
                Some(it) => it.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            for tri in indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let mut t = crate::raytracer::Triangle::smooth(
                    positions[a].into(),
                    positions[b].into(),
                    positions[c].into(),
                    normals[a].into(),
                    normals[b].into(),
                    normals[c].into(),
                    [1.0, 1.0, 1.0],
                    0.02,
                )
                .with_uvs(uvs[a], uvs[b], uvs[c])
                .with_roughness(1.0);
                t.textured = base_layer;
                t.normal_tex = normal_layer;
                t.rough_tex = rough_layer;
                t.alpha_mask = alpha_mask;
                tris.push(t);
            }
        }
    }
    Ok(tris)
}

/// Ré-ordonne les triangles en AMAS SPATIAUX de 128 (coupe médiane
/// récursive sur les centroïdes, le long de l'axe le plus étendu) :
/// 128 triangles consécutifs du buffer = un meshlet compact — l'unité
/// des groupes de maillage, et de la future hiérarchie de LOD. La vue
/// « groupes » colore par tranche de 128 : sans cet ordre, elle
/// montrerait l'ordre du fichier.
pub fn cluster_reorder(tris: &mut [crate::raytracer::Triangle]) {
    fn split(tris: &mut [crate::raytracer::Triangle]) {
        if tris.len() <= 128 {
            return;
        }
        let mut lo = [f32::INFINITY; 3];
        let mut hi = [f32::NEG_INFINITY; 3];
        for t in tris.iter() {
            let c = centroid(t);
            for k in 0..3 {
                lo[k] = lo[k].min(c[k]);
                hi[k] = hi[k].max(c[k]);
            }
        }
        let axis = (0..3)
            .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
            .unwrap();
        // Couper sur un MULTIPLE de 128 : chaque feuille finit pleine
        // (sauf la dernière), les amas restent alignés sur leur tranche.
        let mid = (tris.len() / 2).next_multiple_of(128).min(tris.len() - 1);
        tris.select_nth_unstable_by(mid, |a, b| {
            centroid(a)[axis].total_cmp(&centroid(b)[axis])
        });
        let (left, right) = tris.split_at_mut(mid);
        split(left);
        split(right);
    }
    split(tris);
}

fn centroid(t: &crate::raytracer::Triangle) -> [f32; 3] {
    std::array::from_fn(|k| (t.v0[k] + t.v1[k] + t.v2[k]) / 3.0)
}

/// Découpe une soupe en AMAS de ≤ `size` triangles (les tranches de
/// `cluster_reorder`, rendues explicites) : l'unité de la hiérarchie.
/// 128 pour la ruine ; un gros objet (le Bistro) prend des amas plus
/// larges — chaque amas retenu coûte une instance TLAS, et le budget
/// d'instances (16384) est plus serré que celui des triangles.
pub fn split_clusters(
    mut tris: Vec<crate::raytracer::Triangle>,
    size: usize,
) -> Vec<Vec<crate::raytracer::Triangle>> {
    cluster_reorder(&mut tris);
    tris.chunks(size.max(1)).map(|c| c.to_vec()).collect()
}

/// DÉCIMATION par grille de sommets : chaque sommet est aimanté au
/// centre de sa cellule, les triangles devenus dégénérés (deux coins
/// dans la même cellule) disparaissent. Grossier mais robuste — le
/// niveau lointain d'un maillage quelconque, sans topologie à gérer.
/// Les UV et normales du représentant survivent : de loin, ça suffit.
pub fn decimate_grid(
    tris: &[crate::raytracer::Triangle],
    cell: f32,
) -> Vec<crate::raytracer::Triangle> {
    let snap = |v: [f32; 3]| -> [i32; 3] {
        std::array::from_fn(|k| (v[k] / cell).round() as i32)
    };
    let center = |c: [i32; 3]| -> [f32; 3] { std::array::from_fn(|k| c[k] as f32 * cell) };
    let mut out = Vec::new();
    for t in tris {
        let (a, b, c) = (snap(t.v0), snap(t.v1), snap(t.v2));
        if a == b || b == c || a == c {
            continue;
        }
        let mut w = *t;
        w.v0 = center(a);
        w.v1 = center(b);
        w.v2 = center(c);
        out.push(w);
    }
    out
}

/// Sépare un PACK d'arbres en arbres INDIVIDUELS, recentrés au pied.
///
/// Un pack Sketchfab n'a pas la politesse d'un objet par arbre : ses
/// maillages sont des tranches par matériau (« materialmerger »), tous
/// les arbres mélangés dedans. Mais la GÉOMÉTRIE, elle, ne ment pas :
/// on soude les sommets, on prend les composantes connexes, et on
/// trouve deux populations franches — quelques gros SQUELETTES (tronc
/// et branches, des milliers de triangles) et une nuée de FEUILLES
/// détachées (16 triangles pièce, 34 581 dans le pack v1). Chaque
/// feuille rejoint le squelette dont le pied est le plus proche à
/// l'horizontale ; chaque arbre est ensuite ramené à l'origine, pied
/// posé sur y = 0, prêt à être instancié.
///
/// Le seuil `skeleton_min` sépare les deux populations : il n'a rien
/// de délicat tant qu'elles sont aussi tranchées (16 contre 1 260 au
/// minimum ici).
/// Chaque arbre sort avec son SQUELETTE EN TÊTE et le nombre de
/// triangles qu'il occupe : le bois d'un côté, les feuilles de l'autre,
/// ce que demande [`thin_foliage`] pour éclaircir les niveaux
/// lointains sans jamais mordre dans une branche.
pub fn split_tree_pack(
    tris: &[crate::raytracer::Triangle],
    skeleton_min: usize,
) -> Vec<(Vec<crate::raytracer::Triangle>, usize)> {
    use std::collections::HashMap;
    if tris.is_empty() {
        return Vec::new();
    }
    // --- Soudure et composantes connexes (union-find). ------------------
    let quant = |v: [f32; 3]| -> [i64; 3] {
        std::array::from_fn(|k| (v[k] as f64 / 1e-4).round() as i64)
    };
    let mut vid: HashMap<[i64; 3], usize> = HashMap::new();
    let mut faces: Vec<[usize; 3]> = Vec::with_capacity(tris.len());
    for t in tris {
        let ids = [t.v0, t.v1, t.v2].map(|v| {
            let n = vid.len();
            *vid.entry(quant(v)).or_insert(n)
        });
        faces.push(ids);
    }
    let mut parent: Vec<usize> = (0..vid.len()).collect();
    fn find(p: &mut [usize], mut v: usize) -> usize {
        while p[v] != v {
            p[v] = p[p[v]];
            v = p[v];
        }
        v
    }
    for f in &faces {
        for pair in [(f[0], f[1]), (f[1], f[2])] {
            let (a, b) = (find(&mut parent, pair.0), find(&mut parent, pair.1));
            if a != b {
                parent[a] = b;
            }
        }
    }
    // --- Les composantes : leur taille et leur boîte. -------------------
    struct Comp {
        tris: Vec<usize>,
        lo: [f32; 3],
        hi: [f32; 3],
    }
    let mut comps: HashMap<usize, Comp> = HashMap::new();
    for (ti, f) in faces.iter().enumerate() {
        let r = find(&mut parent, f[0]);
        let c = comps.entry(r).or_insert(Comp {
            tris: Vec::new(),
            lo: [f32::INFINITY; 3],
            hi: [f32::NEG_INFINITY; 3],
        });
        c.tris.push(ti);
        for v in [tris[ti].v0, tris[ti].v1, tris[ti].v2] {
            for k in 0..3 {
                c.lo[k] = c.lo[k].min(v[k]);
                c.hi[k] = c.hi[k].max(v[k]);
            }
        }
    }
    // --- Les squelettes fondent les arbres ; le reste les rejoint. ------
    let mut skeletons: Vec<usize> = comps
        .iter()
        .filter(|(_, c)| c.tris.len() >= skeleton_min)
        .map(|(r, _)| *r)
        .collect();
    if skeletons.is_empty() {
        return vec![(tris.to_vec(), 0)];
    }
    // Ordre stable : le hachage ne décide pas de la numérotation des
    // espèces (elle finit dans un semis déterministe).
    skeletons.sort_by(|a, b| {
        let (ca, cb) = (&comps[a], &comps[b]);
        (ca.lo[0], ca.lo[2]).partial_cmp(&(cb.lo[0], cb.lo[2])).unwrap()
    });
    // Le PIED de chaque squelette : centre horizontal, base verticale.
    let feet: Vec<[f32; 3]> = skeletons
        .iter()
        .map(|r| {
            let c = &comps[r];
            [(c.lo[0] + c.hi[0]) * 0.5, c.lo[1], (c.lo[2] + c.hi[2]) * 0.5]
        })
        .collect();
    // Le bois d'abord, les feuilles ensuite : deux passes, pour que
    // chaque arbre sorte rangé (voir le contrat de la fonction).
    let mut out: Vec<Vec<crate::raytracer::Triangle>> =
        skeletons.iter().map(|_| Vec::new()).collect();
    let mut wood: Vec<usize> = skeletons.iter().map(|_| 0).collect();
    let mut comps: Vec<(usize, Comp)> = comps.into_iter().collect();
    comps.sort_by_key(|(r, c)| (c.tris.len() < skeleton_min, *r));
    for (r, c) in &comps {
        // Le squelette lui-même, ou la feuille : même règle — le pied le
        // plus proche à l'horizontale. (Un squelette est trivialement
        // le plus proche de lui-même : son centre EST le pied.)
        let center = [(c.lo[0] + c.hi[0]) * 0.5, 0.0, (c.lo[2] + c.hi[2]) * 0.5];
        let is_wood = c.tris.len() >= skeleton_min;
        let owner = if is_wood {
            skeletons.iter().position(|s| s == r).expect("squelette listé")
        } else {
            feet.iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| {
                    let d = |f: &[f32; 3]| {
                        (f[0] - center[0]).powi(2) + (f[2] - center[2]).powi(2)
                    };
                    d(a).total_cmp(&d(b))
                })
                .map(|(i, _)| i)
                .expect("au moins un squelette")
        };
        let foot = feet[owner];
        for &ti in &c.tris {
            let mut t = tris[ti];
            for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                for k in 0..3 {
                    v[k] -= foot[k];
                }
            }
            out[owner].push(t);
        }
        if is_wood {
            wood[owner] += c.tris.len();
        }
    }
    out.into_iter().zip(wood).collect()
}

/// SIMPLIFICATION QEM à frontières verrouillées — le cœur de Nanite v2.
///
/// Effondrements d'arêtes ordonnés par l'erreur quadrique (Garland &
/// Heckbert) : chaque sommet porte la somme des quadriques des plans de
/// ses faces ; effondrer (a, b) coûte l'erreur du point survivant
/// contre Qa + Qb. Les sommets de FRONTIÈRE (arêtes à une seule face —
/// le bord ouvert d'un groupe d'amas) sont VERROUILLÉS : ils ne
/// bougent jamais, seul l'intérieur se simplifie — deux groupes
/// voisins simplifiés séparément gardent une couture EXACTE. C'est la
/// propriété qui permet la hiérarchie : groupes de 4 amas → moitié de
/// triangles → re-découpe en amas, niveau après niveau.
///
/// La soupe entre, la soupe sort : les sommets sont soudés par
/// position (1e-4), les attributs de coin (UV, normales) suivent leur
/// représentant. Anti-retournement : un effondrement qui renverse une
/// face voisine (normale > 90°) est refusé.
pub fn simplify_qem(
    tris: &[crate::raytracer::Triangle],
    target_tris: usize,
) -> Vec<crate::raytracer::Triangle> {
    simplify_qem_err(tris, target_tris).0
}

/// L'empreinte d'une arête par POSITIONS quantifiées (1e-4, comme la
/// soudure de la simplification), indifférente au sens. C'est la clé
/// de la carte des COUTURES d'un niveau du DAG : la même arête coupée
/// en deux groupes donne la même empreinte des deux côtés — les
/// coupes de `split_clusters` dupliquent les sommets au bit près.
/// Une collision de hachage sur-verrouille (deux arêtes confondues
/// passent pour partagées) : le sens sûr.
pub(crate) fn cut_edge_hash(a: [f32; 3], b: [f32; 3]) -> u64 {
    let quant = |v: [f32; 3]| -> [i64; 3] {
        std::array::from_fn(|k| (v[k] as f64 / 1e-4).round() as i64)
    };
    let (qa, qb) = (quant(a), quant(b));
    let (lo, hi) = if qa <= qb { (qa, qb) } else { (qb, qa) };
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for v in lo.iter().chain(hi.iter()) {
        for byte in v.to_le_bytes() {
            h ^= byte as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Comme [`simplify_qem`], et rend en plus l'ERREUR GÉOMÉTRIQUE du
/// résultat, en mètres : le pire écart ORTHOGONAL d'un effondrement
/// aux plans d'origine — le coût quadrique NORMALISÉ par son poids
/// d'aire (√(coût/poids) = l'écart quadratique moyen aux plans
/// accumulés). Le coût brut sous-estimait (la ruine en bouillie à
/// 8 m), le déplacement du sommet surestimait (glisser LE LONG d'un
/// mur plat comptait plein pot). C'est cette erreur qui ordonne la
/// hiérarchie d'amas : un groupe ne remplace ses enfants que quand
/// elle passe, projetée à l'écran, sous le seuil.
pub fn simplify_qem_err(
    tris: &[crate::raytracer::Triangle],
    target_tris: usize,
) -> (Vec<crate::raytracer::Triangle>, f32) {
    simplify_qem_cut(tris, target_tris, None)
}

/// Comme [`simplify_qem_err`], avec la carte des COUTURES du niveau :
/// `cuts` associe l'empreinte de chaque arête du niveau au groupe qui
/// la possède (`u32::MAX` = partagée entre plusieurs groupes). Un bord
/// ouvert de la soupe n'est alors verrouillé QUE s'il est une couture
/// (l'autre moitié vit dans un autre groupe — anti-fissures) ; un bord
/// que personne d'autre ne touche (lisière d'auvent, carton de
/// feuille, bord du monde) reste LIBRE, tenu par une quadrique de
/// CONTRAINTE perpendiculaire (Garland) : glisser le long d'un bord
/// droit est gratuit, le rogner coûte son vrai écart. Sans ça, tout
/// verrouiller gelait les scènes composites (le Bistro : 3 429 amas
/// racines, 1,6 M de triangles incompressibles à 150 m) ; tout
/// libérer sans contrainte éroderait les silhouettes à coût nul.
/// `cuts = None` : la politique v2 (tout bord ouvert est verrou).
pub(crate) fn simplify_qem_cut(
    tris: &[crate::raytracer::Triangle],
    target_tris: usize,
    cuts: Option<&std::collections::HashMap<u64, u32>>,
) -> (Vec<crate::raytracer::Triangle>, f32) {
    use std::collections::HashMap;
    if tris.len() <= target_tris {
        return (tris.to_vec(), 0.0);
    }
    // --- Soudure des sommets par position quantifiée. --------------------
    let quant = |v: [f32; 3]| -> [i64; 3] {
        std::array::from_fn(|k| (v[k] as f64 / 1e-4).round() as i64)
    };
    let mut vid: HashMap<[i64; 3], u32> = HashMap::new();
    let mut pos: Vec<[f64; 3]> = Vec::new();
    let mut faces: Vec<[u32; 3]> = Vec::new(); // indices soudés, par face
    for t in tris {
        let ids = [t.v0, t.v1, t.v2].map(|v| {
            *vid.entry(quant(v)).or_insert_with(|| {
                pos.push([v[0] as f64, v[1] as f64, v[2] as f64]);
                (pos.len() - 1) as u32
            })
        });
        faces.push(ids);
    }
    // --- Quadriques par sommet + arêtes de frontière. --------------------
    let nv = pos.len();
    let mut q: Vec<[f64; 10]> = vec![[0.0; 10]; nv]; // sym 4×4 : xx xy xz xw yy yz yw zz zw ww
    let mut qw: Vec<f64> = vec![0.0; nv]; // le poids d'aire accumulé de chaque quadrique
    // Par arête : (nombre de faces, première face) — la face sert au
    // plan de contrainte des bords libres.
    let mut edge_faces: HashMap<(u32, u32), (u32, u32)> = HashMap::new();
    let mut alive: Vec<bool> = faces.iter().map(|f| f[0] != f[1] && f[1] != f[2] && f[0] != f[2]).collect();
    for (fi, f) in faces.iter().enumerate() {
        if !alive[fi] {
            continue;
        }
        let (a, b, c) = (pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]);
        let e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let mut n = [
            e1[1] * e2[2] - e1[2] * e2[1],
            e1[2] * e2[0] - e1[0] * e2[2],
            e1[0] * e2[1] - e1[1] * e2[0],
        ];
        let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
        if len < 1e-12 {
            continue;
        }
        for v in &mut n {
            *v /= len;
        }
        let d = -(n[0] * a[0] + n[1] * a[1] + n[2] * a[2]);
        // La quadrique du plan, PONDÉRÉE par l'aire (les grandes faces
        // pèsent leur poids).
        let w = len * 0.5;
        let p = [n[0], n[1], n[2], d];
        let k = [
            p[0] * p[0], p[0] * p[1], p[0] * p[2], p[0] * p[3],
            p[1] * p[1], p[1] * p[2], p[1] * p[3],
            p[2] * p[2], p[2] * p[3],
            p[3] * p[3],
        ];
        for &vi in f {
            for (qi, ki) in q[vi as usize].iter_mut().zip(k.iter()) {
                *qi += ki * w;
            }
            qw[vi as usize] += w;
        }
        for (x, y) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let key = (x.min(y), x.max(y));
            edge_faces.entry(key).or_insert((0, fi as u32)).0 += 1;
        }
    }
    let mut locked = vec![false; nv];
    for (&(a, b), &(count, first_face)) in &edge_faces {
        if count != 1 {
            continue;
        }
        let (pa, pb) = (pos[a as usize], pos[b as usize]);
        let is_cut = match cuts {
            // Sans carte des coutures : la politique v2, tout bord
            // ouvert est une couture potentielle — verrou.
            None => true,
            Some(map) => {
                let f32p = |p: [f64; 3]| [p[0] as f32, p[1] as f32, p[2] as f32];
                map.get(&cut_edge_hash(f32p(pa), f32p(pb))) == Some(&u32::MAX)
            }
        };
        if is_cut {
            locked[a as usize] = true;
            locked[b as usize] = true;
            continue;
        }
        // Bord LIBRE : la quadrique du plan qui CONTIENT l'arête et la
        // normale de sa face — glisser le long d'un bord droit reste
        // gratuit, le rogner coûte l'écart vrai. Poids |e|² : l'échelle
        // d'une aire, comparable aux quadriques de faces.
        let f = faces[first_face as usize];
        let n = cross3(
            sub3(pos[f[1] as usize], pos[f[0] as usize]),
            sub3(pos[f[2] as usize], pos[f[0] as usize]),
        );
        let nl = dot3(n, n).sqrt();
        if nl < 1e-12 {
            continue;
        }
        let e = sub3(pb, pa);
        let m = cross3(e, [n[0] / nl, n[1] / nl, n[2] / nl]);
        let ml = dot3(m, m).sqrt();
        if ml < 1e-12 {
            continue;
        }
        let m = [m[0] / ml, m[1] / ml, m[2] / ml];
        let p = [m[0], m[1], m[2], -dot3(m, pa)];
        let k = [
            p[0] * p[0], p[0] * p[1], p[0] * p[2], p[0] * p[3],
            p[1] * p[1], p[1] * p[2], p[1] * p[3],
            p[2] * p[2], p[2] * p[3],
            p[3] * p[3],
        ];
        let w = dot3(e, e);
        for vi in [a, b] {
            for (qi, ki) in q[vi as usize].iter_mut().zip(k.iter()) {
                *qi += ki * w;
            }
            qw[vi as usize] += w;
        }
    }
    // --- L'erreur d'un point contre une quadrique. -----------------------
    let qerr = |q: &[f64; 10], v: [f64; 3]| -> f64 {
        let (x, y, z) = (v[0], v[1], v[2]);
        q[0] * x * x + 2.0 * q[1] * x * y + 2.0 * q[2] * x * z + 2.0 * q[3] * x
            + q[4] * y * y + 2.0 * q[5] * y * z + 2.0 * q[6] * y
            + q[7] * z * z + 2.0 * q[8] * z
            + q[9]
    };
    // --- File d'effondrements (tas min par coût, entrées périmées
    // filtrées par version de sommet). --------------------------------
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    #[derive(PartialEq)]
    struct Cand(f64, u32, u32, u64); // coût, de → vers, versions
    impl Eq for Cand {}
    impl PartialOrd for Cand {
        fn partial_cmp(&self, o: &Self) -> Option<std::cmp::Ordering> {
            Some(self.cmp(o))
        }
    }
    impl Ord for Cand {
        fn cmp(&self, o: &Self) -> std::cmp::Ordering {
            self.0.total_cmp(&o.0)
        }
    }
    let mut vfaces: Vec<Vec<u32>> = vec![Vec::new(); nv];
    for (fi, f) in faces.iter().enumerate() {
        if alive[fi] {
            for &vi in f {
                vfaces[vi as usize].push(fi as u32);
            }
        }
    }
    let mut version = vec![0u32; nv];
    let vkey = |version: &[u32], a: u32, b: u32| -> u64 {
        ((version[a as usize] as u64) << 32) | version[b as usize] as u64
    };
    let mut heap: BinaryHeap<Reverse<Cand>> = BinaryHeap::new();
    let push_edge = |heap: &mut BinaryHeap<Reverse<Cand>>,
                     q: &[[f64; 10]],
                     locked: &[bool],
                     version: &[u32],
                     pos: &[[f64; 3]],
                     a: u32,
                     b: u32| {
        let (la, lb) = (locked[a as usize], locked[b as usize]);
        if la && lb {
            return; // deux verrous : l'arête est intangible
        }
        // Le survivant : un sommet verrouillé absorbe l'autre ; sinon
        // le moins cher des deux bouts (pas de résolution 4×4 — la
        // version robuste et suffisante).
        let qs: [f64; 10] = std::array::from_fn(|k| q[a as usize][k] + q[b as usize][k]);
        let (from, to) = if la {
            (b, a)
        } else if lb {
            (a, b)
        } else if qerr(&qs, pos[a as usize]) <= qerr(&qs, pos[b as usize]) {
            (b, a)
        } else {
            (a, b)
        };
        let cost = qerr(&qs, pos[to as usize]);
        heap.push(Reverse(Cand(cost, from, to, vkey(version, from, to))));
    };
    for &(a, b) in edge_faces.keys() {
        push_edge(&mut heap, &q, &locked, &version, &pos, a, b);
    }
    // --- Les effondrements, jusqu'à la cible. ----------------------------
    let mut live_faces = alive.iter().filter(|&&a| a).count();
    let mut redirect: Vec<u32> = (0..nv as u32).collect();
    let resolve = |redirect: &mut [u32], mut v: u32| -> u32 {
        while redirect[v as usize] != v {
            let n = redirect[redirect[v as usize] as usize];
            redirect[v as usize] = n;
            v = n;
        }
        v
    };
    let mut max_err = 0.0f64;
    while live_faces > target_tris {
        let Some(Reverse(Cand(cost, from, to, key))) = heap.pop() else {
            break; // plus rien d'effondrable (tout est verrouillé)
        };
        let from = resolve(&mut redirect, from);
        let to = resolve(&mut redirect, to);
        if from == to || key != vkey(&version, from, to) {
            continue; // périmé
        }
        if locked[from as usize] {
            continue;
        }
        // Anti-retournement : les faces de `from` qui survivent ne
        // doivent pas se renverser quand from → to.
        let mut flips = false;
        for &fi in &vfaces[from as usize] {
            if !alive[fi as usize] {
                continue;
            }
            let f = faces[fi as usize].map(|v| resolve(&mut redirect, v));
            if f.contains(&to) {
                continue; // cette face meurt, pas de contrainte
            }
            let p = |v: u32| -> [f64; 3] {
                if v == from {
                    pos[to as usize]
                } else {
                    pos[v as usize]
                }
            };
            let (a0, b0, c0) =
                (pos[f[0] as usize], pos[f[1] as usize], pos[f[2] as usize]);
            let (a1, b1, c1) = (p(f[0]), p(f[1]), p(f[2]));
            let n0 = cross3(sub3(b0, a0), sub3(c0, a0));
            let n1 = cross3(sub3(b1, a1), sub3(c1, a1));
            if dot3(n0, n1) <= 0.0 {
                flips = true;
                break;
            }
        }
        if flips {
            continue;
        }
        // L'effondrement : from → to.
        let weight = (qw[from as usize] + qw[to as usize]).max(1e-12);
        max_err = max_err.max((cost.max(0.0) / weight).sqrt());
        qw[to as usize] = weight;
        redirect[from as usize] = to;
        version[from as usize] += 1;
        version[to as usize] += 1;
        let qs: [f64; 10] =
            std::array::from_fn(|k| q[from as usize][k] + q[to as usize][k]);
        q[to as usize] = qs;
        let from_faces = std::mem::take(&mut vfaces[from as usize]);
        for &fi in &from_faces {
            if !alive[fi as usize] {
                continue;
            }
            let f = faces[fi as usize].map(|v| resolve(&mut redirect, v));
            if f[0] == f[1] || f[1] == f[2] || f[0] == f[2] {
                alive[fi as usize] = false;
                live_faces -= 1;
            } else {
                vfaces[to as usize].push(fi);
            }
        }
        // Re-proposer les arêtes autour du survivant.
        let mut seen: Vec<u32> = Vec::new();
        let to_faces = vfaces[to as usize].clone();
        for &fi in &to_faces {
            if !alive[fi as usize] {
                continue;
            }
            for v in faces[fi as usize] {
                let v = resolve(&mut redirect, v);
                if v != to && !seen.contains(&v) {
                    seen.push(v);
                    push_edge(&mut heap, &q, &locked, &version, &pos, to, v);
                }
            }
        }
    }
    // --- La soupe de sortie : les coins suivent leurs redirections. ------
    let mut out = Vec::with_capacity(live_faces);
    for (fi, f) in faces.iter().enumerate() {
        if !alive[fi] {
            continue;
        }
        let ids = f.map(|v| resolve(&mut redirect, v));
        if ids[0] == ids[1] || ids[1] == ids[2] || ids[0] == ids[2] {
            continue;
        }
        let mut t = tris[fi];
        let np = |v: u32| -> [f32; 3] {
            let p = pos[v as usize];
            [p[0] as f32, p[1] as f32, p[2] as f32]
        };
        t.v0 = np(ids[0]);
        t.v1 = np(ids[1]);
        t.v2 = np(ids[2]);
        out.push(t);
    }
    (out, max_err as f32)
}

fn sub3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}
fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Un amas de la hiérarchie : ses triangles, et sa fiche de sélection.
pub struct DagCluster {
    pub tris: Vec<crate::raytracer::Triangle>,
    pub info: ClusterInfo,
}

/// La fiche de SÉLECTION d'un amas — ce que la coupe consulte, sans
/// les triangles. Deux erreurs : la sienne (celle du groupe qui l'a
/// fabriqué en simplifiant ; 0 aux feuilles) et celle du groupe qui le
/// REMPLACERA (∞ aux racines) — la coupe à seuil τ affiche l'amas ssi
/// `own_error ≤ τ < parent_error` : le long de toute chaîne feuille →
/// racine ces intervalles pavent [0, ∞), chaque bout de surface est
/// affiché exactement une fois. Et deux SPHÈRES, celles des deux mêmes
/// groupes, pour la coupe PAR ŒIL : la sphère parente ENGLOBE la
/// sienne, donc l'erreur projetée (e / distance) croît strictement le
/// long de toute chaîne — la coupe par œil garde le pavage exact.
/// (`Pod` : la fiche part telle quelle dans le cache disque du DAG.)
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub struct ClusterInfo {
    pub own_error: f32,
    pub parent_error: f32,
    pub own_center: [f32; 3],
    pub own_radius: f32,
    pub parent_center: [f32; 3],
    pub parent_radius: f32,
}

/// La HIÉRARCHIE D'AMAS de Nanite v2, construite hors ligne.
pub struct ClusterDag {
    pub clusters: Vec<DagCluster>,
}

/// Construit la hiérarchie : la soupe est découpée en amas-feuilles de
/// 128 triangles, puis niveau après niveau des GROUPES de ~4 amas
/// voisins sont fusionnés, simplifiés de moitié (QEM, frontières
/// OUVERTES verrouillées) et re-découpés en amas. Tous les amas issus
/// d'un même groupe partagent son erreur, et tous ses enfants le même
/// `parent_error` : le groupe se remplace EN BLOC, jamais à moitié.
///
/// Pas de fissures, par construction : la frontière entre deux groupes
/// est une arête ouverte de chacun, donc verrouillée — elle ne bouge
/// pas tant que les deux côtés ne sont pas fusionnés dans un même
/// groupe ; et l'erreur d'un groupe majorant STRICTEMENT celles de ses
/// enfants, un côté ne saute un niveau que si son voisin déjà grossier
/// est lui-même sous le seuil.
pub fn build_cluster_dag(
    tris: &[crate::raytracer::Triangle],
    cluster_size: usize,
) -> ClusterDag {
    // La sphère d'un paquet de triangles : centre au barycentre des
    // sommets, rayon jusqu'au plus lointain.
    fn tri_sphere(tris: &[crate::raytracer::Triangle]) -> ([f32; 3], f32) {
        let mut c = [0.0f64; 3];
        let mut n = 0.0f64;
        for t in tris {
            for v in [t.v0, t.v1, t.v2] {
                for k in 0..3 {
                    c[k] += v[k] as f64;
                }
                n += 1.0;
            }
        }
        let c = c.map(|v| (v / n.max(1.0)) as f32);
        let mut r = 0.0f32;
        for t in tris {
            for v in [t.v0, t.v1, t.v2] {
                let d: f32 = (0..3).map(|k| (v[k] - c[k]).powi(2)).sum();
                r = r.max(d.sqrt());
            }
        }
        (c, r)
    }
    let mut clusters: Vec<DagCluster> = split_clusters(tris.to_vec(), cluster_size)
        .into_iter()
        .map(|c| {
            let (center, radius) = tri_sphere(&c);
            DagCluster {
                tris: c,
                info: ClusterInfo {
                    own_error: 0.0,
                    parent_error: f32::INFINITY,
                    own_center: center,
                    own_radius: radius,
                    parent_center: [0.0; 3],
                    parent_radius: 0.0,
                },
            }
        })
        .collect();
    let mut current: Vec<usize> = (0..clusters.len()).collect();
    // Les groupes de ~4 amas VOISINS : coupe médiane récursive sur les
    // centres d'amas — le pendant de `cluster_reorder`, un cran plus haut.
    fn group_quads(clusters: &[DagCluster], ids: &[usize]) -> Vec<Vec<usize>> {
        let mut keyed: Vec<(usize, [f32; 3])> =
            ids.iter().map(|&i| (i, clusters[i].info.own_center)).collect();
        fn split(keyed: &mut [(usize, [f32; 3])], out: &mut Vec<Vec<usize>>) {
            if keyed.len() <= 4 {
                out.push(keyed.iter().map(|(i, _)| *i).collect());
                return;
            }
            let mut lo = [f32::INFINITY; 3];
            let mut hi = [f32::NEG_INFINITY; 3];
            for (_, c) in keyed.iter() {
                for k in 0..3 {
                    lo[k] = lo[k].min(c[k]);
                    hi[k] = hi[k].max(c[k]);
                }
            }
            let axis = (0..3)
                .max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b])))
                .unwrap();
            let mid = (keyed.len() / 2).next_multiple_of(4).min(keyed.len() - 1);
            keyed.select_nth_unstable_by(mid, |a, b| a.1[axis].total_cmp(&b.1[axis]));
            let (left, right) = keyed.split_at_mut(mid);
            split(left, out);
            split(right, out);
        }
        let mut out = Vec::new();
        split(&mut keyed, &mut out);
        out
    }
    for _ in 0..24 {
        if current.len() <= 1 {
            break;
        }
        let groups = group_quads(&clusters, &current);
        // Les groupes d'un niveau sont INDÉPENDANTS : leurs QEM
        // cuisent en parallèle (compteur atomique, résultats rangés
        // par indice — déterministe quel que soit l'ordonnancement).
        // Indispensable au-delà du jouet : 4 M de triangles (le
        // Bistro) valent des milliers de groupes par niveau.
        let merged: Vec<Vec<crate::raytracer::Triangle>> = groups
            .iter()
            .map(|g| {
                g.iter()
                    .flat_map(|&i| clusters[i].tris.iter().copied())
                    .collect()
            })
            .collect();
        // La carte des COUTURES du niveau : à qui appartient chaque
        // arête ? u32::MAX = à plusieurs groupes — celles-là seulement
        // sont des verrous ; un bord qu'aucun autre groupe ne touche
        // reste simplifiable (voir simplify_qem_cut).
        let mut edge_owner: std::collections::HashMap<u64, u32> =
            std::collections::HashMap::new();
        for (gi, g) in merged.iter().enumerate() {
            for t in g {
                for (a, b) in [(t.v0, t.v1), (t.v1, t.v2), (t.v2, t.v0)] {
                    edge_owner
                        .entry(cut_edge_hash(a, b))
                        .and_modify(|o| {
                            if *o != gi as u32 {
                                *o = u32::MAX;
                            }
                        })
                        .or_insert(gi as u32);
                }
            }
        }
        let workers = std::thread::available_parallelism()
            .map(|n| n.get().saturating_sub(2))
            .unwrap_or(2)
            .clamp(2, 12)
            .min(merged.len());
        let cursor = std::sync::atomic::AtomicUsize::new(0);
        let mut simplified: Vec<Option<(Vec<crate::raytracer::Triangle>, f32)>> =
            (0..merged.len()).map(|_| None).collect();
        let parts: Vec<Vec<(usize, (Vec<crate::raytracer::Triangle>, f32))>> =
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..workers)
                    .map(|_| {
                        s.spawn(|| {
                            let mut out = Vec::new();
                            loop {
                                let i = cursor
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                if i >= merged.len() {
                                    break;
                                }
                                out.push((
                                    i,
                                    simplify_qem_cut(
                                        &merged[i],
                                        merged[i].len() / 2,
                                        Some(&edge_owner),
                                    ),
                                ));
                            }
                            out
                        })
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|h| h.join().expect("cuisson d'un groupe d'amas"))
                    .collect()
            });
        for part in parts {
            for (i, r) in part {
                simplified[i] = Some(r);
            }
        }
        let mut next = Vec::new();
        let mut progress = false;
        for (gi, group) in groups.into_iter().enumerate() {
            let (simp, err) = simplified[gi].take().expect("groupe cuit");
            if simp.len() * 10 > merged[gi].len() * 9 {
                // Les verrous de frontière bloquent ce groupe — mais pas
                // pour toujours : ses amas sont REMIS EN JEU au niveau
                // suivant. La coupe médiane les mariera à d'autres
                // voisins (souvent déjà grossiers) et des frontières
                // ouvertes deviendront intérieures, donc déverrouillées.
                // Les retirer définitivement (v2) gelait un objet
                // composite au quart de sa hiérarchie : sur le Bistro,
                // 3 712 racines et 1,7 M de triangles à 150 m.
                next.extend(group);
                continue;
            }
            progress = true;
            let child_max = group
                .iter()
                .map(|&i| clusters[i].info.own_error)
                .fold(0.0f32, f32::max);
            // Strictement au-dessus des enfants : c'est l'inégalité qui
            // interdit de sauter un niveau avant son voisin.
            let gerr = child_max.max(err) + 1e-4;
            // La sphère du groupe ENGLOBE les sphères propres de ses
            // membres (donc, de proche en proche, toute la géométrie
            // qu'il résume) — c'est elle qui garantit que l'erreur
            // projetée croît le long des chaînes, quel que soit l'œil.
            // Marge `err` : la simplification peut pousser un sommet
            // hors de l'enveloppe.
            let gcenter: [f32; 3] = {
                let mut s = [0.0f64; 3];
                for &i in &group {
                    for k in 0..3 {
                        s[k] += clusters[i].info.own_center[k] as f64;
                    }
                }
                s.map(|v| (v / group.len() as f64) as f32)
            };
            let gradius = group
                .iter()
                .map(|&i| {
                    let ci = clusters[i].info;
                    let d: f32 = (0..3)
                        .map(|k| (ci.own_center[k] - gcenter[k]).powi(2))
                        .sum();
                    d.sqrt() + ci.own_radius
                })
                .fold(0.0f32, f32::max)
                + err;
            for &i in &group {
                clusters[i].info.parent_error = gerr;
                clusters[i].info.parent_center = gcenter;
                clusters[i].info.parent_radius = gradius;
            }
            for part in split_clusters(simp, cluster_size) {
                next.push(clusters.len());
                clusters.push(DagCluster {
                    tris: part,
                    info: ClusterInfo {
                        own_error: gerr,
                        parent_error: f32::INFINITY,
                        own_center: gcenter,
                        own_radius: gradius,
                        parent_center: [0.0; 3],
                        parent_radius: 0.0,
                    },
                });
            }
        }
        // Un tour sans AUCUN groupe réussi ne referait que les mêmes
        // mariages : on s'arrête là, ce qui reste en jeu est racine.
        if !progress || next.is_empty() {
            break;
        }
        current = next;
    }
    ClusterDag { clusters }
}

/// La COUPE à seuil τ : les amas dont l'intervalle d'erreur contient τ,
/// concaténés (déjà des tranches de ≤ 128 — la vue « groupes » les
/// colore telles quelles). τ = 0 rend les feuilles (la géométrie
/// d'origine), τ = ∞ les racines.
pub fn dag_cut(dag: &ClusterDag, tau: f32) -> Vec<crate::raytracer::Triangle> {
    // τ = ∞ doit rendre les racines : leur intervalle est [own, ∞),
    // semi-ouvert — on borne τ juste en dessous.
    let tau = tau.min(f32::MAX);
    dag.clusters
        .iter()
        .filter(|c| c.info.own_error <= tau && tau < c.info.parent_error)
        .flat_map(|c| c.tris.iter().copied())
        .collect()
}

/// La coupe PAR ŒIL : l'amas est-il affiché, vu d'ici (espace LOCAL de
/// l'objet) ? `err_per_m` est l'erreur tolérée par mètre de distance
/// (~1 mm/m ≈ 1 px à 1080p / 60°). Affiché ssi l'erreur projetée de
/// son groupe (e / distance à sa sphère) tient dans le budget mais pas
/// celle du groupe qui le remplacerait. Les deux côtés d'une frontière
/// de groupe évaluent le MÊME quotient sur la MÊME fiche : la surface
/// est pavée exactement, sans fissures ni doublons — et un grand objet
/// est fin près de l'œil, grossier au loin, EN MÊME TEMPS.
/// Le DAG avec CACHE DISQUE : cuit une fois, relu ensuite en une
/// memcpy — la cuisson QEM d'un gros objet vaut des minutes, le cache
/// la ramène au temps de lecture. Le fichier est scellé par un hachage
/// de la soupe d'entrée (FNV-1a sur les octets des triangles) : toute
/// retouche du chargeur, du displacement ou de l'asset invalide, et on
/// recuit. C'est aussi la première brique du STREAMING : les amas
/// vivent sur disque dans un format qu'on sait relire morceau par
/// morceau.
pub fn cluster_dag_cached(
    tris: &[crate::raytracer::Triangle],
    cluster_size: usize,
    path: &str,
) -> ClusterDag {
    // Le petit numéro se bumpe aussi quand la POLITIQUE de cuisson
    // change (remise en jeu des groupes calés, coutures libres, v5) :
    // même soupe, même taille d'amas, mais un DAG différent.
    const MAGIC: u64 = 0x5241_5944_4147_0005; // « RAYDAG », version 5
    let fnv = |bytes: &[u8]| -> u64 {
        let mut h = 0xcbf2_9ce4_8422_2325u64;
        for &b in bytes {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        h
    };
    // La taille d'amas fait partie du scellé : le même objet cuit en
    // 128 et en 512 donne deux DAG différents — deux fichiers.
    let soup_hash =
        fnv(bytemuck::cast_slice(tris)) ^ (cluster_size as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    // Relecture : magie + hachage assortis, sinon on recuit.
    if let Ok(bytes) = std::fs::read(path) {
        let dag: Option<ClusterDag> = (|| {
            let mut off = 0usize;
            let mut take = |n: usize| -> Option<&[u8]> {
                let s = bytes.get(off..off + n)?;
                off += n;
                Some(s)
            };
            let word = |s: &[u8]| u64::from_le_bytes(s.try_into().unwrap());
            if word(take(8)?) != MAGIC || word(take(8)?) != soup_hash {
                return None;
            }
            let n_clusters = word(take(8)?) as usize;
            let mut clusters = Vec::with_capacity(n_clusters);
            for _ in 0..n_clusters {
                let info: ClusterInfo =
                    bytemuck::pod_read_unaligned(take(std::mem::size_of::<ClusterInfo>())?);
                let n_tris = word(take(8)?) as usize;
                let raw = take(n_tris * std::mem::size_of::<crate::raytracer::Triangle>())?;
                let mut tris: Vec<crate::raytracer::Triangle> =
                    vec![crate::raytracer::Triangle::zeroed(); n_tris];
                bytemuck::cast_slice_mut(&mut tris).copy_from_slice(raw);
                clusters.push(DagCluster { tris, info });
            }
            (off == bytes.len()).then_some(ClusterDag { clusters })
        })();
        if let Some(dag) = dag {
            log::info!("DAG relu du cache : {path} ({} amas)", dag.clusters.len());
            return dag;
        }
    }
    let dag = build_cluster_dag(tris, cluster_size);
    let mut out: Vec<u8> = Vec::new();
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.extend_from_slice(&soup_hash.to_le_bytes());
    out.extend_from_slice(&(dag.clusters.len() as u64).to_le_bytes());
    for c in &dag.clusters {
        out.extend_from_slice(bytemuck::bytes_of(&c.info));
        out.extend_from_slice(&(c.tris.len() as u64).to_le_bytes());
        out.extend_from_slice(bytemuck::cast_slice(&c.tris));
    }
    if let Some(dir) = std::path::Path::new(path).parent() {
        std::fs::create_dir_all(dir).ok();
    }
    match std::fs::write(path, &out) {
        Ok(()) => log::info!("DAG cuit et mis en cache : {path} ({} Mo)", out.len() >> 20),
        Err(err) => log::warn!("cache DAG inécrivable ({path}) : {err}"),
    }
    dag
}

pub fn cluster_selected(info: &ClusterInfo, eye: [f32; 3], err_per_m: f32) -> bool {
    let value = |center: [f32; 3], radius: f32, err: f32| -> f32 {
        if err.is_infinite() {
            return f32::INFINITY;
        }
        let d2: f32 = (0..3).map(|k| (eye[k] - center[k]).powi(2)).sum();
        err / (d2.sqrt() - radius).max(0.01)
    };
    value(info.own_center, info.own_radius, info.own_error) <= err_per_m
        && value(info.parent_center, info.parent_radius, info.parent_error) > err_per_m
}

/// Les lampes ponctuelles du glTF (KHR_lights_punctual) réduites en
/// petits PANNEAUX : notre échantillonnage direct ne connaît que les
/// QuadLights. Le côté du panneau, et la conversion de l'intensité
/// déclarée (des candelas d'outil-auteur, pas nos unités) vers notre
/// radiance — calée pour qu'une applique du Bistro (300) pèse
/// quelques-unes de nos lanternes de village (~2).
const PUNCTUAL_QUAD_SIDE: f32 = 0.30;
const PUNCTUAL_INTENSITY_SCALE: f32 = 0.02;

/// Charge une SCÈNE glTF complète (le Bistro) : parcourt l'ARBRE des
/// nœuds avec leurs transformations — ce que les chargeurs d'assets
/// simples ignorent —, résout les matériaux (diffuse PBR ou
/// SpecGloss, découpe alpha, transmission des vitres, glossiness) et
/// charge LUI-MÊME les images référencées : `add_layer` monte chaque
/// image dans le tableau commun et rend son numéro de couche.
/// Rend aussi les LAMPES de la scène (KHR_lights_punctual, les points
/// seulement — la directionnelle du fichier, c'est notre soleil).
/// Rendu en espace LOCAL de la scène : l'appelant pose l'instance.
pub fn load_gltf_scene(
    path: &str,
    add_layer: &mut dyn FnMut(image::RgbaImage) -> f32,
) -> anyhow::Result<(
    Vec<crate::raytracer::Triangle>,
    Vec<crate::raytracer::QuadLight>,
)> {
    use anyhow::Context;
    let doc = gltf::Gltf::open(path).with_context(|| format!("ouverture de {path}"))?;
    let dir = std::path::Path::new(path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."))
        .to_path_buf();
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for buffer in doc.buffers() {
        match buffer.source() {
            gltf::buffer::Source::Uri(uri) => {
                buffers.push(std::fs::read(dir.join(uri)).with_context(|| format!("buffer {uri}"))?);
            }
            gltf::buffer::Source::Bin => {
                buffers.push(doc.blob.clone().context("blob GLB absent")?);
            }
        }
    }

    // Chaque image ne se charge qu'UNE fois (mémoïse par index glTF).
    let mut image_cache: std::collections::HashMap<usize, f32> = std::collections::HashMap::new();
    let mut layer_of = |img: gltf::Image, add_layer: &mut dyn FnMut(image::RgbaImage) -> f32| -> f32 {
        if let Some(&l) = image_cache.get(&img.index()) {
            return l;
        }
        let layer = match img.source() {
            gltf::image::Source::Uri { uri, .. } => match image::open(dir.join(uri)) {
                Ok(i) => add_layer(i.to_rgba8()),
                Err(err) => {
                    log::warn!("scène : image {uri} illisible ({err}) — couche blanche");
                    0.0
                }
            },
            gltf::image::Source::View { .. } => 0.0,
        };
        image_cache.insert(img.index(), layer);
        layer
    };

    let mut tris = Vec::new();
    let mut lights = Vec::new();
    let scene = doc.scenes().next().context("scène absente")?;
    let mut stack: Vec<(gltf::Node, glam::Mat4)> = scene
        .nodes()
        .map(|n| (n, glam::Mat4::IDENTITY))
        .collect();
    while let Some((node, parent)) = stack.pop() {
        let m = parent * glam::Mat4::from_cols_array_2d(&node.transform().matrix());
        for child in node.children() {
            stack.push((child, m));
        }
        if let Some(light) = node.light() {
            if matches!(light.kind(), gltf::khr_lights_punctual::Kind::Point) {
                let p = m.transform_point3(glam::Vec3::ZERO);
                let c = light.color();
                let s = light.intensity() * PUNCTUAL_INTENSITY_SCALE
                    / (PUNCTUAL_QUAD_SIDE * PUNCTUAL_QUAD_SIDE);
                let h = PUNCTUAL_QUAD_SIDE * 0.5;
                // Panneau horizontal centré sur le point ; l'évaluation
                // est deux-faces, l'orientation exacte importe peu.
                lights.push(crate::raytracer::QuadLight::new(
                    p - glam::Vec3::new(h, 0.0, h),
                    glam::Vec3::new(PUNCTUAL_QUAD_SIDE, 0.0, 0.0),
                    glam::Vec3::new(0.0, 0.0, PUNCTUAL_QUAD_SIDE),
                    [c[0] * s, c[1] * s, c[2] * s],
                ));
            }
        }
        let Some(mesh) = node.mesh() else { continue };
        // Les normales par la rotation seule : l'échelle uniforme se
        // lave à la normalisation (comme partout ailleurs chez nous).
        let rot = glam::Mat3::from_mat4(m);
        for prim in mesh.primitives() {
            let mat = prim.material();
            let mut base_layer = 0.0f32;
            let mut tint = [1.0f32; 3];
            let mut roughness = 0.9f32;
            if let Some(sg) = mat.pbr_specular_glossiness() {
                let f = sg.diffuse_factor();
                tint = [f[0], f[1], f[2]];
                roughness = 1.0 - sg.glossiness_factor();
                if let Some(info) = sg.diffuse_texture() {
                    base_layer = layer_of(info.texture().source(), add_layer);
                }
            } else {
                let pbr = mat.pbr_metallic_roughness();
                let f = pbr.base_color_factor();
                tint = [f[0], f[1], f[2]];
                roughness = pbr.roughness_factor();
                if let Some(info) = pbr.base_color_texture() {
                    base_layer = layer_of(info.texture().source(), add_layer);
                }
            }
            // Les VITRES : la transmission fait le verre, le Fresnel
            // fait les reflets — c'est notre chemin de verre standard.
            let glass = mat
                .transmission()
                .is_some_and(|t| t.transmission_factor() > 0.5);
            // Découpes et voiles : la découpe alpha, opaque aux rayons
            // d'ombre (le compromis sans OMM, comme notre feuillage).
            let cutout = base_layer > 0.5
                && !matches!(mat.alpha_mode(), gltf::material::AlphaMode::Opaque);

            let reader = prim.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
            let Some(pos_it) = reader.read_positions() else { continue };
            let positions: Vec<[f32; 3]> = pos_it.collect();
            let normals: Vec<[f32; 3]> = match reader.read_normals() {
                Some(it) => it.collect(),
                None => vec![[0.0, 1.0, 0.0]; positions.len()],
            };
            let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(it) => it.into_f32().collect(),
                None => vec![[0.0, 0.0]; positions.len()],
            };
            let indices: Vec<u32> = match reader.read_indices() {
                Some(it) => it.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            for tri in indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let mut t = crate::raytracer::Triangle::smooth(
                    m.transform_point3(positions[a].into()),
                    m.transform_point3(positions[b].into()),
                    m.transform_point3(positions[c].into()),
                    (rot * glam::Vec3::from(normals[a])).normalize_or_zero(),
                    (rot * glam::Vec3::from(normals[b])).normalize_or_zero(),
                    (rot * glam::Vec3::from(normals[c])).normalize_or_zero(),
                    tint,
                    0.04,
                )
                .with_uvs(uvs[a], uvs[b], uvs[c])
                .with_roughness(roughness.clamp(0.05, 1.0));
                t.textured = base_layer;
                if cutout {
                    t.alpha_mask = 2.0;
                }
                if glass {
                    t.transmission = 1.0;
                    t.reflectivity = 0.04;
                }
                // Matière qui BRILLE (ampoules, guirlandes, enseignes) :
                // emission porte le FACTEUR, et le chemin CONTINUE (glow)
                // — une émission nue en ferait une lampe : le chemin s'y
                // arrêterait et le MIS lirait des champs détournés
                // (aire, index) qui n'existent pas ici. Avec une texture
                // émissive : facteur × texture (l'abat-jour garde son
                // dégradé) ; sans (ou illisible) : marqueur -1, facteur
                // constant.
                let e = mat.emissive_factor();
                if e != [0.0, 0.0, 0.0] {
                    t.emission = e;
                    t.emissive_tex = match mat.emissive_texture() {
                        Some(info) => {
                            let l = layer_of(info.texture().source(), add_layer);
                            if l > 0.5 { l } else { -1.0 }
                        }
                        None => -1.0,
                    };
                }
                tris.push(t);
            }
        }
    }
    Ok((tris, lights))
}

/// ÉCLAIRCIT un feuillage SANS le déformer : les triangles sont
/// regroupés en ÎLOTS (composantes connexes par sommets partagés — une
/// feuille et sa tige forment un îlot), et un îlot sur `keep_den`
/// disparaît EN ENTIER, `keep_num` survivent. Aucun sommet ne bouge :
/// ni cartes déformées, ni feuilles coupées — la leçon de la
/// décimation par grille, qui rognait les feuilles et laissait
/// flotter les couronnes sans brindilles.
pub fn thin_foliage(
    tris: &[crate::raytracer::Triangle],
    keep_num: u32,
    keep_den: u32,
) -> Vec<crate::raytracer::Triangle> {
    use std::collections::HashMap;
    // Union-find sur les positions EXACTES (mêmes octets) : les sommets
    // d'une même feuille sortent du même accesseur glTF, ils se
    // retrouvent au bit près.
    let mut parent: Vec<u32> = (0..tris.len() as u32 * 3).collect();
    fn find(parent: &mut [u32], mut i: u32) -> u32 {
        while parent[i as usize] != i {
            parent[i as usize] = parent[parent[i as usize] as usize];
            i = parent[i as usize];
        }
        i
    }
    let mut seen: HashMap<[u32; 3], u32> = HashMap::new();
    for (ti, t) in tris.iter().enumerate() {
        for (k, v) in [t.v0, t.v1, t.v2].into_iter().enumerate() {
            let id = (ti * 3 + k) as u32;
            let key = [v[0].to_bits(), v[1].to_bits(), v[2].to_bits()];
            match seen.entry(key) {
                std::collections::hash_map::Entry::Occupied(e) => {
                    let (a, b) = (find(&mut parent, *e.get()), find(&mut parent, id));
                    parent[a as usize] = b;
                }
                std::collections::hash_map::Entry::Vacant(e) => {
                    e.insert(id);
                }
            }
        }
        // Les trois sommets du triangle sont du même îlot, évidemment.
        let a = find(&mut parent, (ti * 3) as u32);
        let b = find(&mut parent, (ti * 3 + 1) as u32);
        let c = find(&mut parent, (ti * 3 + 2) as u32);
        parent[a as usize] = c;
        parent[b as usize] = c;
    }
    // Le sort de chaque îlot : un hachage déterministe de sa racine.
    let mut out = Vec::new();
    for (ti, t) in tris.iter().enumerate() {
        let root = find(&mut parent, (ti * 3) as u32);
        let mut h = root
            .wrapping_mul(0x9E37_79B9)
            .wrapping_add(0x85EB_CA6B);
        h = h.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
        let word = ((h >> ((h >> 28) + 4)) ^ h).wrapping_mul(277_803_737);
        if ((word >> 22) ^ word) % keep_den < keep_num {
            out.push(*t);
        }
    }
    out
}

/// Charge les VARIANTES d'un glTF de végétation Megascans : un jeu de
/// triangles par mesh dont le nom finit par `suffix` (p. ex. « _LOD2 » —
/// les bouquets d'herbe portent 8 variantes × 4 niveaux de détail).
/// Chaque variante est recalée base à y = 0. Les cartes passées : la
/// couleur porte l'OPACITÉ en alpha (les brins sont des découpes),
/// d'où `alpha_mask` levé sur chaque triangle.
pub fn load_gltf_variants(
    path: &str,
    suffix: &str,
    base_layer: f32,
    normal_layer: f32,
    rough_layer: f32,
) -> anyhow::Result<Vec<Vec<crate::raytracer::Triangle>>> {
    use anyhow::Context;
    let doc = gltf::Gltf::open(path).with_context(|| format!("ouverture de {path}"))?;
    let dir = std::path::Path::new(path)
        .parent()
        .unwrap_or_else(|| std::path::Path::new("."));
    let mut buffers: Vec<Vec<u8>> = Vec::new();
    for buffer in doc.buffers() {
        match buffer.source() {
            gltf::buffer::Source::Uri(uri) => {
                buffers.push(std::fs::read(dir.join(uri)).with_context(|| format!("buffer {uri}"))?);
            }
            gltf::buffer::Source::Bin => {
                buffers.push(doc.blob.clone().context("blob GLB absent")?);
            }
        }
    }
    let mut variants = Vec::new();
    for mesh in doc.meshes() {
        if !mesh.name().is_some_and(|n| n.ends_with(suffix)) {
            continue;
        }
        let mut tris = Vec::new();
        let mut min_y = f32::INFINITY;
        for prim in mesh.primitives() {
            let reader = prim.reader(|b| buffers.get(b.index()).map(|v| v.as_slice()));
            let positions: Vec<[f32; 3]> =
                reader.read_positions().context("positions absentes")?.collect();
            let normals: Vec<[f32; 3]> = match reader.read_normals() {
                Some(it) => it.collect(),
                None => vec![[0.0, 1.0, 0.0]; positions.len()],
            };
            let uvs: Vec<[f32; 2]> = match reader.read_tex_coords(0) {
                Some(it) => it.into_f32().collect(),
                None => vec![[0.0, 0.0]; positions.len()],
            };
            let indices: Vec<u32> = match reader.read_indices() {
                Some(it) => it.into_u32().collect(),
                None => (0..positions.len() as u32).collect(),
            };
            for p in &positions {
                min_y = min_y.min(p[1]);
            }
            for tri in indices.chunks_exact(3) {
                let (a, b, c) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                let mut t = crate::raytracer::Triangle::smooth(
                    positions[a].into(),
                    positions[b].into(),
                    positions[c].into(),
                    normals[a].into(),
                    normals[b].into(),
                    normals[c].into(),
                    [1.0, 1.0, 1.0],
                    0.02,
                )
                .with_uvs(uvs[a], uvs[b], uvs[c])
                .with_roughness(1.0);
                t.textured = base_layer;
                t.normal_tex = normal_layer;
                t.rough_tex = rough_layer;
                // 2.0 = FEUILLAGE : découpe alpha pour les rayons qui
                // regardent, mais OPAQUE pour les rayons d'ombre. Sans
                // OMM matériel (RTX 40+), chaque rayon d'ombre qui
                // traverse une touffe marcherait de trou en trou — des
                // dizaines de relances + lectures de texture. L'ombre
                // d'un brin devient celle de son carton : invisible dans
                // une touffe dense, et c'est le compromis standard.
                t.alpha_mask = 2.0;
                tris.push(t);
            }
        }
        if min_y.is_finite() {
            for t in &mut tris {
                t.v0[1] -= min_y;
                t.v1[1] -= min_y;
                t.v2[1] -= min_y;
            }
        }
        if !tris.is_empty() {
            variants.push(tris);
        }
    }
    Ok(variants)
}

#[cfg(test)]
mod qem_tests {
    use super::simplify_qem;
    use crate::raytracer::Triangle;
    use glam::Vec3;

    /// Une grille plane n×n (2n² triangles) sur [0, n]².
    fn plane(n: usize) -> Vec<Triangle> {
        let mut out = Vec::new();
        for j in 0..n {
            for i in 0..n {
                let p = |x: usize, z: usize| Vec3::new(x as f32, 0.0, z as f32);
                let (a, b, c, d) = (p(i, j), p(i + 1, j), p(i + 1, j + 1), p(i, j + 1));
                out.push(Triangle::flat(a, b, c, [0.5; 3], 0.04));
                out.push(Triangle::flat(a, c, d, [0.5; 3], 0.04));
            }
        }
        out
    }

    #[test]
    fn la_simplification_atteint_sa_cible_sans_bouger_la_frontiere() {
        let n = 16;
        let tris = plane(n);
        let out = simplify_qem(&tris, tris.len() / 4);
        assert!(
            out.len() <= tris.len() / 4 + 8,
            "cible manquée : {} → {}",
            tris.len(),
            out.len()
        );
        // Tous les sommets de sortie restent sur le plan (les quadriques
        // d'un plan n'inventent pas de relief)…
        for t in &out {
            for v in [t.v0, t.v1, t.v2] {
                assert!(v[1].abs() < 1e-4, "sommet hors plan : {v:?}");
            }
        }
        // …et le BORD est intact : tout sommet de sortie posé sur le
        // périmètre est un sommet ENTIER d'origine (verrouillé, jamais
        // déplacé).
        let nf = n as f32;
        for t in &out {
            for v in [t.v0, t.v1, t.v2] {
                let on_border = v[0].abs() < 1e-4
                    || v[2].abs() < 1e-4
                    || (v[0] - nf).abs() < 1e-4
                    || (v[2] - nf).abs() < 1e-4;
                if on_border {
                    assert!(
                        (v[0] - v[0].round()).abs() < 1e-4
                            && (v[2] - v[2].round()).abs() < 1e-4,
                        "sommet de bord déplacé : {v:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn une_soupe_sous_la_cible_ressort_telle_quelle() {
        let tris = plane(2);
        let out = simplify_qem(&tris, 100);
        assert_eq!(out.len(), tris.len());
    }

    /// L'invariant central de la hiérarchie : quelle que soit la coupe,
    /// la surface est couverte EXACTEMENT une fois. Sur un plan à bord
    /// verrouillé, l'aire est le juge parfait : un trou la fait baisser,
    /// un recouvrement la fait monter.
    #[test]
    fn le_dag_couvre_le_plan_a_toutes_les_coupes() {
        use super::{build_cluster_dag, dag_cut};
        let n = 32; // 2048 triangles → 16 amas-feuilles
        let tris = plane(n);
        let dag = build_cluster_dag(&tris, 128);
        assert!(dag.clusters.len() > 16, "hiérarchie sans étages");
        for c in &dag.clusters {
            assert!(
                c.info.own_error < c.info.parent_error,
                "erreurs non croissantes : {} ≥ {}",
                c.info.own_error,
                c.info.parent_error
            );
        }
        // La coupe fine, c'est la géométrie d'origine.
        assert_eq!(dag_cut(&dag, 0.0).len(), tris.len());
        let area = |ts: &[Triangle]| -> f64 {
            ts.iter()
                .map(|t| {
                    let e1 = Vec3::from(t.v1) - Vec3::from(t.v0);
                    let e2 = Vec3::from(t.v2) - Vec3::from(t.v0);
                    e1.cross(e2).length() as f64 * 0.5
                })
                .sum()
        };
        let full = area(&tris);
        // Toutes les frontières de la hiérarchie, et un τ entre chaque.
        let mut taus: Vec<f32> = dag
            .clusters
            .iter()
            .map(|c| c.info.own_error)
            .chain([f32::INFINITY])
            .collect();
        taus.sort_by(f32::total_cmp);
        taus.dedup();
        for tau in taus {
            let cut = dag_cut(&dag, tau);
            assert!(!cut.is_empty(), "coupe vide à τ = {tau}");
            let a = area(&cut);
            assert!(
                (a - full).abs() < full * 1e-3,
                "aire {a} ≠ {full} à τ = {tau} ({} triangles)",
                cut.len()
            );
        }
        // Et la coupe grossière réduit vraiment.
        let coarse = dag_cut(&dag, f32::INFINITY);
        assert!(
            coarse.len() * 2 < tris.len(),
            "les racines ne simplifient rien : {} → {}",
            tris.len(),
            coarse.len()
        );
    }

    /// Le cache disque rend le MÊME DAG au bit près — et un cache
    /// d'une autre soupe est refusé (le hachage scelle l'entrée).
    #[test]
    fn le_cache_du_dag_rend_le_meme_au_bit_pres() {
        use super::cluster_dag_cached;
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../../target/dag-cache");
        let path = format!("{dir}/test-roundtrip.dag");
        let _ = std::fs::remove_file(&path);
        let tris = plane(16);
        let cuit = cluster_dag_cached(&tris, 128, &path);
        let relu = cluster_dag_cached(&tris, 128, &path);
        assert_eq!(cuit.clusters.len(), relu.clusters.len());
        for (a, b) in cuit.clusters.iter().zip(&relu.clusters) {
            assert_eq!(
                bytemuck::bytes_of(&a.info),
                bytemuck::bytes_of(&b.info),
                "fiche divergente après relecture"
            );
            assert_eq!(
                bytemuck::cast_slice::<_, u8>(&a.tris),
                bytemuck::cast_slice::<_, u8>(&b.tris),
                "triangles divergents après relecture"
            );
        }
        // Une autre soupe ne doit PAS relire ce cache : elle recuit —
        // sa coupe fine (τ = 0) rend SA géométrie, pas celle du cache.
        let autres = plane(8);
        let recuit = cluster_dag_cached(&autres, 128, &path);
        assert_eq!(
            super::dag_cut(&recuit, 0.0).len(),
            autres.len(),
            "le cache d'une autre soupe a été accepté"
        );
        let _ = std::fs::remove_file(&path);
    }

    /// La coupe PAR ŒIL garde le même pavage exact, quel que soit
    /// l'œil : de tout près (tout fin), de très loin (tout grossier),
    /// et surtout DE CÔTÉ — un bout du plan fin, l'autre grossier, et
    /// l'aire toujours conservée aux frontières entre les deux.
    #[test]
    fn la_coupe_par_oeil_couvre_le_plan_de_partout() {
        use super::{build_cluster_dag, cluster_selected};
        let n = 32;
        let tris = plane(n);
        let dag = build_cluster_dag(&tris, 128);
        let area = |ts: &[Triangle]| -> f64 {
            ts.iter()
                .map(|t| {
                    let e1 = Vec3::from(t.v1) - Vec3::from(t.v0);
                    let e2 = Vec3::from(t.v2) - Vec3::from(t.v0);
                    e1.cross(e2).length() as f64 * 0.5
                })
                .sum()
        };
        let full = area(&tris);
        let eyes = [
            [16.0f32, 2.0, 16.0],   // au-dessus du centre, tout près
            [0.0, 1.0, 0.0],        // posé sur un coin
            [-40.0, 8.0, 16.0],     // de côté : fin devant, gros derrière
            [16.0, 400.0, 16.0],    // très loin : les racines
            [200.0, 30.0, -100.0],  // loin en biais
        ];
        for eye in eyes {
            for err_per_m in [0.0005f32, 0.002, 0.02] {
                let cut: Vec<Triangle> = dag
                    .clusters
                    .iter()
                    .filter(|c| cluster_selected(&c.info, eye, err_per_m))
                    .flat_map(|c| c.tris.iter().copied())
                    .collect();
                assert!(!cut.is_empty(), "coupe vide, œil {eye:?}, {err_per_m}");
                let a = area(&cut);
                assert!(
                    (a - full).abs() < full * 1e-3,
                    "aire {a} ≠ {full}, œil {eye:?}, budget {err_per_m} ({} tris)",
                    cut.len()
                );
            }
        }
    }
}
