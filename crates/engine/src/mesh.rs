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
    fn centroid(t: &crate::raytracer::Triangle) -> [f32; 3] {
        std::array::from_fn(|k| (t.v0[k] + t.v1[k] + t.v2[k]) / 3.0)
    }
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
    use std::collections::HashMap;
    if tris.len() <= target_tris {
        return tris.to_vec();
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
    let mut edge_faces: HashMap<(u32, u32), u32> = HashMap::new();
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
        }
        for (x, y) in [(f[0], f[1]), (f[1], f[2]), (f[2], f[0])] {
            let key = (x.min(y), x.max(y));
            *edge_faces.entry(key).or_insert(0) += 1;
        }
    }
    let mut locked = vec![false; nv];
    for (&(a, b), &count) in &edge_faces {
        if count == 1 {
            locked[a as usize] = true;
            locked[b as usize] = true;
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
    while live_faces > target_tris {
        let Some(Reverse(Cand(_, from, to, key))) = heap.pop() else {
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
    out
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
}
