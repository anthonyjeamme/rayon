//! Modèle animé par squelette (« skinning »), chargé depuis un .glb.
//!
//! C'est la technologie de tous les personnages de jeu (et des exports
//! Mixamo). Trois ingrédients dans le fichier :
//!
//! - le **maillage au repos** (la « bind pose », bras en T ou en A), où
//!   chaque sommet connaît jusqu'à 4 **os** qui l'influencent, avec un
//!   poids chacun (l'épaule tire un peu, le coude beaucoup…) ;
//! - le **squelette** : une hiérarchie d'os — bouger l'épaule emporte le
//!   coude, qui emporte la main ;
//! - l'**animation** : des poses clés datées, pour chaque os. Entre deux
//!   clés, on interpole.
//!
//! À chaque frame : échantillonner l'animation → calculer la matrice de
//! chaque os → chaque sommet = mélange pondéré de « où mes os m'emmènent ».
//! Tout est fonction pure du temps : déterministe, donc testable.

use anyhow::{Context, Result};
use glam::{Mat4, Quat, Vec3};

use crate::raytracer::Triangle;

/// Un os animable : sa transformation locale au repos, et son parent.
struct Node {
    translation: Vec3,
    rotation: Quat,
    scale: Vec3,
    parent: Option<usize>,
}

enum ChannelValues {
    Translation(Vec<Vec3>),
    Rotation(Vec<Quat>),
    Scale(Vec<Vec3>),
}

/// Une piste d'animation : les poses clés d'UNE propriété d'UN os.
struct Channel {
    node: usize,
    times: Vec<f32>,
    values: ChannelValues,
}

/// Un sommet au repos, avec ses attaches au squelette.
struct SkinVertex {
    position: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    joints: [u16; 4],
    weights: [f32; 4],
}

pub struct SkinnedModel {
    nodes: Vec<Node>,
    channels: Vec<Channel>,
    duration: f32,
    /// Les os du skin : indices de nodes + leur « inverse bind matrix »
    /// (le passage du repère du modèle au repère local de l'os, au repos).
    joints: Vec<usize>,
    inverse_bind: Vec<Mat4>,
    vertices: Vec<SkinVertex>,
    indices: Vec<u32>,
    /// Où poser le modèle dans notre scène (calculé pour qu'il tienne
    /// debout sur le sol, à l'endroit demandé).
    placement: Mat4,
    albedo: [f32; 3],
    /// La texture « base color » du modèle, décodée (largeur, hauteur,
    /// pixels RGBA8) — None si le modèle n'en a pas.
    pub base_color: Option<(u32, u32, Vec<u8>)>,
    /// L'emplacement de texture que les triangles annoncent au shader
    /// (1.0 = première texture, 2.0 = deuxième…). Posé par la scène.
    pub texture_slot: f32,
    // Tampons réutilisés à chaque frame (zéro allocation en régime établi).
    locals: Vec<Mat4>,
    globals: Vec<Mat4>,
    joint_matrices: Vec<Mat4>,
    skinned: Vec<(Vec3, Vec3)>,
}

impl SkinnedModel {
    /// Charge un .glb : premier maillage « skinné », première animation.
    ///
    /// `ground` : où poser les pieds du modèle dans la scène.
    /// `facing_rad` : rotation autour de la verticale (les conventions
    /// d'orientation varient d'un export à l'autre — π retourne le modèle).
    /// Les textures ne sont PAS décodées (pas encore de matériaux) : un
    /// export Mixamo de 125 Mo se charge donc sans douleur.
    pub fn from_glb(
        bytes: &[u8],
        target_height: f32,
        albedo: [f32; 3],
        ground: Vec3,
        facing_rad: f32,
    ) -> Result<Self> {
        let gltf_data = gltf::Gltf::from_slice(bytes).context("lecture du .glb")?;
        let doc = gltf_data.document;
        let blob = gltf_data.blob.context("glb sans chunk binaire")?;
        // L'accès aux données brutes : dans un .glb, tout vit dans le
        // chunk binaire unique. (Les .gltf à fichiers séparés viendront
        // si le besoin arrive.)
        let get_buffer = |b: gltf::Buffer| -> Option<&[u8]> {
            match b.source() {
                gltf::buffer::Source::Bin => Some(blob.as_slice()),
                gltf::buffer::Source::Uri(_) => None,
            }
        };

        // --- Le squelette : tous les nœuds, avec leur parent -------------
        let mut nodes: Vec<Node> = doc
            .nodes()
            .map(|n| {
                let (t, r, s) = n.transform().decomposed();
                Node {
                    translation: Vec3::from(t),
                    rotation: Quat::from_array(r),
                    scale: Vec3::from(s),
                    parent: None,
                }
            })
            .collect();
        for node in doc.nodes() {
            for child in node.children() {
                nodes[child.index()].parent = Some(node.index());
            }
        }

        // --- L'animation : la première du fichier ------------------------
        let animation = doc.animations().next().context("aucune animation")?;
        let mut channels = Vec::new();
        let mut duration = 0.0f32;
        for channel in animation.channels() {
            let reader = channel.reader(get_buffer);
            let times: Vec<f32> = reader.read_inputs().context("clés de temps")?.collect();
            duration = duration.max(times.last().copied().unwrap_or(0.0));
            let values = match reader.read_outputs().context("valeurs d'animation")? {
                gltf::animation::util::ReadOutputs::Translations(it) => {
                    ChannelValues::Translation(it.map(Vec3::from).collect())
                }
                gltf::animation::util::ReadOutputs::Rotations(it) => {
                    ChannelValues::Rotation(it.into_f32().map(Quat::from_array).collect())
                }
                gltf::animation::util::ReadOutputs::Scales(it) => {
                    ChannelValues::Scale(it.map(Vec3::from).collect())
                }
                // Les « morph targets » (déformation sans squelette) : plus tard.
                gltf::animation::util::ReadOutputs::MorphTargetWeights(_) => continue,
            };
            channels.push(Channel {
                node: channel.target().node().index(),
                times,
                values,
            });
        }

        // --- Le maillage : le premier nœud qui porte mesh + skin ---------
        let skinned_nodes = doc
            .nodes()
            .filter(|n| n.mesh().is_some() && n.skin().is_some())
            .count();
        if skinned_nodes > 1 {
            log::warn!("{skinned_nodes} maillages skinnés dans le fichier, seul le premier est chargé");
        }
        let mesh_node = doc
            .nodes()
            .find(|n| n.mesh().is_some() && n.skin().is_some())
            .context("aucun maillage skinné")?;
        let mesh = mesh_node.mesh().unwrap();

        // --- Le skin DE CE MAILLAGE : os + inverse bind matrices ---------
        // (pas « le premier skin du fichier » : rien ne dit que c'est le bon)
        let skin = mesh_node.skin().unwrap();
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let reader = skin.reader(get_buffer);
        let inverse_bind: Vec<Mat4> = reader
            .read_inverse_bind_matrices()
            .context("inverse bind matrices")?
            .map(|m| Mat4::from_cols_array_2d(&m))
            .collect();

        // La texture « base color » du premier matériau : décodée depuis
        // le chunk binaire (JPEG/PNG). On ignore les autres cartes
        // (normales, métal/rugosité…) pour l'instant.
        let base_color = mesh
            .primitives()
            .next()
            .and_then(|p| {
                p.material()
                    .pbr_metallic_roughness()
                    .base_color_texture()
            })
            .and_then(|info| match info.texture().source().source() {
                gltf::image::Source::View { view, .. } => {
                    let start = view.offset();
                    let bytes = &blob[start..start + view.length()];
                    match image::load_from_memory(bytes) {
                        Ok(img) => {
                            let rgba = img.to_rgba8();
                            let (w, h) = rgba.dimensions();
                            log::info!("texture base color : {w}x{h}");
                            Some((w, h, rgba.into_raw()))
                        }
                        Err(err) => {
                            log::warn!("texture base color illisible : {err}");
                            None
                        }
                    }
                }
                gltf::image::Source::Uri { .. } => None,
            });

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        for primitive in mesh.primitives() {
            let reader = primitive.reader(get_buffer);
            let base = vertices.len() as u32;
            let positions = reader.read_positions().context("positions")?;
            let normals: Vec<[f32; 3]> = reader.read_normals().context("normales")?.collect();
            let uvs: Option<Vec<[f32; 2]>> = reader
                .read_tex_coords(0)
                .map(|t| t.into_f32().collect());
            if uvs.is_none() {
                log::warn!("pas de TEXCOORD_0 sur ce maillage — texture ignorée");
            }
            let joints_v: Vec<[u16; 4]> = reader
                .read_joints(0)
                .context("influences (joints)")?
                .into_u16()
                .collect();
            let weights: Vec<[f32; 4]> = reader
                .read_weights(0)
                .context("poids")?
                .into_f32()
                .collect();
            for (i, p) in positions.enumerate() {
                vertices.push(SkinVertex {
                    position: Vec3::from(p),
                    normal: Vec3::from(normals[i]),
                    uv: uvs.as_ref().map_or([0.0; 2], |u| u[i]),
                    joints: joints_v[i],
                    weights: weights[i],
                });
            }
            indices.extend(
                reader
                    .read_indices()
                    .context("indices")?
                    .into_u32()
                    .map(|i| base + i),
            );
        }

        let node_count = nodes.len();
        let joint_count = joints.len();
        let mut model = Self {
            nodes,
            channels,
            duration: duration.max(1e-3),
            joints,
            inverse_bind,
            vertices,
            indices,
            placement: Mat4::IDENTITY,
            albedo,
            base_color,
            texture_slot: 1.0,
            locals: vec![Mat4::IDENTITY; node_count],
            globals: vec![Mat4::IDENTITY; node_count],
            joint_matrices: vec![Mat4::IDENTITY; joint_count],
            skinned: Vec::new(),
        };

        // --- Le placement : mesurer la pose t=0 et poser le modèle debout
        //     sur le sol, à la hauteur demandée. --------------------------
        let mut scratch = Vec::new();
        model.append_triangles(0.0, &mut scratch);
        let mut bmin = Vec3::splat(f32::INFINITY);
        let mut bmax = Vec3::splat(f32::NEG_INFINITY);
        for t in &scratch {
            for v in [t.v0, t.v1, t.v2] {
                bmin = bmin.min(Vec3::from(v));
                bmax = bmax.max(Vec3::from(v));
            }
        }
        let height = (bmax.y - bmin.y).max(1e-3);
        let scale = target_height / height;
        let center = (bmin + bmax) * 0.5;
        // centrer → orienter → poser au sol, à sa place.
        model.placement =
            Mat4::from_translation(Vec3::new(ground.x, ground.y - bmin.y * scale, ground.z))
                * Mat4::from_rotation_y(facing_rad)
                * Mat4::from_translation(Vec3::new(-center.x * scale, 0.0, -center.z * scale))
                * Mat4::from_scale(Vec3::splat(scale));

        log::info!(
            "modèle skinné : {} sommets, {} triangles, {} os, animation de {:.2}s",
            model.vertices.len(),
            model.indices.len() / 3,
            model.joints.len(),
            model.duration
        );
        Ok(model)
    }

    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Matrice globale du nœud `i` : celle du parent (calculée d'abord,
    /// récursivement) × la locale.
    fn compute_global(&mut self, i: usize, computed: &mut [bool]) {
        if computed[i] {
            return;
        }
        computed[i] = true; // avant la récursion : coupe les cycles
        self.globals[i] = match self.nodes[i].parent {
            Some(p) => {
                self.compute_global(p, computed);
                self.globals[p] * self.locals[i]
            }
            None => self.locals[i],
        };
    }

    /// La pose au temps `time` (l'animation boucle), en triangles prêts
    /// pour le raytracer. Fonction pure du temps : déterministe.
    pub fn append_triangles(&mut self, time: f32, out: &mut Vec<Triangle>) {
        let t = time % self.duration;

        // 1. Échantillonner l'animation : partir des transformations au
        //    repos, écraser celles que les pistes animent, puis recomposer
        //    les matrices locales.
        let mut trs: Vec<(Vec3, Quat, Vec3)> = self
            .nodes
            .iter()
            .map(|n| (n.translation, n.rotation, n.scale))
            .collect();
        for channel in &self.channels {
            let (k, frac) = keyframe(&channel.times, t);
            let entry = &mut trs[channel.node];
            match &channel.values {
                ChannelValues::Translation(v) => {
                    entry.0 = v[k].lerp(v[(k + 1).min(v.len() - 1)], frac);
                }
                ChannelValues::Rotation(v) => {
                    entry.1 = v[k].slerp(v[(k + 1).min(v.len() - 1)], frac);
                }
                ChannelValues::Scale(v) => {
                    entry.2 = v[k].lerp(v[(k + 1).min(v.len() - 1)], frac);
                }
            }
        }
        for (i, (tr, ro, sc)) in trs.iter().enumerate() {
            self.locals[i] = Mat4::from_scale_rotation_translation(*sc, *ro, *tr);
        }

        // 2. Du local au global : chaque os hérite de son parent.
        //    ATTENTION : rien ne garantit que les parents précèdent les
        //    enfants dans le tableau (les exports Mixamo ne le font pas !).
        //    On remonte donc la chaîne à la demande, avec mémoïsation.
        let mut computed = vec![false; self.nodes.len()];
        for i in 0..self.nodes.len() {
            self.compute_global(i, &mut computed);
        }

        // 3. La matrice finale de chaque os : « annule la pose au repos,
        //    applique la pose actuelle » — plus notre placement de scène.
        for (j, &node_index) in self.joints.iter().enumerate() {
            self.joint_matrices[j] =
                self.placement * self.globals[node_index] * self.inverse_bind[j];
        }

        // 4. Le skinning : chaque sommet suit ses (≤4) os, pondérés.
        //    (un sommet est partagé par ~6 triangles : on le skinne UNE fois)
        self.skinned.clear();
        for i in 0..self.vertices.len() {
            let v = &self.vertices[i];
            let mut m = Mat4::ZERO;
            for k in 0..4 {
                if v.weights[k] > 0.0 {
                    m += self.joint_matrices[v.joints[k] as usize] * v.weights[k];
                }
            }
            let position = m.transform_point3(v.position);
            let normal = m.transform_vector3(v.normal).normalize_or_zero();
            self.skinned.push((position, normal));
        }

        // Avec une texture, l'albedo uni s'efface (blanc) : la couleur
        // vient des UV, échantillonnés par le shader à chaque impact.
        let textured = self.base_color.is_some();
        let albedo = if textured { [1.0; 3] } else { self.albedo };
        for tri in self.indices.chunks_exact(3) {
            let (p0, n0) = self.skinned[tri[0] as usize];
            let (p1, n1) = self.skinned[tri[1] as usize];
            let (p2, n2) = self.skinned[tri[2] as usize];
            let mut t = Triangle::smooth(p0, p1, p2, n0, n1, n2, albedo, 0.03, false)
                .with_roughness(0.55);
            if textured {
                t = t.with_uvs(
                    self.vertices[tri[0] as usize].uv,
                    self.vertices[tri[1] as usize].uv,
                    self.vertices[tri[2] as usize].uv,
                );
                t.textured = self.texture_slot;
            }
            out.push(t);
        }
    }
}

#[cfg(test)]
mod probe {
    /// Diagnostic : la liste des primitives et matériaux de chaque glb —
    /// combien de textures base color distinctes le modèle porte VRAIMENT.
    /// `cargo test -p engine --lib -- --ignored dump_glb_materials --nocapture`
    #[test]
    #[ignore]
    fn dump_glb_materials() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
        for file in ["Alien.glb", "Goat.glb"] {
            let Ok(bytes) = std::fs::read(format!("{root}{file}")) else {
                eprintln!("{file} absent");
                continue;
            };
            let gltf = gltf::Gltf::from_slice(&bytes).expect("glb illisible");
            let doc = gltf.document;
            eprintln!("=== {file} ===");
            for mesh in doc.meshes() {
                eprintln!(
                    "maillage {:?} : {} primitives",
                    mesh.name(),
                    mesh.primitives().len()
                );
                for (i, p) in mesh.primitives().enumerate() {
                    let mat = p.material();
                    let pbr = mat.pbr_metallic_roughness();
                    let tex = pbr
                        .base_color_texture()
                        .map(|t| t.texture().source().index());
                    eprintln!(
                        "  primitive {i} : matériau {:?}, base color factor {:?}, \
                         image #{tex:?}, émissif {:?}, tex émissive {:?}, \
                         métal {:.2}, rugosité {:.2}",
                        mat.name(),
                        pbr.base_color_factor(),
                        mat.emissive_factor(),
                        mat.emissive_texture().map(|t| t.texture().source().index()),
                        pbr.metallic_factor(),
                        pbr.roughness_factor(),
                    );
                }
            }
            eprintln!(
                "{} images embarquées au total",
                doc.images().len()
            );
        }
    }
}

/// Trouve la pose clé qui précède `t`, et la fraction du chemin vers la
/// suivante (pour interpoler).
fn keyframe(times: &[f32], t: f32) -> (usize, f32) {
    if times.is_empty() || t <= times[0] {
        return (0, 0.0);
    }
    let k = match times.binary_search_by(|x| x.total_cmp(&t)) {
        Ok(i) => i,
        Err(i) => i - 1,
    };
    if k + 1 >= times.len() {
        return (times.len() - 1, 0.0);
    }
    let span = (times[k + 1] - times[k]).max(1e-6);
    (k, (t - times[k]) / span)
}
