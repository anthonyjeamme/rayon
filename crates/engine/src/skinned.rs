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

/// Le MÉLANGEUR piloté : un poids par clip, qui glisse linéairement vers
/// sa cible (1 pour le clip demandé, 0 pour les autres) en `fade`
/// secondes. Là où la playlist est une pure fonction du temps, le
/// mélangeur intègre — c'est le prix du contrôle : marche → course
/// demandé en PLEIN fondu repos → marche se mélange à trois clips sans
/// jamais sauter, chaque poids continuant son chemin.
struct Driven {
    target: usize,
    fade: f32,
    weights: Vec<f32>,
    last_time: Option<f32>,
}

/// Un CLIP : une animation complète (toutes ses pistes) et sa durée.
/// Le clip 0 vient du fichier du modèle ; les suivants de fichiers
/// d'animation « sans peau » (Mixamo), recalés sur NOTRE squelette par
/// le nom des os.
struct Clip {
    channels: Vec<Channel>,
    duration: f32,
}

/// Un sommet au repos, avec ses attaches au squelette.
struct SkinVertex {
    position: Vec3,
    normal: Vec3,
    uv: [f32; 2],
    joints: [u16; 4],
    weights: [f32; 4],
}

/// Un matériau d'une primitive glTF : de quoi peindre ses triangles.
/// (Mixamo découpe ses personnages en plusieurs primitives : combinaison,
/// tête, poils… chacune avec SA texture — les ignorer peint tout le corps
/// avec la première, appris avec un alien tout noir.)
pub struct Material {
    /// Indices dans `images` — None : couleur unie (`factor`).
    pub base_image: Option<usize>,
    /// Texture émissive (les rayures qui brillent) — None : pas de glow.
    pub emissive_image: Option<usize>,
    /// Le RELIEF (normal map) — None : normales lisses du maillage.
    pub normal_image: Option<usize>,
    /// La rugosité par texel. L'image glTF « metallic-roughness » est
    /// re-rangée au décodage : rugosité (canal G) copiée dans R, pour que
    /// le shader lise .r comme pour toute carte de rugosité. Le canal
    /// métallique n'est PAS lu : tous nos personnages ont un facteur
    /// métallique de 0, et glTF multiplie texture × facteur.
    pub rough_image: Option<usize>,
    /// « base color factor » glTF : multiplie la texture (ou la remplace).
    pub factor: [f32; 3],
    pub roughness: f32,
    /// DÉCOUPE alpha : le canal alpha de la texture de base perce la
    /// surface (poils, mèches — des cartons troués). Couvre les modes
    /// glTF Mask ET Blend : le path tracer tranche au seuil 0.5, un
    /// vrai dégradé de transparence attendra.
    pub alpha_cut: bool,
}

pub struct SkinnedModel {
    nodes: Vec<Node>,
    /// Le nom → l'indice de chaque os : la clef du recalage des clips
    /// venus d'autres fichiers (même rig Mixamo, autres indices).
    node_by_name: std::collections::HashMap<String, usize>,
    clips: Vec<Clip>,
    /// L'enchaînement scénarisé : (clip, durée) bouclés, avec un
    /// FONDU-ENCHAÎNÉ de `fade` secondes à chaque frontière. Vide :
    /// le clip 0 tourne en boucle (comportement historique).
    playlist: Vec<(usize, f32)>,
    fade: f32,
    /// Le mélangeur PILOTÉ (contrôleur de jeu) : prioritaire sur la
    /// playlist dès le premier appel à [`Self::drive`].
    driven: Option<Driven>,
    /// Les os du skin : indices de nodes + leur « inverse bind matrix »
    /// (le passage du repère du modèle au repère local de l'os, au repos).
    joints: Vec<usize>,
    inverse_bind: Vec<Mat4>,
    vertices: Vec<SkinVertex>,
    indices: Vec<u32>,
    /// Où poser le modèle dans notre scène (calculé pour qu'il tienne
    /// debout sur le sol, à l'endroit demandé).
    placement: Mat4,
    /// Les images décodées du modèle (RGBA8, dédupliquées) — la scène les
    /// range dans son tableau de textures GPU.
    pub images: Vec<(u32, u32, Vec<u8>)>,
    /// Les matériaux des primitives (leurs indices d'images).
    pub materials: Vec<Material>,
    /// Emplacements GPU par matériau, assignés par la scène :
    /// (base + 1, émissive + 1, relief + 1, rugosité + 1) — 0.0 = aucune.
    pub material_layers: Vec<(f32, f32, f32, f32)>,
    /// Le matériau de chaque triangle (indice dans `materials`).
    tri_material: Vec<u32>,
    // Tampons réutilisés à chaque frame (zéro allocation en régime établi).
    locals: Vec<Mat4>,
    globals: Vec<Mat4>,
    joint_matrices: Vec<Mat4>,
    skinned: Vec<(Vec3, Vec3)>,
    pose_a: Vec<(Vec3, Quat, Vec3)>,
    pose_b: Vec<(Vec3, Quat, Vec3)>,
    mix_scratch: Vec<(usize, f32)>,
}

/// Lit une animation glTF en Clip. `map_node` traduit un nœud du fichier
/// vers NOTRE squelette (identité pour le fichier du modèle, par NOM pour
/// un fichier d'animation seule) — None : la piste est ignorée.
fn read_clip(
    animation: &gltf::animation::Animation,
    blob: &[u8],
    map_node: &dyn Fn(&gltf::Node) -> Option<usize>,
) -> Result<Clip> {
    let mut channels = Vec::new();
    let mut duration = 0.0f32;
    for channel in animation.channels() {
        let Some(node) = map_node(&channel.target().node()) else {
            continue;
        };
        let reader = channel.reader(|b| match b.source() {
            gltf::buffer::Source::Bin => Some(blob),
            gltf::buffer::Source::Uri(_) => None,
        });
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
            node,
            times,
            values,
        });
    }
    Ok(Clip {
        channels,
        duration: duration.max(1e-3),
    })
}

/// La pose d'un clip au temps `t` (le clip boucle) : les TRS de chaque
/// os, en partant du repos et en écrasant ce que les pistes animent.
fn sample_clip(nodes: &[Node], clip: &Clip, time: f32, out: &mut Vec<(Vec3, Quat, Vec3)>) {
    let t = time % clip.duration;
    out.clear();
    out.extend(nodes.iter().map(|n| (n.translation, n.rotation, n.scale)));
    for channel in &clip.channels {
        let (k, frac) = keyframe(&channel.times, t);
        let entry = &mut out[channel.node];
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

        // --- L'animation : la première du fichier devient le clip 0 ------
        let animation = doc.animations().next().context("aucune animation")?;
        let base_clip = read_clip(&animation, &blob, &|n| Some(n.index()))?;
        let node_by_name: std::collections::HashMap<String, usize> = doc
            .nodes()
            .filter_map(|n| n.name().map(|s| (s.to_string(), n.index())))
            .collect();

        // --- Les maillages : TOUS les nœuds mesh + skin (Mixamo découpe
        //     parfois un personnage en plusieurs : corps, poils…) ---------
        let mesh_nodes: Vec<gltf::Node> = doc
            .nodes()
            .filter(|n| n.mesh().is_some() && n.skin().is_some())
            .collect();
        let first_node = mesh_nodes.first().context("aucun maillage skinné")?;

        // --- Le skin DU PREMIER MAILLAGE : os + inverse bind matrices ----
        // (pas « le premier skin du fichier » : rien ne dit que c'est le
        // bon). Les maillages accrochés à un AUTRE squelette sont ignorés.
        let skin = first_node.skin().unwrap();
        let joints: Vec<usize> = skin.joints().map(|j| j.index()).collect();
        let reader = skin.reader(get_buffer);
        let inverse_bind: Vec<Mat4> = reader
            .read_inverse_bind_matrices()
            .context("inverse bind matrices")?
            .map(|m| Mat4::from_cols_array_2d(&m))
            .collect();

        // Décode une image du chunk binaire (JPEG/PNG), avec mémoïsation :
        // deux matériaux partagent souvent la même image.
        fn decode_image(
            texture: gltf::texture::Texture,
            blob: &[u8],
            swizzle_mr: bool,
            images: &mut Vec<(u32, u32, Vec<u8>)>,
            cache: &mut std::collections::HashMap<(usize, bool), Option<usize>>,
        ) -> Option<usize> {
            let source = texture.source();
            let key = (source.index(), swizzle_mr);
            if let Some(slot) = cache.get(&key) {
                return *slot;
            }
            let slot = match source.source() {
                gltf::image::Source::View { view, .. } => {
                    let bytes = &blob[view.offset()..view.offset() + view.length()];
                    match image::load_from_memory(bytes) {
                        Ok(img) => {
                            let mut rgba = img.to_rgba8();
                            if swizzle_mr {
                                // La carte metallic-roughness re-rangée :
                                // rugosité (G) copiée dans R.
                                for px in rgba.pixels_mut() {
                                    px.0[0] = px.0[1];
                                }
                            }
                            let (w, h) = rgba.dimensions();
                            log::info!("texture décodée : {w}x{h}");
                            images.push((w, h, rgba.into_raw()));
                            Some(images.len() - 1)
                        }
                        Err(err) => {
                            log::warn!("texture illisible : {err}");
                            None
                        }
                    }
                }
                gltf::image::Source::Uri { .. } => None,
            };
            cache.insert(key, slot);
            slot
        }

        let mut images: Vec<(u32, u32, Vec<u8>)> = Vec::new();
        let mut image_cache = std::collections::HashMap::new();
        let mut materials: Vec<Material> = Vec::new();
        // Matériau glTF (par indice, None = matériau par défaut) → slot.
        let mut material_slots: std::collections::HashMap<Option<usize>, usize> =
            std::collections::HashMap::new();

        let mut vertices = Vec::new();
        let mut indices = Vec::new();
        let mut tri_material: Vec<u32> = Vec::new();
        for node in &mesh_nodes {
            if node.skin().unwrap().index() != skin.index() {
                log::warn!("maillage sur un autre squelette — ignoré");
                continue;
            }
            for primitive in node.mesh().unwrap().primitives() {
                let gmat = primitive.material();
                let mat_index = match material_slots.get(&gmat.index()) {
                    Some(&slot) => slot,
                    None => {
                        let pbr = gmat.pbr_metallic_roughness();
                        let base_image = pbr.base_color_texture().and_then(|info| {
                            decode_image(info.texture(), &blob, false, &mut images, &mut image_cache)
                        });
                        // L'émissif ne compte que si son facteur est non nul.
                        let emissive_image = if gmat.emissive_factor() != [0.0; 3] {
                            gmat.emissive_texture().and_then(|info| {
                                decode_image(info.texture(), &blob, false, &mut images, &mut image_cache)
                            })
                        } else {
                            None
                        };
                        let normal_image = gmat.normal_texture().and_then(|info| {
                            decode_image(info.texture(), &blob, false, &mut images, &mut image_cache)
                        });
                        let rough_image = pbr.metallic_roughness_texture().and_then(|info| {
                            decode_image(info.texture(), &blob, true, &mut images, &mut image_cache)
                        });
                        let f = pbr.base_color_factor();
                        // Matériau par défaut (aucun dans le fichier) :
                        // c'est l'albedo choisi par la scène qui parle.
                        let factor = if gmat.index().is_none() {
                            albedo
                        } else {
                            [f[0], f[1], f[2]]
                        };
                        // La découpe n'a de sens qu'avec une texture : sans
                        // canal alpha à lire, le carton reste plein.
                        let alpha_cut = gmat.alpha_mode()
                            != gltf::material::AlphaMode::Opaque
                            && base_image.is_some();
                        materials.push(Material {
                            base_image,
                            emissive_image,
                            normal_image,
                            rough_image,
                            factor,
                            roughness: pbr.roughness_factor(),
                            alpha_cut,
                        });
                        material_slots.insert(gmat.index(), materials.len() - 1);
                        materials.len() - 1
                    }
                };

                let reader = primitive.reader(get_buffer);
                let base = vertices.len() as u32;
                let positions = reader.read_positions().context("positions")?;
                let normals: Vec<[f32; 3]> =
                    reader.read_normals().context("normales")?.collect();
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
                let start = indices.len();
                indices.extend(
                    reader
                        .read_indices()
                        .context("indices")?
                        .into_u32()
                        .map(|i| base + i),
                );
                tri_material
                    .extend(std::iter::repeat(mat_index as u32).take((indices.len() - start) / 3));
            }
        }

        let node_count = nodes.len();
        let joint_count = joints.len();
        let mut model = Self {
            nodes,
            node_by_name,
            clips: vec![base_clip],
            playlist: Vec::new(),
            fade: 0.0,
            driven: None,
            joints,
            inverse_bind,
            vertices,
            indices,
            placement: Mat4::IDENTITY,
            images,
            material_layers: vec![(0.0, 0.0, 0.0, 0.0); materials.len()],
            materials,
            tri_material,
            locals: vec![Mat4::IDENTITY; node_count],
            globals: vec![Mat4::IDENTITY; node_count],
            joint_matrices: vec![Mat4::IDENTITY; joint_count],
            skinned: Vec::new(),
            pose_a: Vec::new(),
            pose_b: Vec::new(),
            mix_scratch: Vec::new(),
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
            model.clips[0].duration
        );
        Ok(model)
    }

    /// Ajoute la DERNIÈRE animation d'un .glb « animation seule » (Mixamo
    /// via Blender exporte en CUMULÉ : walking.glb contient idle PUIS
    /// walking — la dernière est la sienne). Les pistes sont recalées sur
    /// notre squelette par le NOM des os ; celles qui ne correspondent à
    /// rien sont ignorées. Retourne l'indice du clip.
    pub fn add_clip_from_glb(&mut self, bytes: &[u8]) -> Result<usize> {
        let gltf_data = gltf::Gltf::from_slice(bytes).context("lecture du .glb d'animation")?;
        let doc = gltf_data.document;
        let blob = gltf_data.blob.context("glb sans chunk binaire")?;
        let animation = doc.animations().last().context("aucune animation")?;
        let clip = read_clip(&animation, &blob, &|n| {
            n.name().and_then(|name| self.node_by_name.get(name).copied())
        })?;
        if clip.channels.is_empty() {
            anyhow::bail!("aucun os commun avec le squelette du modèle");
        }
        log::info!(
            "clip ajouté : {} pistes, {:.2}s",
            clip.channels.len(),
            clip.duration
        );
        self.clips.push(clip);
        Ok(self.clips.len() - 1)
    }

    /// Scénarise l'enchaînement : chaque (clip, durée) joue à son tour,
    /// en boucle, avec un fondu-enchaîné de `fade` secondes à cheval sur
    /// chaque fin de segment. `fade` doit rester plus court que chaque
    /// segment. Fonction pure du temps global : déterministe, testable.
    pub fn set_playlist(&mut self, segments: Vec<(usize, f32)>, fade: f32) {
        for &(clip, len) in &segments {
            assert!(clip < self.clips.len(), "clip {clip} inexistant");
            assert!(len > fade, "segment plus court que le fondu");
        }
        self.playlist = segments;
        self.fade = fade;
    }

    /// Demande le clip `clip`, fondu en `fade` secondes — l'appel d'un
    /// CONTRÔLEUR, à chaque frame si besoin (sans effet si le clip est
    /// déjà la cible). Le premier appel engage le mélangeur piloté, qui
    /// prend le pas sur la playlist pour de bon.
    pub fn drive(&mut self, clip: usize, fade: f32) {
        assert!(clip < self.clips.len(), "clip {clip} inexistant");
        match &mut self.driven {
            Some(d) => {
                d.target = clip;
                d.fade = fade;
            }
            None => {
                let mut weights = vec![0.0; self.clips.len()];
                weights[clip] = 1.0;
                self.driven = Some(Driven {
                    target: clip,
                    fade,
                    weights,
                    last_time: None,
                });
            }
        }
    }

    /// Les poids de mélange de cette frame : mélangeur piloté s'il est
    /// engagé (les poids glissent vers la cible), playlist sinon (poids
    /// purs fonctions du temps), clip 0 à défaut.
    fn mix(&mut self, time: f32, out: &mut Vec<(usize, f32)>) {
        out.clear();
        if let Some(d) = &mut self.driven {
            let dt = d.last_time.map_or(0.0, |last| (time - last).max(0.0));
            d.last_time = Some(time);
            let step = if d.fade > 0.0 { dt / d.fade } else { 1.0 };
            let mut total = 0.0;
            for (i, w) in d.weights.iter_mut().enumerate() {
                let target = if i == d.target { 1.0 } else { 0.0 };
                *w += (target - *w).clamp(-step, step);
                total += *w;
            }
            for (i, &w) in d.weights.iter().enumerate() {
                if w > 1e-4 {
                    out.push((i, w / total.max(1e-6)));
                }
            }
        } else {
            let (a, b, w) = self.program(time);
            if w > 0.0 {
                out.push((a, 1.0 - w));
                out.push((b, w));
            } else {
                out.push((a, 1.0));
            }
        }
    }

    /// Le programme du moment : (clip courant, clip qui arrive, poids du
    /// fondu 0..1 — 0 : plein régime). Chaque clip garde SA phase (temps
    /// global modulo sa durée) : entrer dans un fondu ne le fait pas
    /// sauter, il tournait déjà.
    fn program(&self, time: f32) -> (usize, usize, f32) {
        if self.playlist.is_empty() {
            return (0, 0, 0.0);
        }
        let total: f32 = self.playlist.iter().map(|s| s.1).sum();
        let mut t = time.rem_euclid(total);
        for (i, &(clip, len)) in self.playlist.iter().enumerate() {
            if t < len {
                let next = self.playlist[(i + 1) % self.playlist.len()].0;
                let into_fade = t - (len - self.fade);
                if into_fade > 0.0 && next != clip {
                    // Lissage (smoothstep) : le fondu démarre et finit à
                    // vitesse nulle — pas d'à-coup aux frontières.
                    let w = into_fade / self.fade;
                    return (clip, next, w * w * (3.0 - 2.0 * w));
                }
                return (clip, clip, 0.0);
            }
            t -= len;
        }
        (self.playlist[0].0, self.playlist[0].0, 0.0)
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

    /// La pose au temps `time` (les clips bouclent, playlist ou
    /// mélangeur les marient), en triangles prêts pour le raytracer.
    /// En playlist : pure fonction du temps, déterministe.
    pub fn append_triangles(&mut self, time: f32, out: &mut Vec<Triangle>) {
        // 1. Échantillonner : la somme pondérée des poses des clips à
        //    poids non nul, os par os. Translations et échelles en lerp ;
        //    rotations en nlerp à signe aligné — équivalent au slerp pour
        //    des poses proches, et il marie N clips là où le slerp n'en
        //    prend que deux (marche → course demandé en plein fondu).
        let mut mix = std::mem::take(&mut self.mix_scratch);
        self.mix(time, &mut mix);
        let mut pose_a = std::mem::take(&mut self.pose_a);
        let mut pose_b = std::mem::take(&mut self.pose_b);
        pose_a.clear();
        pose_a.resize(
            self.nodes.len(),
            (Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0), Vec3::ZERO),
        );
        for &(clip, w) in &mix {
            sample_clip(&self.nodes, &self.clips[clip], time, &mut pose_b);
            for (acc, p) in pose_a.iter_mut().zip(pose_b.iter()) {
                acc.0 += p.0 * w;
                acc.1 = acc.1 + (if acc.1.dot(p.1) < 0.0 { -p.1 } else { p.1 }) * w;
                acc.2 += p.2 * w;
            }
        }
        for (i, (tr, ro, sc)) in pose_a.iter().enumerate() {
            self.locals[i] = Mat4::from_scale_rotation_translation(*sc, ro.normalize(), *tr);
        }
        self.pose_a = pose_a;
        self.pose_b = pose_b;
        self.mix_scratch = mix;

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

        // Chaque triangle porte SON matériau : couleur de base (facteur ×
        // texture, aux UV interpolés par le shader), rugosité du fichier,
        // et couche émissive éventuelle (les rayures qui brillent).
        for (ti, tri) in self.indices.chunks_exact(3).enumerate() {
            let mat = &self.materials[self.tri_material[ti] as usize];
            let (base_layer, emissive_layer, normal_layer, rough_layer) =
                self.material_layers[self.tri_material[ti] as usize];
            let (p0, n0) = self.skinned[tri[0] as usize];
            let (p1, n1) = self.skinned[tri[1] as usize];
            let (p2, n2) = self.skinned[tri[2] as usize];
            let mut t = Triangle::smooth(p0, p1, p2, n0, n1, n2, mat.factor, 0.03)
                .with_roughness(mat.roughness);
            if base_layer > 0.0 || emissive_layer > 0.0 {
                t = t.with_uvs(
                    self.vertices[tri[0] as usize].uv,
                    self.vertices[tri[1] as usize].uv,
                    self.vertices[tri[2] as usize].uv,
                );
            }
            t.textured = base_layer;
            t.emissive_tex = emissive_layer;
            t.normal_tex = normal_layer;
            t.rough_tex = rough_layer;
            if mat.alpha_cut && base_layer > 0.0 {
                t.alpha_mask = 1.0;
            }
            out.push(t);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Un modèle minuscule : un os, un triangle collé dessus. Le clip 0
    /// est la pose au repos ; le clip 1 translate l'os de +1 en x.
    fn tiny() -> SkinnedModel {
        let rest = Clip {
            channels: Vec::new(),
            duration: 1.0,
        };
        let pushed = Clip {
            channels: vec![Channel {
                node: 0,
                times: vec![0.0],
                values: ChannelValues::Translation(vec![Vec3::new(1.0, 0.0, 0.0)]),
            }],
            duration: 1.0,
        };
        SkinnedModel {
            nodes: vec![Node {
                translation: Vec3::ZERO,
                rotation: Quat::IDENTITY,
                scale: Vec3::ONE,
                parent: None,
            }],
            node_by_name: Default::default(),
            clips: vec![rest, pushed],
            playlist: Vec::new(),
            fade: 0.0,
            driven: None,
            joints: vec![0],
            inverse_bind: vec![Mat4::IDENTITY],
            vertices: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
                .iter()
                .map(|&p| SkinVertex {
                    position: Vec3::from(p),
                    normal: Vec3::Z,
                    uv: [0.0; 2],
                    joints: [0; 4],
                    weights: [1.0, 0.0, 0.0, 0.0],
                })
                .collect(),
            indices: vec![0, 1, 2],
            placement: Mat4::IDENTITY,
            images: Vec::new(),
            material_layers: vec![(0.0, 0.0, 0.0, 0.0)],
            materials: vec![Material {
                base_image: None,
                emissive_image: None,
                normal_image: None,
                rough_image: None,
                factor: [1.0; 3],
                roughness: 0.5,
                alpha_cut: false,
            }],
            tri_material: vec![0],
            locals: vec![Mat4::IDENTITY],
            globals: vec![Mat4::IDENTITY],
            joint_matrices: vec![Mat4::IDENTITY],
            skinned: Vec::new(),
            pose_a: Vec::new(),
            pose_b: Vec::new(),
            mix_scratch: Vec::new(),
        }
    }

    fn x_at(m: &mut SkinnedModel, t: f32) -> f32 {
        let mut tris = Vec::new();
        m.append_triangles(t, &mut tris);
        tris[0].v0[0]
    }

    /// Le fondu-enchaîné : plein régime hors fondu, mi-chemin au milieu,
    /// et JAMAIS de saut — la continuité est toute la promesse.
    #[test]
    fn le_fondu_enchaine_sans_saut() {
        let mut m = tiny();
        m.set_playlist(vec![(0, 2.0), (1, 2.0)], 0.4);
        assert_eq!(x_at(&mut m, 1.0), 0.0, "plein régime clip 0");
        assert_eq!(x_at(&mut m, 2.5), 1.0, "plein régime clip 1");
        let mid = x_at(&mut m, 1.8);
        assert!((mid - 0.5).abs() < 1e-5, "mi-fondu : {mid}");
        // La boucle : après un tour complet, la même pose.
        assert_eq!(x_at(&mut m, 1.0 + 4.0), x_at(&mut m, 1.0));
        // La continuité, sur les DEUX frontières de fondu.
        for edge in [1.6f32, 2.0, 3.6, 4.0] {
            let before = x_at(&mut m, edge - 1e-3);
            let after = x_at(&mut m, edge + 1e-3);
            assert!(
                (before - after).abs() < 0.02,
                "saut à t={edge} : {before} → {after}"
            );
        }
    }

    /// Sans playlist, le clip 0 boucle — le comportement historique
    /// (la chèvre n'a rien demandé).
    #[test]
    fn sans_playlist_le_clip_zero_boucle() {
        let mut m = tiny();
        assert_eq!(x_at(&mut m, 0.3), 0.0);
        assert_eq!(x_at(&mut m, 7.7), 0.0);
    }

    /// Le mélangeur piloté : les poids glissent linéairement vers la
    /// cible, sans saut, et convergent en `fade` secondes.
    #[test]
    fn le_melangeur_pilote_glisse_vers_sa_cible() {
        let mut m = tiny();
        m.drive(0, 0.5);
        assert_eq!(x_at(&mut m, 0.0), 0.0);
        m.drive(1, 0.5);
        // Frame par frame (dt = 0,1 s → un cinquième du fondu par pas).
        let mut last = 0.0;
        for (t, expected) in [(0.1, 0.2), (0.2, 0.4), (0.3, 0.6), (0.4, 0.8), (0.5, 1.0)] {
            let x = x_at(&mut m, t);
            assert!((x - expected).abs() < 1e-5, "t={t} : x={x}, attendu {expected}");
            assert!(x >= last, "le poids recule");
            last = x;
        }
        // Convergé : il y reste.
        assert_eq!(x_at(&mut m, 2.0), 1.0);
        // Demi-tour en plein fondu : ça repart de là où on est, sans saut.
        m.drive(0, 0.5);
        let x = x_at(&mut m, 2.05);
        assert!((x - 0.9).abs() < 1e-5, "demi-tour : x={x}");
    }
}

#[cfg(test)]
mod probe {
    /// Diagnostic : le squelette et les animations des glb du personnage —
    /// mêmes noms d'os d'un fichier à l'autre ? animation « sur place » ?
    /// `cargo test -p engine --lib -- --ignored dump_character_clips --nocapture`
    #[test]
    #[ignore]
    fn dump_character_clips() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/character/");
        for file in ["idle.glb", "walking.glb", "running.glb", "falling_idle.glb"] {
            let Ok(bytes) = std::fs::read(format!("{root}{file}")) else {
                eprintln!("{file} absent");
                continue;
            };
            let gltf = gltf::Gltf::from_slice(&bytes).expect("glb illisible");
            let doc = gltf.document;
            let blob = gltf.blob.expect("glb sans binaire");
            eprintln!("=== {file} : {} nœuds, {} animations ===", doc.nodes().len(), doc.animations().len());
            let names: Vec<&str> = doc.nodes().filter_map(|n| n.name()).take(5).collect();
            eprintln!("  premiers nœuds : {names:?}");
            for anim in doc.animations() {
                let mut duration = 0.0f32;
                let mut root_range = (glam::Vec3::splat(f32::INFINITY), glam::Vec3::splat(f32::NEG_INFINITY));
                for channel in anim.channels() {
                    let reader = channel.reader(|b| match b.source() {
                        gltf::buffer::Source::Bin => Some(blob.as_slice()),
                        gltf::buffer::Source::Uri(_) => None,
                    });
                    if let Some(times) = reader.read_inputs() {
                        duration = times.fold(duration, f32::max);
                    }
                    // L'amplitude de translation de la HANCHE : « sur
                    // place » ou l'animation avance-t-elle vraiment ?
                    let is_hips = channel
                        .target()
                        .node()
                        .name()
                        .is_some_and(|n| n.to_lowercase().contains("hips"));
                    if is_hips {
                        if let Some(gltf::animation::util::ReadOutputs::Translations(it)) =
                            channel.reader(|b| match b.source() {
                                gltf::buffer::Source::Bin => Some(blob.as_slice()),
                                gltf::buffer::Source::Uri(_) => None,
                            })
                            .read_outputs()
                        {
                            for t in it {
                                let v = glam::Vec3::from(t);
                                root_range.0 = root_range.0.min(v);
                                root_range.1 = root_range.1.max(v);
                            }
                        }
                    }
                }
                eprintln!(
                    "  animation {:?} : {duration:.2}s, hanche min {:?} max {:?}",
                    anim.name(),
                    root_range.0,
                    root_range.1
                );
            }
            eprintln!("  {} maillages skinnés, {} images", doc.nodes().filter(|n| n.mesh().is_some() && n.skin().is_some()).count(), doc.images().len());
        }
    }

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
                        "  primitive {i} : matériau {:?}, base #{tex:?}, \
                         émissive #{:?}, NORMAL #{:?}, MR #{:?}, alpha {:?}",
                        mat.name(),
                        mat.emissive_texture().map(|t| t.texture().source().index()),
                        mat.normal_texture().map(|t| t.texture().source().index()),
                        pbr.metallic_roughness_texture()
                            .map(|t| t.texture().source().index()),
                        mat.alpha_mode(),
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
