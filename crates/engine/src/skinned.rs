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

/// Un paramètre d'ARBRE : un simple indice dans `params`, que le jeu
/// écrit à chaque frame ([`SkinnedModel::set_param`]). La vitesse au sol,
/// l'inclinaison du virage, l'ouverture d'une couche…
pub type ParamId = usize;

/// La vitesse au sol du personnage, en unités de scène par seconde — le
/// paramètre que lit l'arbre de [`SkinnedModel::set_locomotion_tree`].
pub const P_LOCO_SPEED: ParamId = 0;
/// « En l'air », 0 au sol → 1 en chute — l'autre paramètre de cet arbre.
pub const P_LOCO_AIR: ParamId = 1;

/// L'ARBRE DE BLEND : la façon dont un contrôleur décrit « quelle pose,
/// maintenant » sans énumérer les fondus à la main. Un nœud produit un
/// mélange de clips ; les nœuds se composent.
///
/// Là où [`SkinnedModel::drive`] ne connaît qu'une liste plate de poids,
/// l'arbre apporte les deux choses qu'elle ne sait pas dire : un axe
/// CONTINU (à 3,2 m/s, on est à 40 % entre marche et course) et une
/// localisation par OS (viser du haut du corps pendant que les jambes
/// courent).
pub enum BlendNode {
    /// Une feuille : ce clip, tel quel.
    Clip(usize),
    /// Un axe continu : des clips jalonnés sur `param` (vitesse, charge,
    /// fatigue…). Entre deux jalons, fondu linéaire ; au-delà des
    /// extrêmes, le jalon du bout tient tout seul. `sync` verrouille la
    /// PHASE des clips descendants (voir [`SkinnedModel::set_sync_group`]).
    Blend1D {
        param: ParamId,
        sync: bool,
        /// (seuil, sous-arbre), triés par seuil croissant.
        stops: Vec<(f32, BlendNode)>,
    },
    /// Deux axes : chaque jalon est un point du plan (x, y) — vitesse ×
    /// direction, typiquement. Poids en inverse du CARRÉ de la distance,
    /// normalisés (et 100 % au jalon quand on tombe dessus). Simple et
    /// prévisible ; en contrepartie tout jalon pèse un peu partout, donc
    /// il vaut mieux peu de jalons bien répartis.
    Blend2D {
        x: ParamId,
        y: ParamId,
        sync: bool,
        stops: Vec<([f32; 2], BlendNode)>,
    },
    /// Une COUCHE : `over` prend la place de `base` sur les os du masque
    /// `mask` ([`SkinnedModel::add_bone_mask`]), à hauteur de `weight`
    /// (None : plein régime). Ailleurs, `base` reste seul maître.
    Layer {
        base: Box<BlendNode>,
        over: Box<BlendNode>,
        mask: usize,
        weight: Option<ParamId>,
    },
}

/// L'HORLOGE d'un clip : à quel temps on l'échantillonne cette frame.
///
/// Trois régimes, du plus simple au plus contrôlé. Le défaut (`Global`)
/// garde la promesse historique — la pose est une pure fonction du temps,
/// donc les rendus de référence sont reproductibles ; les deux autres
/// intègrent, et demandent qu'on appelle frame par frame.
enum ClipClock {
    /// Le temps global modulo la durée. Défaut.
    Global,
    /// La phase partagée du groupe de synchro : le clip est étiré sur la
    /// cadence commune, sa foulée reste alignée sur celle des autres.
    Synced,
    /// Un curseur PROPRE, avancé à `rate` × le temps réel. C'est ce qui
    /// permet de jouer un clip UNE fois (`looping: false`), de le jouer
    /// plus ou moins vite, ou de décaler deux personnages qui feraient
    /// sinon exactement le même geste au même instant.
    Cursor { t: f32, rate: f32, looping: bool },
}

/// L'INERTIE d'une transition : l'écart entre la pose qu'on affichait et
/// celle vers laquelle on saute, figé à l'instant du saut, puis effacé.
struct Inertia {
    /// L'écart par os : translation, rotation (de la nouvelle vers
    /// l'ancienne), échelle.
    offset: Vec<(Vec3, Quat, Vec3)>,
    /// Depuis combien de temps il s'efface, et sur combien.
    elapsed: f32,
    duration: f32,
}

impl Inertia {
    /// Ce qu'il reste de l'écart : 1 au moment du saut, 0 à la fin.
    ///
    /// `(1 − u)²` : la décroissance démarre franchement (pente −2) et se
    /// pose en douceur (pente nulle à l'arrivée). La POSITION est donc
    /// continue au saut — il n'y a pas de à-coup —, mais pas la vitesse :
    /// la vraie inertialisation raccorde aussi la dérivée, ce qui demande
    /// de mémoriser la vitesse de la pose. C'est l'amélioration que le
    /// motion matching réclamera ; elle n'est pas là.
    fn decay(&self) -> f32 {
        let u = (self.elapsed / self.duration.max(1e-6)).clamp(0.0, 1.0);
        (1.0 - u) * (1.0 - u)
    }
}

/// Le poids qui descend dans l'arbre : uniforme tant qu'aucune couche
/// n'est traversée, os par os ensuite (indice dans le pool de tampons).
#[derive(Clone, Copy)]
enum NodeWeight {
    Uniform(f32),
    PerBone(usize),
}

/// Ce qu'une traversée d'arbre (ou le mélangeur plat) produit : un clip,
/// son poids, et s'il appartient au groupe de synchro.
struct Contribution {
    clip: usize,
    weight: NodeWeight,
    synced: bool,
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
    /// L'ARBRE de blend : prioritaire sur tout le reste dès qu'il est posé.
    tree: Option<BlendNode>,
    /// Les paramètres continus lus par l'arbre (vitesse, virage…).
    params: Vec<f32>,
    /// Les masques d'os des couches : un poids 0..1 par nœud du squelette.
    masks: Vec<Vec<f32>>,
    /// L'horloge de chaque clip. Plus court que `clips` : les indices
    /// manquants valent [`ClipClock::Global`].
    clocks: Vec<ClipClock>,
    /// La phase partagée du groupe de synchro, 0..1, INTÉGRÉE frame après
    /// frame.
    phase: f32,
    /// Le multiplicateur de cadence du groupe : 1 = la vitesse naturelle
    /// des clips, 1,4 = 40 % plus vite. C'est le levier du contrôleur pour
    /// caler la foulée sur la vitesse réelle au sol (voir
    /// [`SkinnedModel::clip_ground_speed`]).
    sync_speed: f32,
    /// La vitesse au sol propre de chaque membre du groupe de synchro,
    /// mesurée une fois pour toutes à la constitution du groupe.
    natural_speed: Vec<f32>,
    /// La vitesse au sol DEMANDÉE : quand elle est là, elle remplace
    /// `sync_speed` — la cadence se calcule pour la tenir.
    target_speed: Option<f32>,
    /// La vitesse au sol que produit VRAIMENT la pose de la frame : la
    /// moyenne pondérée des vitesses propres du groupe, multipliée par la
    /// cadence effective. Lue par [`SkinnedModel::ground_speed`].
    blend_speed: f32,
    clock_last_time: Option<f32>,
    /// L'INERTIALISATION en cours : l'écart de pose figé au moment du
    /// saut, qui s'efface. Voir [`SkinnedModel::inertialize`].
    inertia: Option<Inertia>,
    /// Une inertialisation DEMANDÉE : l'écart ne peut se mesurer qu'à la
    /// première frame d'après, quand la nouvelle pose existe.
    pending_inertia: Option<f32>,
    /// La pose locale finale de la frame précédente (après inertie) —
    /// c'est d'ELLE qu'on part quand on inertialise.
    last_pose: Vec<(Vec3, Quat, Vec3)>,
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
    /// Le poids accumulé PAR OS (les couches en donnent des différents
    /// d'un os à l'autre) : le diviseur de la moyenne pondérée.
    bone_weight: Vec<f32>,
    contribs: Vec<Contribution>,
    /// Tampons de poids par os réutilisés d'une frame à l'autre : une
    /// couche traversée en consomme deux (le dessous, le dessus).
    weight_pool: Vec<Vec<f32>>,
}

/// L'os RACINE du squelette — la hanche, la seule dont la translation
/// animée veut dire quelque chose. `None` si le rig ne la nomme pas.
fn root_bone(node_by_name: &std::collections::HashMap<String, usize>) -> Option<usize> {
    for needle in ["hips", "pelvis", "root"] {
        if let Some((_, &i)) = node_by_name
            .iter()
            .find(|(n, _)| n.to_lowercase().contains(needle))
        {
            return Some(i);
        }
    }
    None
}

/// Lit une animation glTF en Clip. `map_node` traduit un nœud du fichier
/// vers NOTRE squelette (identité pour le fichier du modèle, par NOM pour
/// un fichier d'animation seule) — None : la piste est ignorée.
///
/// Les pistes de TRANSLATION sont rejetées partout sauf sur `root`. Ce
/// n'est pas une optimisation : la translation locale d'un os, c'est la
/// LONGUEUR de l'os qui le porte. L'accepter revient à laisser
/// l'animation réécrire les proportions de notre squelette avec celles
/// du corps qui a été capturé. Nos exports Mixamo en portent une sur
/// chacun des 49 os — inoffensif tant que la source est le même gabarit
/// (mesuré : moins de 1e-4 d'écart sur un squelette de ~100 unités),
/// franchement destructeur dès qu'on importera un jeu de données
/// étranger. Seule la hanche garde la sienne : c'est elle qui porte le
/// balancement du corps.
fn read_clip(
    animation: &gltf::animation::Animation,
    blob: &[u8],
    map_node: &dyn Fn(&gltf::Node) -> Option<usize>,
    root: Option<usize>,
) -> Result<Clip> {
    let mut channels = Vec::new();
    let mut duration = 0.0f32;
    let mut dropped = 0;
    for channel in animation.channels() {
        let Some(node) = map_node(&channel.target().node()) else {
            continue;
        };
        // La longueur des os est à NOUS, pas au corps capturé.
        if channel.target().property() == gltf::animation::Property::Translation
            && Some(node) != root
        {
            dropped += 1;
            continue;
        }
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
    if dropped > 0 {
        log::debug!("{dropped} pistes de translation hors racine écartées");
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

/// Les matrices GLOBALES d'une pose, sur des tampons à part — c'est la
/// version « analyse » de `compute_global`, qui ne touche à rien de ce
/// que la frame en cours utilise. (Les parents ne précèdent pas toujours
/// leurs enfants dans les exports Mixamo : on remonte la chaîne à la
/// demande, en mémoïsant.)
fn globals_from_pose(nodes: &[Node], pose: &[(Vec3, Quat, Vec3)], out: &mut Vec<Mat4>) {
    out.clear();
    out.resize(nodes.len(), Mat4::IDENTITY);
    let mut done = vec![false; nodes.len()];
    fn walk(nodes: &[Node], pose: &[(Vec3, Quat, Vec3)], out: &mut [Mat4], done: &mut [bool], i: usize) {
        if done[i] {
            return;
        }
        done[i] = true; // avant la récursion : coupe les cycles
        let local = Mat4::from_scale_rotation_translation(pose[i].2, pose[i].1, pose[i].0);
        out[i] = match nodes[i].parent {
            Some(p) => {
                walk(nodes, pose, out, done, p);
                out[p] * local
            }
            None => local,
        };
    }
    for i in 0..nodes.len() {
        walk(nodes, pose, out, &mut done, i);
    }
}

/// Le poids que ce nœud accorde à l'os `bone`.
fn weight_at(w: NodeWeight, bone: usize, pool: &[Vec<f32>]) -> f32 {
    match w {
        NodeWeight::Uniform(x) => x,
        NodeWeight::PerBone(i) => pool[i][bone],
    }
}

/// Emprunte un tampon de poids par os au pool (réutilisé d'une frame à
/// l'autre : la première frame alloue, les suivantes non).
fn take_buffer(pool: &mut Vec<Vec<f32>>, used: &mut usize, bones: usize) -> usize {
    let i = *used;
    *used += 1;
    if i == pool.len() {
        pool.push(vec![0.0; bones]);
    } else {
        pool[i].clear();
        pool[i].resize(bones, 0.0);
    }
    i
}

/// Descend l'arbre et aplatit ce qu'il demande en contributions
/// (clip, poids, synchro). Ne touche à AUCUNE pose : la traversée doit
/// finir avant qu'on sache à quelle phase échantillonner.
#[allow(clippy::too_many_arguments)]
fn walk_tree(
    node: &BlendNode,
    w: NodeWeight,
    sync: bool,
    params: &[f32],
    masks: &[Vec<f32>],
    bones: usize,
    out: &mut Vec<Contribution>,
    pool: &mut Vec<Vec<f32>>,
    used: &mut usize,
) {
    // Une branche à poids nul ne coûte pas un échantillonnage.
    if let NodeWeight::Uniform(x) = w {
        if x <= 1e-4 {
            return;
        }
    }
    match node {
        BlendNode::Clip(clip) => out.push(Contribution {
            clip: *clip,
            weight: w,
            synced: sync,
        }),
        BlendNode::Blend1D {
            param,
            sync: s,
            stops,
        } => {
            let sync = sync || *s;
            let v = params.get(*param).copied().unwrap_or(0.0);
            // Le jalon du bout tient tout seul hors de la plage.
            let (i, frac) = match stops.iter().position(|(t, _)| v < *t) {
                None => (stops.len() - 1, 0.0),
                Some(0) => (0, 0.0),
                Some(i) => {
                    let span = (stops[i].0 - stops[i - 1].0).max(1e-6);
                    (i - 1, (v - stops[i - 1].0) / span)
                }
            };
            let mut recurse = |idx: usize, factor: f32| {
                let child = scale(w, factor, bones, pool, used);
                walk_tree(
                    &stops[idx].1,
                    child,
                    sync,
                    params,
                    masks,
                    bones,
                    out,
                    pool,
                    used,
                );
            };
            if frac > 0.0 {
                recurse(i, 1.0 - frac);
                recurse(i + 1, frac);
            } else {
                recurse(i, 1.0);
            }
        }
        BlendNode::Blend2D {
            x,
            y,
            sync: s,
            stops,
        } => {
            let sync = sync || *s;
            let p = [
                params.get(*x).copied().unwrap_or(0.0),
                params.get(*y).copied().unwrap_or(0.0),
            ];
            let d2 = |s: &[f32; 2]| (s[0] - p[0]).powi(2) + (s[1] - p[1]).powi(2);
            // Pile sur un jalon : il prend tout (et pas une division par 0).
            if let Some(hit) = stops.iter().position(|(s, _)| d2(s) < 1e-8) {
                walk_tree(
                    &stops[hit].1,
                    w,
                    sync,
                    params,
                    masks,
                    bones,
                    out,
                    pool,
                    used,
                );
                return;
            }
            let total: f32 = stops.iter().map(|(s, _)| 1.0 / d2(s)).sum();
            for (s, child_node) in stops {
                let factor = (1.0 / d2(s)) / total;
                let child = scale(w, factor, bones, pool, used);
                walk_tree(
                    child_node, child, sync, params, masks, bones, out, pool, used,
                );
            }
        }
        BlendNode::Layer {
            base,
            over,
            mask,
            weight,
        } => {
            let alpha = weight
                .map_or(1.0, |p| params.get(p).copied().unwrap_or(0.0))
                .clamp(0.0, 1.0);
            let under = take_buffer(pool, used, bones);
            let above = take_buffer(pool, used, bones);
            for bone in 0..bones {
                let pw = weight_at(w, bone, pool);
                let m = masks[*mask][bone] * alpha;
                pool[under][bone] = pw * (1.0 - m);
                pool[above][bone] = pw * m;
            }
            walk_tree(
                base,
                NodeWeight::PerBone(under),
                sync,
                params,
                masks,
                bones,
                out,
                pool,
                used,
            );
            walk_tree(
                over,
                NodeWeight::PerBone(above),
                sync,
                params,
                masks,
                bones,
                out,
                pool,
                used,
            );
        }
    }
}

/// `w × factor` : un scalaire reste un scalaire (le cas courant, sans
/// tampon) ; un poids par os en demande un nouveau.
fn scale(
    w: NodeWeight,
    factor: f32,
    bones: usize,
    pool: &mut Vec<Vec<f32>>,
    used: &mut usize,
) -> NodeWeight {
    match w {
        NodeWeight::Uniform(x) => NodeWeight::Uniform(x * factor),
        NodeWeight::PerBone(src) => {
            let dst = take_buffer(pool, used, bones);
            for bone in 0..bones {
                pool[dst][bone] = pool[src][bone] * factor;
            }
            NodeWeight::PerBone(dst)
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
        let node_by_name: std::collections::HashMap<String, usize> = doc
            .nodes()
            .filter_map(|n| n.name().map(|s| (s.to_string(), n.index())))
            .collect();
        let root = root_bone(&node_by_name);
        let animation = doc.animations().next().context("aucune animation")?;
        let base_clip = read_clip(&animation, &blob, &|n| Some(n.index()), root)?;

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
            tree: None,
            params: Vec::new(),
            masks: Vec::new(),
            clocks: Vec::new(),
            phase: 0.0,
            sync_speed: 1.0,
            natural_speed: Vec::new(),
            target_speed: None,
            blend_speed: 0.0,
            clock_last_time: None,
            inertia: None,
            pending_inertia: None,
            last_pose: Vec::new(),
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
            bone_weight: Vec::new(),
            contribs: Vec::new(),
            weight_pool: Vec::new(),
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
    ///
    /// # Ce que ce recalage sait faire, et ce qu'il ne sait pas
    ///
    /// Il fait DEUX choses : apparier les os par leur nom, et refuser les
    /// translations hors racine (voir [`read_clip`]). Ça suffit entre
    /// fichiers Mixamo du même rig — c'est tout notre corpus actuel.
    ///
    /// Il en manque deux pour avaler une capture étrangère (LAFAN1, CMU,
    /// une BVH quelconque), et il vaut mieux le savoir avant d'essayer :
    ///
    /// 1. **La pose au repos.** Une piste de rotation dit « tourne cet os
    ///    de tant PAR RAPPORT À SA POSE AU REPOS ». Deux rigs qui n'ont
    ///    pas le même repos (bras en T contre bras en A, axes d'os
    ///    différents) ne parlent pas la même langue : il faut réexprimer
    ///    chaque rotation, `q_cible = R⁻¹ · q_source · R` où `R` est
    ///    l'écart de repos entre les deux os. Sans ça le personnage part
    ///    en vrille dès la première frame — et ça se verra tout de suite,
    ///    au moins.
    /// 2. **L'échelle de la racine.** La translation de la hanche est en
    ///    unités du corps capturé. Il faut la multiplier par le rapport
    ///    des tailles, sinon un personnage plus grand flottera ou
    ///    s'enfoncera. Silencieux, celui-là : il ne casse rien, il décale.
    ///
    /// Aucune des deux n'est écrite : elles demandent une vraie source
    /// étrangère pour être vérifiées, et deviner ne sert à rien.
    pub fn add_clip_from_glb(&mut self, bytes: &[u8]) -> Result<usize> {
        let gltf_data = gltf::Gltf::from_slice(bytes).context("lecture du .glb d'animation")?;
        let doc = gltf_data.document;
        let blob = gltf_data.blob.context("glb sans chunk binaire")?;
        let animation = doc.animations().last().context("aucune animation")?;
        let root = root_bone(&self.node_by_name);
        let clip = read_clip(
            &animation,
            &blob,
            &|n| n.name().and_then(|name| self.node_by_name.get(name).copied()),
            root,
        )?;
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
                // Des clips ajoutés après le premier `drive` : le tableau
                // de poids doit les suivre, sinon la cible reste morte.
                d.weights.resize(self.clips.len(), 0.0);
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

    /// Pose l'ARBRE de blend : à partir de là, il décide seul de la pose
    /// et la playlist comme le mélangeur piloté se taisent. Les
    /// paramètres qu'il lit se règlent avec [`Self::set_param`].
    pub fn set_blend_tree(&mut self, root: BlendNode) {
        self.check_tree(&root);
        self.tree = Some(root);
    }

    /// Vérifie à la POSE (et pas à chaque frame) que l'arbre ne référence
    /// rien d'inexistant, et dimensionne `params` en conséquence.
    fn check_tree(&mut self, node: &BlendNode) {
        let need = |p: ParamId, params: &mut Vec<f32>| {
            if p >= params.len() {
                params.resize(p + 1, 0.0);
            }
        };
        match node {
            BlendNode::Clip(c) => assert!(*c < self.clips.len(), "clip {c} inexistant"),
            BlendNode::Blend1D { param, stops, .. } => {
                need(*param, &mut self.params);
                assert!(!stops.is_empty(), "Blend1D sans jalon");
                assert!(
                    stops.windows(2).all(|w| w[0].0 <= w[1].0),
                    "les jalons d'un Blend1D doivent être triés par seuil croissant"
                );
                for (_, child) in stops {
                    self.check_tree(child);
                }
            }
            BlendNode::Blend2D { x, y, stops, .. } => {
                need(*x, &mut self.params);
                need(*y, &mut self.params);
                assert!(!stops.is_empty(), "Blend2D sans jalon");
                for (_, child) in stops {
                    self.check_tree(child);
                }
            }
            BlendNode::Layer {
                base,
                over,
                mask,
                weight,
            } => {
                assert!(*mask < self.masks.len(), "masque {mask} inexistant");
                if let Some(p) = weight {
                    need(*p, &mut self.params);
                }
                self.check_tree(base);
                self.check_tree(over);
            }
        }
    }

    /// Pose L'ARBRE DE LOCOMOTION sur un personnage à quatre clips
    /// `[repos, marche, course, chute]` : un blendspace 1D continu repos →
    /// marche → course, et la chute par-dessus.
    ///
    /// Les jalons du blendspace sont les vitesses MESURÉES des clips, pas
    /// des nombres choisis à la main — c'est là qu'est toute la justesse.
    /// À la vitesse d'un jalon, ce clip-là joue seul à sa cadence propre ;
    /// entre deux, le mélange avance exactement à la vitesse interpolée,
    /// donc la cadence n'a rien à corriger. Au-delà du dernier jalon, la
    /// course s'accélère — jusqu'à 4×, après quoi ça patine pour de bon et
    /// [`Self::ground_speed`] le dit.
    ///
    /// Le repos entre DANS le groupe de synchro alors qu'il n'a pas de
    /// foulée, et c'est nécessaire : la cadence se calcule sur la moyenne
    /// pondérée des vitesses des clips SYNCHRONISÉS, donc laisser le repos
    /// dehors ferait croire à un mélange « 20 % marche » qu'il doit tenir
    /// la vitesse pleine de la marche.
    ///
    /// Le contrôleur n'a plus qu'à écrire deux paramètres :
    /// [`P_LOCO_SPEED`] (sa vitesse réelle au sol) et [`P_LOCO_AIR`]
    /// (0 au sol, 1 en l'air) — de préférence avec
    /// [`Self::approach_param`], un paramètre qui saute faisant sauter la
    /// pose.
    pub fn set_locomotion_tree(&mut self, clips: [usize; 4]) {
        let [idle, walk, run, fall] = clips;
        self.set_sync_group(&[idle, walk, run]);
        // Des jalons strictement croissants, quoi que la mesure ait
        // donné : un blendspace dégénéré diviserait par zéro.
        let v_walk = self.clip_ground_speed(walk).unwrap_or(0.0).max(0.1);
        let v_run = self.clip_ground_speed(run).unwrap_or(0.0).max(v_walk + 0.1);
        log::info!("locomotion : jalons repos 0 / marche {v_walk:.3} / course {v_run:.3} u/s");
        self.set_blend_tree(BlendNode::Blend1D {
            param: P_LOCO_AIR,
            // La chute n'a pas de foulée : elle reste hors synchro.
            sync: false,
            stops: vec![
                (
                    0.0,
                    BlendNode::Blend1D {
                        param: P_LOCO_SPEED,
                        sync: true,
                        stops: vec![
                            (0.0, BlendNode::Clip(idle)),
                            (v_walk, BlendNode::Clip(walk)),
                            (v_run, BlendNode::Clip(run)),
                        ],
                    },
                ),
                (1.0, BlendNode::Clip(fall)),
            ],
        });
    }

    /// L'arbre est-il déjà posé ? Un contrôleur qui le construit
    /// paresseusement (à la première frame pilotée, pour ne pas voler la
    /// playlist aux rendus de référence) demande ça avant de le refaire.
    pub fn has_blend_tree(&self) -> bool {
        self.tree.is_some()
    }

    /// La valeur courante d'un paramètre — 0 tant qu'il n'existe pas.
    pub fn param(&self, param: ParamId) -> f32 {
        self.params.get(param).copied().unwrap_or(0.0)
    }

    /// Fait GLISSER un paramètre vers `target` au lieu de l'y poser :
    /// approche exponentielle de constante de temps `tau` (≈ 95 % du
    /// chemin en 3 τ), intégrée sur `dt`.
    ///
    /// Un blendspace lit ses paramètres tels quels : un paramètre qui
    /// saute fait sauter la pose. Lisser la GRANDEUR plutôt que fondre
    /// deux poses est ce qui remplace le fondu-enchaîné dans un arbre —
    /// il n'y a plus d'états entre lesquels fondre, seulement un point
    /// qui se déplace dans l'espace de mélange.
    pub fn approach_param(&mut self, param: ParamId, target: f32, tau: f32, dt: f32) {
        let k = if tau > 1e-6 {
            1.0 - (-dt / tau).exp()
        } else {
            1.0
        };
        let v = self.param(param);
        self.set_param(param, v + (target - v) * k);
    }

    /// La vitesse au sol que produit la pose de la dernière frame, en
    /// unités de scène par seconde : amplitude du mélange × cadence.
    ///
    /// C'est L'INSTRUMENT DU PATINAGE. Tant qu'elle vaut la vitesse à
    /// laquelle le contrôleur déplace vraiment le personnage, les pieds
    /// tiennent le sol ; l'écart qui apparaît quand la cadence bute sur
    /// ses bornes (0,25×–4×) est exactement ce qui se verra glisser.
    pub fn ground_speed(&self) -> f32 {
        self.blend_speed
    }

    /// Écrit un paramètre lu par l'arbre. Sans effet visible tant qu'aucun
    /// nœud ne s'en sert.
    pub fn set_param(&mut self, param: ParamId, value: f32) {
        if param >= self.params.len() {
            self.params.resize(param + 1, 0.0);
        }
        self.params[param] = value;
    }

    /// Fabrique un MASQUE D'OS : 1 sur le sous-arbre de chaque os nommé
    /// (le nom tel qu'il est dans le .glb — « mixamorig:Spine1 »…), 0
    /// ailleurs. Retourne son indice, à donner à [`BlendNode::Layer`].
    /// Un nom inconnu est ignoré : un masque tout à zéro laisse la couche
    /// sans effet plutôt que de faire tomber le jeu.
    pub fn add_bone_mask(&mut self, roots: &[&str]) -> usize {
        let mut mask = vec![0.0f32; self.nodes.len()];
        for name in roots {
            let Some(&root) = self.node_by_name.get(*name) else {
                log::warn!("masque d'os : « {name} » absent du squelette");
                continue;
            };
            for i in 0..self.nodes.len() {
                // Remonter la chaîne : `i` descend-il de `root` ?
                let mut cur = Some(i);
                while let Some(n) = cur {
                    if n == root {
                        mask[i] = 1.0;
                        break;
                    }
                    cur = self.nodes[n].parent;
                }
            }
        }
        self.masks.push(mask);
        self.masks.len() - 1
    }

    /// Le GROUPE DE SYNCHRO du mélangeur piloté : ces clips-là partagent
    /// une phase normalisée au lieu d'être échantillonnés chacun au temps
    /// global modulo SA durée. Sans ça, fondre une marche de 1,1 s dans
    /// une course de 0,7 s mélange deux foulées décorrélées — les pieds
    /// glissent, c'est le défaut le plus visible d'un fondu naïf.
    ///
    /// À réserver aux clips de même NATURE cyclique (marche, course,
    /// marche accroupie) : y mettre un saut ou une chute n'a pas de sens.
    /// Dans un arbre, c'est le drapeau `sync` des nœuds qui joue ce rôle.
    ///
    /// Ne concerne QUE le mélangeur piloté : la playlist reste une pure
    /// fonction du temps, la synchro intègre.
    pub fn set_sync_group(&mut self, clips: &[usize]) {
        self.ensure_clocks();
        for clock in self.clocks.iter_mut() {
            if matches!(clock, ClipClock::Synced) {
                *clock = ClipClock::Global;
            }
        }
        for &c in clips {
            assert!(c < self.clips.len(), "clip {c} inexistant");
            self.clocks[c] = ClipClock::Synced;
        }
        // La vitesse propre de chaque membre, mesurée UNE fois : c'est ce
        // qui permettra de convertir « avance à 3 m/s » en cadence.
        self.natural_speed = (0..self.clips.len())
            .map(|c| {
                if matches!(self.clocks[c], ClipClock::Synced) {
                    self.clip_ground_speed(c).unwrap_or(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        for &c in clips {
            log::info!(
                "clip {c} : vitesse au sol {:.3} u/s (cycle de {:.2}s)",
                self.natural_speed[c],
                self.clips[c].duration
            );
        }
    }

    /// Demande que la foulée tienne cette VITESSE AU SOL (unités de scène
    /// par seconde) : la cadence du groupe de synchro s'ajuste toute
    /// seule, y compris en plein fondu marche → course où la vitesse
    /// naturelle de référence est celle du mélange.
    ///
    /// C'est la forme utile de [`Self::set_sync_speed`] : le contrôleur
    /// connaît la vitesse à laquelle il déplace le personnage, pas le
    /// rapport de cadence qu'il faudrait. `None` rend la main au
    /// multiplicateur fixe.
    ///
    /// Sans effet tant qu'aucun clip n'est dans le groupe de synchro.
    pub fn match_ground_speed(&mut self, speed: Option<f32>) {
        self.target_speed = speed.map(|s| s.max(0.0));
    }

    /// Le multiplicateur de CADENCE du groupe de synchro : 1 = la vitesse
    /// naturelle des clips, 1,4 = 40 % plus vite. Tous les membres du
    /// groupe restent alignés entre eux ; c'est le cycle entier qui
    /// accélère.
    ///
    /// C'est LE levier anti-patinage : le contrôleur mesure la vitesse
    /// réelle du personnage au sol, la divise par la vitesse naturelle du
    /// clip ([`Self::clip_ground_speed`]), et passe le rapport ici. Sans
    /// ça, une marche jouée à cadence fixe pendant que le personnage
    /// avance à une autre vitesse fait glisser les pieds, quoi qu'on
    /// fasse par ailleurs.
    pub fn set_sync_speed(&mut self, mult: f32) {
        self.sync_speed = mult.max(0.0);
    }

    /// La phase partagée, 0..1 — pour le débogage et les tests.
    pub fn sync_phase(&self) -> f32 {
        self.phase
    }

    /// Donne à `clip` son PROPRE curseur, avancé à `rate` × le temps réel
    /// et bouclé. Le curseur repart de 0. Sort le clip du groupe de
    /// synchro s'il y était.
    pub fn set_clip_rate(&mut self, clip: usize, rate: f32) {
        assert!(clip < self.clips.len(), "clip {clip} inexistant");
        self.ensure_clocks();
        self.clocks[clip] = ClipClock::Cursor {
            t: 0.0,
            rate,
            looping: true,
        };
    }

    /// Joue `clip` UNE fois, depuis le début : son curseur avance puis
    /// tient la dernière pose. À combiner avec [`Self::drive`] (ou un
    /// arbre) pour lui donner du poids — l'horloge dit QUAND, le
    /// mélangeur dit COMBIEN.
    pub fn play_once(&mut self, clip: usize, rate: f32) {
        assert!(clip < self.clips.len(), "clip {clip} inexistant");
        self.ensure_clocks();
        self.clocks[clip] = ClipClock::Cursor {
            t: 0.0,
            rate,
            looping: false,
        };
    }

    /// Un clip lancé par [`Self::play_once`] a-t-il fini sa course ?
    /// Faux pour un clip qui n'est pas en one-shot.
    pub fn clip_finished(&self, clip: usize) -> bool {
        match self.clocks.get(clip) {
            Some(ClipClock::Cursor {
                t,
                looping: false,
                ..
            }) => *t >= self.clips[clip].duration,
            _ => false,
        }
    }

    /// Remet `clip` sur le temps global (le régime par défaut).
    pub fn set_clip_global(&mut self, clip: usize) {
        assert!(clip < self.clips.len(), "clip {clip} inexistant");
        self.ensure_clocks();
        self.clocks[clip] = ClipClock::Global;
    }

    fn ensure_clocks(&mut self) {
        self.clocks
            .resize_with(self.clips.len(), || ClipClock::Global);
    }

    /// INERTIALISE la prochaine frame : quelle que soit la pose qui
    /// sortira du mélangeur, on partira de celle qu'on affiche en ce
    /// moment et l'écart s'effacera en `duration` secondes.
    ///
    /// C'est l'autre façon de changer d'animation, et celle dont le
    /// motion matching a besoin. Le fondu-enchaîné mélange DEUX
    /// animations pendant toute la transition — correct pour passer de la
    /// marche à la course, absurde quand on saute vers une frame
    /// quelconque d'une base de données dix fois par seconde. L'inertie,
    /// elle, bascule d'un coup sur la nouvelle source et se contente
    /// d'absorber la marche : un seul clip échantillonné, un coût fixe
    /// quel que soit le nombre de sauts.
    ///
    /// À appeler AVANT de changer ce que joue le mélangeur, dans la même
    /// frame. Sans effet à la toute première frame (il n'y a pas encore
    /// de pose précédente d'où partir).
    pub fn inertialize(&mut self, duration: f32) {
        self.pending_inertia = Some(duration);
    }

    /// La vitesse au sol IMPLIQUÉE par un clip, en unités de scène par
    /// seconde — ce à quoi le personnage devrait avancer pour que ses
    /// pieds ne glissent pas.
    ///
    /// Nos clips sont animés SUR PLACE (mesuré : la hanche ne parcourt
    /// que quelques centimètres sur tout le cycle), donc il n'y a aucun
    /// déplacement de racine à extraire. On lit alors la vitesse là où
    /// elle est vraiment : **sous le pied posé**. À chaque instant, le
    /// pied le plus bas est celui qui touche le sol ; dans une animation
    /// sur place, il recule exactement à la vitesse d'avance du
    /// personnage. On prend la MÉDIANE sur le cycle — robuste aux
    /// instants de pose et de décollement, où les deux pieds se disputent
    /// le contact.
    ///
    /// `None` si le squelette n'expose pas de pieds reconnaissables.
    /// Résultat en unités de la SCÈNE (le placement, donc l'échelle du
    /// modèle, est appliqué).
    pub fn clip_ground_speed(&self, clip: usize) -> Option<f32> {
        let feet = self.foot_nodes()?;
        let duration = self.clips[clip].duration;
        const STEPS: usize = 120;
        let dt = duration / STEPS as f32;
        let mut pose = Vec::new();
        let mut globals = Vec::new();
        // Les positions des deux pieds le long du cycle.
        let mut track = Vec::with_capacity(STEPS + 1);
        for i in 0..=STEPS {
            sample_clip(&self.nodes, &self.clips[clip], i as f32 * dt, &mut pose);
            globals_from_pose(&self.nodes, &pose, &mut globals);
            track.push(feet.map(|n| self.placement.transform_point3(globals[n].w_axis.truncate())));
        }
        // Pour chaque intervalle : la vitesse HORIZONTALE du pied le plus
        // bas (celui qui porte).
        let mut speeds = Vec::with_capacity(STEPS);
        for w in track.windows(2) {
            let (a, b) = (w[0], w[1]);
            let planted = if (a[0].y + b[0].y) <= (a[1].y + b[1].y) {
                0
            } else {
                1
            };
            let d = b[planted] - a[planted];
            speeds.push(Vec3::new(d.x, 0.0, d.z).length() / dt);
        }
        speeds.sort_by(f32::total_cmp);
        Some(speeds[speeds.len() / 2])
    }

    /// Les deux nœuds « pied » du squelette, par leur nom (conventions
    /// Mixamo et glTF usuelles : `mixamorig1:LeftFoot`, `foot.L`…).
    fn foot_nodes(&self) -> Option<[usize; 2]> {
        let find = |needles: [&str; 2]| {
            self.node_by_name.iter().find_map(|(name, &i)| {
                let lower = name.to_lowercase();
                (needles.iter().all(|n| lower.contains(n)) && !lower.contains("toe")).then_some(i)
            })
        };
        Some([find(["left", "foot"])?, find(["right", "foot"])?])
    }

    /// Les contributions de cette frame : arbre s'il est posé, sinon
    /// mélangeur piloté s'il est engagé, sinon playlist, sinon clip 0.
    fn contributions(&mut self, time: f32) {
        let mut out = std::mem::take(&mut self.contribs);
        let mut pool = std::mem::take(&mut self.weight_pool);
        out.clear();
        if let Some(tree) = self.tree.take() {
            let mut used = 0;
            walk_tree(
                &tree,
                NodeWeight::Uniform(1.0),
                false,
                &self.params,
                &self.masks,
                self.nodes.len(),
                &mut out,
                &mut pool,
                &mut used,
            );
            self.tree = Some(tree);
        } else if let Some(d) = &mut self.driven {
            let dt = d.last_time.map_or(0.0, |last| (time - last).max(0.0));
            d.last_time = Some(time);
            let step = if d.fade > 0.0 { dt / d.fade } else { 1.0 };
            for (i, w) in d.weights.iter_mut().enumerate() {
                let target = if i == d.target { 1.0 } else { 0.0 };
                *w += (target - *w).clamp(-step, step);
            }
            for (i, &w) in d.weights.iter().enumerate() {
                if w > 1e-4 {
                    out.push(Contribution {
                        clip: i,
                        weight: NodeWeight::Uniform(w),
                        synced: matches!(self.clocks.get(i), Some(ClipClock::Synced)),
                    });
                }
            }
        } else {
            // La playlist reste une PURE FONCTION DU TEMPS : pas de
            // synchro ici, elle intègre et ferait perdre cette propriété
            // (dont dépendent les rendus de référence).
            let (a, b, w) = self.program(time);
            if w > 0.0 {
                out.push(Contribution {
                    clip: a,
                    weight: NodeWeight::Uniform(1.0 - w),
                    synced: false,
                });
                out.push(Contribution {
                    clip: b,
                    weight: NodeWeight::Uniform(w),
                    synced: false,
                });
            } else {
                out.push(Contribution {
                    clip: a,
                    weight: NodeWeight::Uniform(1.0),
                    synced: false,
                });
            }
        }
        self.contribs = out;
        self.weight_pool = pool;
    }

    /// Avance toutes les horloges qui intègrent : la phase partagée du
    /// groupe de synchro, et les curseurs propres.
    ///
    /// La cadence commune est la moyenne des cadences propres, pondérée
    /// par les poids du moment : à 100 % marche on marche au rythme de la
    /// marche, à mi-fondu on tourne à la moyenne, et la foulée reste UNE
    /// seule foulée d'un bout à l'autre. Personne dans le groupe n'a de
    /// poids ? La phase gèle et reprendra où elle en était.
    ///
    /// Corollaire assumé : un modèle synchronisé (ou à curseurs) n'est
    /// plus une fonction pure du temps — il intègre, exactement comme le
    /// mélangeur piloté.
    fn advance_clocks(&mut self, time: f32) {
        let dt = self
            .clock_last_time
            .map_or(0.0, |last| (time - last).max(0.0));
        self.clock_last_time = Some(time);

        let mut rate = 0.0;
        let mut natural = 0.0;
        let mut total = 0.0;
        for c in &self.contribs {
            if !c.synced {
                continue;
            }
            let w = match c.weight {
                NodeWeight::Uniform(w) => w,
                NodeWeight::PerBone(i) => {
                    let b = &self.weight_pool[i];
                    b.iter().sum::<f32>() / b.len().max(1) as f32
                }
            };
            rate += w / self.clips[c.clip].duration;
            natural += w * self.natural_speed.get(c.clip).copied().unwrap_or(0.0);
            total += w;
        }
        if total > 1e-4 {
            // La cadence demandée : soit le multiplicateur fixe, soit le
            // rapport « vitesse voulue / vitesse naturelle du mélange ».
            // Borné : un clip sans vitesse mesurable (repos) ferait
            // exploser le rapport, et une foulée à 4× ne ressemble à rien.
            let mult = match self.target_speed {
                Some(want) if natural > 1e-3 => (want * total / natural).clamp(0.25, 4.0),
                Some(_) => 1.0,
                None => self.sync_speed,
            };
            self.phase = (self.phase + dt * mult * rate / total).rem_euclid(1.0);
            // Ce que la pose de cette frame fait vraiment avancer les
            // pieds. Égal à `want` tant que la cadence n'est pas bornée —
            // c'est justement à ça qu'on voit qu'elle l'est.
            self.blend_speed = natural / total * mult;
        } else {
            self.blend_speed = 0.0;
        }

        // Les curseurs avancent qu'ils pèsent ou non : un one-shot lancé
        // pendant un fondu doit finir sa course, pas attendre son tour.
        for (i, clock) in self.clocks.iter_mut().enumerate() {
            if let ClipClock::Cursor { t, rate, looping } = clock {
                let duration = self.clips[i].duration;
                *t += dt * *rate;
                if *looping {
                    *t = t.rem_euclid(duration);
                } else {
                    *t = t.min(duration);
                }
            }
        }

        // L'inertie s'efface au même rythme.
        if let Some(inertia) = &mut self.inertia {
            inertia.elapsed += dt;
            if inertia.elapsed >= inertia.duration {
                self.inertia = None;
            }
        }
    }

    /// Le temps auquel échantillonner `clip` cette frame, selon son
    /// horloge. Un curseur non bouclé arrivé au bout TIENT sa dernière
    /// pose (et ne repart pas au début, ce que ferait le modulo).
    fn sample_time(&self, clip: usize, synced: bool, time: f32) -> f32 {
        let duration = self.clips[clip].duration;
        if synced {
            return self.phase * duration;
        }
        match self.clocks.get(clip) {
            Some(ClipClock::Cursor { t, looping, .. }) => {
                if *looping {
                    *t
                } else {
                    // Juste avant la fin : `t % duration` ramènerait à 0.
                    t.min(duration - duration * 1e-4)
                }
            }
            _ => time,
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

    /// La pose au temps `time` (les clips bouclent ; playlist, mélangeur
    /// ou arbre les marient), en triangles prêts pour le raytracer.
    /// En playlist SANS synchro : pure fonction du temps, déterministe.
    /// Dès qu'on pilote, qu'on synchronise ou qu'on pose un arbre, l'état
    /// s'intègre : il faut appeler frame par frame.
    pub fn append_triangles(&mut self, time: f32, out: &mut Vec<Triangle>) {
        // 1. Échantillonner : la somme pondérée des poses des clips à
        //    poids non nul, os par os. Translations et échelles en lerp ;
        //    rotations en nlerp à signe aligné — équivalent au slerp pour
        //    des poses proches, et il marie N clips là où le slerp n'en
        //    prend que deux (marche → course demandé en plein fondu).
        self.contributions(time);
        self.advance_clocks(time);
        let bones = self.nodes.len();
        let mut pose_a = std::mem::take(&mut self.pose_a);
        let mut pose_b = std::mem::take(&mut self.pose_b);
        let mut bone_weight = std::mem::take(&mut self.bone_weight);
        pose_a.clear();
        pose_a.resize(
            bones,
            (Vec3::ZERO, Quat::from_xyzw(0.0, 0.0, 0.0, 0.0), Vec3::ZERO),
        );
        bone_weight.clear();
        bone_weight.resize(bones, 0.0);
        for c in &self.contribs {
            // Le temps d'échantillonnage dépend de l'HORLOGE du clip :
            // phase commune, curseur propre, ou temps global.
            let t = self.sample_time(c.clip, c.synced, time);
            sample_clip(&self.nodes, &self.clips[c.clip], t, &mut pose_b);
            for (bone, (acc, p)) in pose_a.iter_mut().zip(pose_b.iter()).enumerate() {
                let w = weight_at(c.weight, bone, &self.weight_pool);
                if w <= 0.0 {
                    continue;
                }
                acc.0 += p.0 * w;
                acc.1 = acc.1 + (if acc.1.dot(p.1) < 0.0 { -p.1 } else { p.1 }) * w;
                acc.2 += p.2 * w;
                bone_weight[bone] += w;
            }
        }
        // Moyenne pondérée OS PAR OS : sous une couche, un os du masque et
        // un os hors masque n'ont pas le même diviseur. Un os que personne
        // ne revendique garde sa pose au repos.
        for (i, p) in pose_a.iter_mut().enumerate() {
            if bone_weight[i] > 1e-6 {
                let inv = 1.0 / bone_weight[i];
                *p = (p.0 * inv, p.1.normalize(), p.2 * inv);
            } else {
                let n = &self.nodes[i];
                *p = (n.translation, n.rotation, n.scale);
            }
        }
        // Une inertialisation demandée se MESURE ici, et pas avant : il
        // fallait que la nouvelle pose existe pour la comparer à l'ancienne.
        if let Some(duration) = self.pending_inertia.take() {
            if duration > 0.0 && self.last_pose.len() == pose_a.len() {
                let mut offset = self
                    .inertia
                    .take()
                    .map(|i| i.offset)
                    .unwrap_or_else(|| Vec::with_capacity(bones));
                offset.clear();
                for (old, new) in self.last_pose.iter().zip(pose_a.iter()) {
                    // La rotation qui ramène la NOUVELLE sur l'ANCIENNE,
                    // ramenée dans l'hémisphère du chemin court.
                    let mut q = old.1 * new.1.inverse();
                    if q.w < 0.0 {
                        q = -q;
                    }
                    offset.push((old.0 - new.0, q, old.2 - new.2));
                }
                self.inertia = Some(Inertia {
                    offset,
                    elapsed: 0.0,
                    duration,
                });
            }
        }
        // L'INERTIE : l'écart figé au dernier saut, effacé peu à peu, se
        // rajoute par-dessus le mélange.
        if let Some(inertia) = &self.inertia {
            let k = inertia.decay();
            for (p, off) in pose_a.iter_mut().zip(inertia.offset.iter()) {
                p.0 += off.0 * k;
                p.1 = (Quat::IDENTITY.slerp(off.1, k) * p.1).normalize();
                p.2 += off.2 * k;
            }
        }
        // La pose affichée devient la référence du prochain saut.
        self.last_pose.clear();
        self.last_pose.extend_from_slice(&pose_a);
        for (i, (tr, ro, sc)) in pose_a.iter().enumerate() {
            self.locals[i] = Mat4::from_scale_rotation_translation(*sc, *ro, *tr);
        }
        self.pose_a = pose_a;
        self.pose_b = pose_b;
        self.bone_weight = bone_weight;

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
            tree: None,
            params: Vec::new(),
            masks: Vec::new(),
            clocks: Vec::new(),
            phase: 0.0,
            sync_speed: 1.0,
            natural_speed: Vec::new(),
            target_speed: None,
            blend_speed: 0.0,
            clock_last_time: None,
            inertia: None,
            pending_inertia: None,
            last_pose: Vec::new(),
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
            bone_weight: Vec::new(),
            contribs: Vec::new(),
            weight_pool: Vec::new(),
        }
    }

    /// Greffe un os sur le modèle de test, en gardant TOUS les tableaux
    /// parallèles cohérents (les oublier donne un joli index out of
    /// bounds à la première frame).
    fn push_node(m: &mut SkinnedModel, name: &str, translation: Vec3, parent: Option<usize>) -> usize {
        m.nodes.push(Node {
            translation,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
            parent,
        });
        let i = m.nodes.len() - 1;
        m.node_by_name.insert(name.into(), i);
        m.locals.push(Mat4::IDENTITY);
        m.globals.push(Mat4::IDENTITY);
        i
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

    /// Un cycle : x monte de 0 à 1 sur la première moitié du clip, puis
    /// redescend. Deux clips de DURÉES différentes ont donc exactement la
    /// même forme normalisée — de quoi mesurer si les foulées s'alignent.
    fn tri_clip(duration: f32) -> Clip {
        Clip {
            channels: vec![Channel {
                node: 0,
                times: vec![0.0, duration * 0.5, duration],
                values: ChannelValues::Translation(vec![Vec3::ZERO, Vec3::X, Vec3::ZERO]),
            }],
            duration,
        }
    }

    /// Le pic de x sur `secs` secondes, frame par frame à 60 Hz.
    fn peak(m: &mut SkinnedModel, secs: f32) -> f32 {
        let mut peak = 0.0f32;
        for f in 0..(secs * 60.0) as usize {
            peak = peak.max(x_at(m, f as f32 / 60.0));
        }
        peak
    }

    /// LE test de la synchro : mélanger 50/50 deux cycles de durées
    /// différentes. Désynchronisés, les deux pics ne tombent jamais
    /// ensemble et l'amplitude s'écrase (c'est le pied qui glisse) ;
    /// synchronisés, les deux clips sont toujours à la même phase
    /// normalisée et le mélange garde l'amplitude d'un cycle entier.
    #[test]
    fn la_phase_partagee_garde_la_foulee_entiere() {
        let build = |sync: bool| {
            let mut m = tiny();
            m.clips = vec![tri_clip(1.0), tri_clip(0.5)];
            m.set_blend_tree(BlendNode::Blend1D {
                param: 0,
                sync,
                stops: vec![(0.0, BlendNode::Clip(0)), (1.0, BlendNode::Clip(1))],
            });
            m.set_param(0, 0.5);
            m
        };
        let libre = peak(&mut build(false), 2.0);
        let cale = peak(&mut build(true), 2.0);
        assert!(libre < 0.8, "sans synchro, l'amplitude devrait s'écraser : {libre}");
        assert!(cale > 0.99, "avec synchro, la foulée doit être entière : {cale}");
    }

    /// Le mélangeur piloté sait synchroniser lui aussi : pendant TOUT le
    /// fondu marche → course, l'amplitude reste entière.
    #[test]
    fn le_groupe_de_synchro_tient_pendant_le_fondu() {
        let build = |group: bool| {
            let mut m = tiny();
            m.clips = vec![tri_clip(1.0), tri_clip(0.5)];
            if group {
                m.set_sync_group(&[0, 1]);
            }
            m.drive(0, 0.0);
            x_at(&mut m, 0.0);
            m.drive(1, 1.0); // un fondu long : on passe du temps à 50/50
            m
        };
        let libre = peak(&mut build(false), 1.0);
        let cale = peak(&mut build(true), 1.0);
        assert!(libre < 0.95, "sans groupe, l'amplitude devrait souffrir : {libre}");
        // Pas 1.0 pile : la cadence commune varie pendant le fondu, donc
        // les 60 Hz ne tombent pas exactement sur le sommet du cycle.
        assert!(cale > 0.98, "avec groupe : {cale}");
    }

    /// Le blendspace 1D : le paramètre place le curseur entre deux jalons,
    /// et les bouts tiennent tout seuls au-delà de la plage.
    #[test]
    fn le_blendspace_1d_interpole_entre_ses_jalons() {
        let mut m = tiny();
        m.set_blend_tree(BlendNode::Blend1D {
            param: 0,
            sync: false,
            stops: vec![(0.0, BlendNode::Clip(0)), (2.0, BlendNode::Clip(1))],
        });
        for (param, expected) in [(-1.0, 0.0), (0.0, 0.0), (0.5, 0.25), (1.0, 0.5), (2.0, 1.0), (9.0, 1.0)] {
            m.set_param(0, param);
            let x = x_at(&mut m, 0.0);
            assert!((x - expected).abs() < 1e-5, "param={param} : x={x}, attendu {expected}");
        }
    }

    /// Le blendspace 2D : sur un jalon, ce jalon SEUL (pas de fuite des
    /// autres) ; à mi-chemin de deux jalons symétriques, moitié-moitié.
    #[test]
    fn le_blendspace_2d_colle_a_ses_jalons() {
        let mut m = tiny();
        m.set_blend_tree(BlendNode::Blend2D {
            x: 0,
            y: 1,
            sync: false,
            stops: vec![
                ([0.0, 0.0], BlendNode::Clip(0)),
                ([1.0, 0.0], BlendNode::Clip(1)),
            ],
        });
        for (px, expected) in [(0.0, 0.0), (0.5, 0.5), (1.0, 1.0)] {
            m.set_param(0, px);
            m.set_param(1, 0.0);
            let x = x_at(&mut m, 0.0);
            assert!((x - expected).abs() < 1e-5, "x={px} : {x}, attendu {expected}");
        }
    }

    /// LA couche masquée : `over` ne doit toucher QUE les os du masque,
    /// et `base` doit rester intact partout ailleurs. Deux os
    /// indépendants, un triangle sur chacun : on lit les deux d'un coup.
    #[test]
    fn la_couche_masquee_ne_deborde_pas_du_masque() {
        let mut m = tiny();
        // Un second os, indépendant, avec son propre triangle.
        push_node(&mut m, "bras", Vec3::ZERO, None);
        m.joints.push(1);
        m.inverse_bind.push(Mat4::IDENTITY);
        m.joint_matrices.push(Mat4::IDENTITY);
        for i in 0..3 {
            let v = &m.vertices[i];
            let (position, normal, uv) = (v.position, v.normal, v.uv);
            m.vertices.push(SkinVertex {
                position,
                normal,
                uv,
                joints: [1, 0, 0, 0],
                weights: [1.0, 0.0, 0.0, 0.0],
            });
        }
        m.indices.extend([3, 4, 5]);
        m.tri_material.push(0);
        // Le clip 1 pousse les DEUX os ; seul le second est masqué.
        m.clips[1].channels.push(Channel {
            node: 1,
            times: vec![0.0],
            values: ChannelValues::Translation(vec![Vec3::X]),
        });
        let mask = m.add_bone_mask(&["bras"]);
        m.set_blend_tree(BlendNode::Layer {
            base: Box::new(BlendNode::Clip(0)),
            over: Box::new(BlendNode::Clip(1)),
            mask,
            weight: None,
        });
        let mut tris = Vec::new();
        m.append_triangles(0.0, &mut tris);
        assert_eq!(tris[0].v0[0], 0.0, "le corps ne doit pas bouger");
        assert_eq!(tris[1].v0[0], 1.0, "le bras doit suivre la couche");
    }

    /// Le curseur propre : `play_once` joue le clip une fois, puis TIENT
    /// sa dernière pose au lieu de reboucler.
    #[test]
    fn le_curseur_joue_le_clip_une_seule_fois() {
        let mut m = tiny();
        m.clips = vec![tri_clip(1.0), tri_clip(1.0)];
        m.play_once(0, 1.0);
        assert!(!m.clip_finished(0));
        // Le sommet du cycle est à mi-durée : on doit y passer une fois.
        let mut seen_peak = false;
        for f in 0..=90 {
            let x = x_at(&mut m, f as f32 / 60.0);
            if x > 0.99 {
                seen_peak = true;
            }
        }
        assert!(seen_peak, "le cycle n'a pas été joué");
        assert!(m.clip_finished(0), "le one-shot devrait être fini");
        // Et il tient : deux secondes plus tard, toujours la fin du clip
        // (0), pas un nouveau cycle.
        let held = x_at(&mut m, 3.0);
        assert!(held < 0.01, "le one-shot a rebouclé : x={held}");
    }

    /// Le curseur propre, deuxième usage : jouer plus vite. À cadence
    /// double, le sommet du cycle arrive deux fois plus tôt.
    #[test]
    fn le_curseur_change_la_cadence() {
        let mut m = tiny();
        m.clips = vec![tri_clip(1.0), tri_clip(1.0)];
        m.set_clip_rate(0, 2.0);
        let mut x = 0.0;
        for f in 0..=15 {
            x = x_at(&mut m, f as f32 / 60.0);
        }
        // 15 frames × 1/60 s × 2 = 0,5 du cycle : le sommet.
        assert!((x - 1.0).abs() < 1e-4, "à t=0,25 s on devrait être au sommet : {x}");
    }

    /// La cadence du GROUPE : le levier que le contrôleur tourne pour
    /// caler la foulée sur la vitesse réelle au sol.
    #[test]
    fn la_cadence_du_groupe_se_regle() {
        let mut m = tiny();
        m.clips = vec![tri_clip(1.0), tri_clip(1.0)];
        m.set_sync_group(&[0]);
        m.set_sync_speed(2.0);
        // Par le mélangeur piloté : la playlist, elle, reste hors synchro
        // (c'est ce qui garde sa pose fonction pure du temps).
        m.drive(0, 0.0);
        for f in 0..=15 {
            x_at(&mut m, f as f32 / 60.0);
        }
        // Cadence propre 1 Hz × 2 = 2 Hz : en 0,25 s, une demi-phase.
        let phase = m.sync_phase();
        assert!((phase - 0.5).abs() < 1e-4, "phase={phase}");
    }

    /// L'INERTIE : sauter d'un clip à l'autre SANS fondu, et sans que ça
    /// se voie. La première frame d'après doit montrer l'ancienne pose,
    /// puis rejoindre la nouvelle sans jamais reculer.
    #[test]
    fn l_inertie_absorbe_le_saut() {
        let mut m = tiny();
        m.drive(0, 0.0);
        assert_eq!(x_at(&mut m, 0.0), 0.0);

        // Le saut brutal, pour référence : sans inertie, ça claque.
        let mut brutal = tiny();
        brutal.drive(0, 0.0);
        x_at(&mut brutal, 0.0);
        brutal.drive(1, 0.0);
        assert_eq!(x_at(&mut brutal, 1.0 / 60.0), 1.0, "le saut nu devrait claquer");

        m.inertialize(0.5);
        m.drive(1, 0.0);
        let first = x_at(&mut m, 1.0 / 60.0);
        assert!(first.abs() < 1e-5, "la première frame doit tenir l'ancienne pose : {first}");
        let mut last = first;
        for f in 2..=30 {
            let x = x_at(&mut m, f as f32 / 60.0);
            assert!(x >= last - 1e-6, "la pose recule à la frame {f} : {last} → {x}");
            assert!(x <= 1.0 + 1e-6, "dépassement : {x}");
            last = x;
        }
        // 0,5 s : l'écart est effacé.
        let end = x_at(&mut m, 0.6);
        assert!((end - 1.0).abs() < 1e-5, "l'inertie n'a pas fini de s'effacer : {end}");
    }

    /// Un squelette à deux pieds : le gauche est le plus bas (donc posé)
    /// et recule de 2 unités par cycle d'une seconde ; le droit ne bouge
    /// pas. La vitesse au sol du clip vaut donc 2.
    fn tiny_walker() -> SkinnedModel {
        let mut m = tiny();
        for (name, y) in [("mixamorig1:LeftFoot", -1.0), ("mixamorig1:RightFoot", 0.0)] {
            push_node(&mut m, name, Vec3::new(0.0, y, 0.0), Some(0));
        }
        m.clips[0].channels.push(Channel {
            node: 1,
            times: vec![0.0, 1.0],
            values: ChannelValues::Translation(vec![
                Vec3::new(0.0, -1.0, 0.0),
                Vec3::new(0.0, -1.0, -2.0),
            ]),
        });
        m.clips[0].duration = 1.0;
        m
    }

    /// La vitesse au sol se lit sous le pied POSÉ — la seule mesure
    /// possible sur des clips animés sur place.
    #[test]
    fn la_vitesse_au_sol_se_lit_sous_le_pied_pose() {
        let m = tiny_walker();
        let speed = m.clip_ground_speed(0).expect("pieds introuvables");
        // La médiane encaisse le repli du dernier intervalle (le clip
        // reboucle de −2 à 0 d'un coup) : c'est tout son intérêt ici.
        assert!((speed - 2.0).abs() < 1e-3, "vitesse mesurée : {speed}");
    }

    /// Sans pieds nommés, pas de mesure — et pas de panique non plus.
    #[test]
    fn un_squelette_sans_pieds_ne_donne_pas_de_vitesse() {
        assert!(tiny().clip_ground_speed(0).is_none());
    }

    /// La boucle complète : le contrôleur annonce sa vitesse, la cadence
    /// s'ajuste. Le clip avance naturellement à 2 u/s ; à 4 u/s demandés,
    /// il doit tourner deux fois plus vite.
    #[test]
    fn la_cadence_suit_la_vitesse_demandee() {
        let phase_apres = |want: Option<f32>| {
            let mut m = tiny_walker();
            m.set_sync_group(&[0]);
            m.drive(0, 0.0);
            m.match_ground_speed(want);
            for f in 0..=15 {
                x_at(&mut m, f as f32 / 60.0);
            }
            m.sync_phase()
        };
        // Cycle d'1 s joué à 2× pendant 0,25 s : une demi-phase.
        let double = phase_apres(Some(4.0));
        assert!((double - 0.5).abs() < 1e-4, "à 4 u/s : phase={double}");
        // À sa vitesse naturelle, la cadence ne bouge pas.
        let nominal = phase_apres(Some(2.0));
        assert!((nominal - 0.25).abs() < 1e-4, "à 2 u/s : phase={nominal}");
        // Une demande absurde est bornée, pas suivie aveuglément.
        let fou = phase_apres(Some(1000.0));
        assert!((fou - 1.0).abs() < 1e-4 || fou < 1e-4, "bridé à 4× : phase={fou}");
    }

    /// LE test du blendspace de locomotion : à toute vitesse demandée, la
    /// pose produite fait avancer les pieds exactement à cette
    /// vitesse — c'est la définition d'un pied qui ne glisse pas.
    ///
    /// Trois régimes dans un seul invariant : sous le dernier jalon c'est
    /// le MÉLANGE qui porte la vitesse (la cadence n'a rien à corriger,
    /// et c'est pour ça que les jalons doivent être les vitesses
    /// mesurées) ; au-dessus c'est la CADENCE seule ; au-delà de 4× plus
    /// rien ne peut la tenir, et l'instrument doit l'avouer plutôt que
    /// laisser croire que ça tient.
    #[test]
    fn le_blendspace_tient_la_vitesse_demandee() {
        // clip 0 : une foulée à 2 u/s ; clip 1 : sur place, 0 u/s.
        let roule = |want: f32| {
            let mut m = tiny_walker();
            m.set_sync_group(&[0, 1]);
            m.set_blend_tree(BlendNode::Blend1D {
                param: 0,
                sync: true,
                stops: vec![(0.0, BlendNode::Clip(1)), (2.0, BlendNode::Clip(0))],
            });
            m.set_param(0, want);
            m.match_ground_speed(Some(want));
            for f in 1..=4 {
                x_at(&mut m, f as f32 / 60.0);
            }
            m.ground_speed()
        };
        for want in [0.0f32, 0.5, 1.3, 2.0, 3.0, 7.9] {
            let got = roule(want);
            assert!((got - want).abs() < 1e-3, "voulu {want}, produit {got}");
        }
        let bride = roule(40.0);
        assert!((bride - 8.0).abs() < 1e-3, "borné à 4× la foulée : {bride}");
    }

    /// Un paramètre qui GLISSE : monotone, jamais au-delà de la cible, et
    /// 95 % du chemin en 3 τ. C'est ce qui remplace le fondu-enchaîné
    /// dans un arbre — il n'y a plus d'états entre lesquels fondre, juste
    /// un point qui se déplace dans l'espace de mélange.
    #[test]
    fn un_parametre_glisse_sans_depasser() {
        let mut m = tiny();
        let (tau, dt) = (0.2f32, 1.0 / 60.0);
        let mut prev = 0.0f32;
        for _ in 0..(3.0 * tau / dt).round() as usize {
            m.approach_param(0, 1.0, tau, dt);
            let v = m.param(0);
            assert!(v >= prev && v <= 1.0, "monotone et borné : {prev} → {v}");
            prev = v;
        }
        assert!((0.94..0.96).contains(&prev), "≈ 95 % en 3 τ : {prev}");
        // Constante de temps nulle : on POSE la valeur, pas de division.
        m.approach_param(1, 3.0, 0.0, dt);
        assert_eq!(m.param(1), 3.0);
    }

    /// Un clip sans vitesse mesurable (le repos) ne doit pas faire
    /// exploser le rapport : on retombe sur la cadence naturelle.
    #[test]
    fn une_vitesse_demandee_sur_un_clip_immobile_ne_diverge_pas() {
        let mut m = tiny();
        m.clips = vec![tri_clip(1.0), tri_clip(1.0)];
        m.set_sync_group(&[0]); // pas de pieds : vitesse naturelle 0
        m.drive(0, 0.0);
        m.match_ground_speed(Some(3.0));
        for f in 0..=15 {
            x_at(&mut m, f as f32 / 60.0);
        }
        let phase = m.sync_phase();
        assert!((phase - 0.25).abs() < 1e-4, "cadence naturelle attendue : {phase}");
    }

    /// Un masque inconnu ne fait pas tomber le jeu : la couche reste sans
    /// effet, `base` garde la main partout.
    #[test]
    fn un_masque_sur_un_os_absent_laisse_la_base() {
        let mut m = tiny();
        let mask = m.add_bone_mask(&["os-qui-n-existe-pas"]);
        m.set_blend_tree(BlendNode::Layer {
            base: Box::new(BlendNode::Clip(0)),
            over: Box::new(BlendNode::Clip(1)),
            mask,
            weight: None,
        });
        assert_eq!(x_at(&mut m, 0.0), 0.0);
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

    /// Diagnostic du RECALAGE : quelles pistes chaque clip porte, et sur
    /// quels os. La question qui décide de tout pour importer un jeu de
    /// données étranger : y a-t-il des pistes de TRANSLATION ailleurs que
    /// sur la hanche ? Si oui, les appliquer telles quelles remplacerait
    /// nos longueurs d'os par celles de la source.
    /// `cargo test -p engine --lib -- --ignored dump_channel_kinds --nocapture`
    #[test]
    #[ignore]
    fn dump_channel_kinds() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/character/");
        for file in ["idle.glb", "walking.glb", "running.glb", "falling_idle.glb"] {
            let Ok(bytes) = std::fs::read(format!("{root}{file}")) else {
                eprintln!("{file} absent");
                continue;
            };
            let gltf = gltf::Gltf::from_slice(&bytes).expect("glb illisible");
            let doc = gltf.document;
            let Some(anim) = doc.animations().last() else {
                continue;
            };
            let (mut rot, mut scale) = (0, 0);
            let mut translated: Vec<String> = Vec::new();
            for channel in anim.channels() {
                let name = channel
                    .target()
                    .node()
                    .name()
                    .unwrap_or("(sans nom)")
                    .to_string();
                match channel.target().property() {
                    gltf::animation::Property::Translation => translated.push(name),
                    gltf::animation::Property::Rotation => rot += 1,
                    gltf::animation::Property::Scale => scale += 1,
                    gltf::animation::Property::MorphTargetWeights => {}
                }
            }
            eprintln!(
                "{file:20} : {rot} rotations, {scale} échelles, {} translations",
                translated.len()
            );
            eprintln!("   os translatés : {translated:?}");
        }
    }

    /// Diagnostic du RECALAGE, suite : les translations que les clips
    /// imposent à NOS os s'écartent-elles de nos longueurs au repos ?
    /// Nul partout = les clips viennent du même gabarit, et filtrer les
    /// translations ne changerait rien à l'image. Non nul = nos clips
    /// déforment déjà le squelette.
    /// `cargo test -p engine --lib -- --ignored dump_bone_length_drift --nocapture`
    #[test]
    #[ignore]
    fn dump_bone_length_drift() {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
        let Ok(bytes) = std::fs::read(format!("{root}Alien.glb")) else {
            eprintln!("Alien.glb absent");
            return;
        };
        let mut m = super::SkinnedModel::from_glb(
            &bytes,
            2.4,
            [0.55, 0.80, 0.50],
            glam::Vec3::ZERO,
            0.0,
        )
        .expect("modèle illisible");
        let mut names = vec!["(base)".to_string()];
        for file in ["idle.glb", "walking.glb", "running.glb", "falling_idle.glb"] {
            if let Ok(b) = std::fs::read(format!("{root}character/{file}")) {
                if m.add_clip_from_glb(&b).is_ok() {
                    names.push(file.to_string());
                }
            }
        }
        // Le nom de la hanche : la seule translation légitime.
        let hips = m
            .node_by_name
            .iter()
            .find(|(n, _)| n.to_lowercase().contains("hips"))
            .map(|(_, &i)| i);
        for (ci, name) in names.iter().enumerate() {
            let mut worst = 0.0f32;
            let mut worst_bone = usize::MAX;
            for ch in &m.clips[ci].channels {
                if Some(ch.node) == hips {
                    continue;
                }
                if let super::ChannelValues::Translation(values) = &ch.values {
                    for v in values {
                        let d = (*v - m.nodes[ch.node].translation).length();
                        if d > worst {
                            worst = d;
                            worst_bone = ch.node;
                        }
                    }
                }
            }
            let bone = m
                .node_by_name
                .iter()
                .find(|(_, &i)| i == worst_bone)
                .map(|(n, _)| n.as_str())
                .unwrap_or("—");
            eprintln!("  clip {ci} {name:22} : écart max hors hanche {worst:.5} ({bone})");
        }
    }

    /// Le personnage que charge la scène (raytracer::assets) : Ch36 à
    /// 1,8 m s'il est là, sinon l'ancien alien à 2,4 m — avec les noms de
    /// SES clips. Les diagnostics mesurent ce qu'on voit à l'écran.
    fn character_for_diagnostics() -> (crate::skinned::SkinnedModel, [&'static str; 4]) {
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
        let load = |file: &str, height: f32, albedo: [f32; 3]| {
            let bytes = std::fs::read(format!("{root}{file}")).ok()?;
            Some(
                crate::skinned::SkinnedModel::from_glb(&bytes, height, albedo, glam::Vec3::ZERO, 0.0)
                    .expect("modèle illisible"),
            )
        };
        if let Some(m) = load("character/ch36.glb", 1.8, [1.0, 1.0, 1.0]) {
            eprintln!("personnage : Ch36 (1,8 m)");
            return (
                m,
                ["ch36_idle.glb", "ch36_walking.glb", "ch36_running.glb", "ch36_falling_idle.glb"],
            );
        }
        let m = load("Alien.glb", 2.4, [0.55, 0.80, 0.50]).expect("ni ch36.glb ni Alien.glb");
        eprintln!("personnage : Alien (2,4 m)");
        (m, ["idle.glb", "walking.glb", "running.glb", "falling_idle.glb"])
    }

    /// Diagnostic : la VITESSE AU SOL de chaque clip du personnage, lue
    /// sous le pied posé. C'est le nombre dont le contrôleur a besoin
    /// pour caler la cadence sur la vitesse réelle (set_sync_speed).
    /// `cargo test -p engine --lib -- --ignored dump_clip_speeds --nocapture`
    #[test]
    #[ignore]
    fn dump_clip_speeds() {
        let (mut m, files) = character_for_diagnostics();
        let mut names = vec!["(base)"];
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
        for file in files {
            match std::fs::read(format!("{root}character/{file}")) {
                Ok(b) => match m.add_clip_from_glb(&b) {
                    Ok(_) => names.push(file),
                    Err(e) => eprintln!("{file} : {e:#}"),
                },
                Err(_) => eprintln!("{file} absent"),
            }
        }
        eprintln!("=== vitesse au sol implicite (unités de scène / s) ===");
        for (i, name) in names.iter().enumerate() {
            match m.clip_ground_speed(i) {
                Some(v) => eprintln!("  clip {i} {name:22} : {v:.3}"),
                None => eprintln!("  clip {i} {name:22} : pieds introuvables"),
            }
        }
    }

    /// Diagnostic : L'ARBRE DE LOCOMOTION sur les VRAIS clips, poussé le
    /// long d'une rampe de vitesse comme le ferait le viewer (60 Hz,
    /// paramètre lissé). On imprime, à chaque palier, la vitesse demandée
    /// et celle que la pose produit vraiment.
    ///
    /// C'est la mesure du patinage sur les données réelles, celle que les
    /// tests unitaires ne peuvent pas faire : ils tournent sur un
    /// squelette jouet aux vitesses rondes.
    /// `cargo test -p engine --lib -- --ignored dump_locomotion --nocapture`
    #[test]
    #[ignore]
    fn dump_locomotion() {
        let (mut m, files) = character_for_diagnostics();
        let mut clips = Vec::new();
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
        for file in files {
            match std::fs::read(format!("{root}character/{file}")) {
                Ok(b) => clips.push(m.add_clip_from_glb(&b).expect("clip illisible")),
                Err(_) => {
                    eprintln!("{file} absent");
                    return;
                }
            }
        }
        let [idle, walk, run, fall] = [clips[0], clips[1], clips[2], clips[3]];
        m.set_locomotion_tree([idle, walk, run, fall]);
        eprintln!(
            "=== jalons : marche {:.3} / course {:.3} u/s ===",
            m.clip_ground_speed(walk).unwrap_or(0.0),
            m.clip_ground_speed(run).unwrap_or(0.0)
        );
        eprintln!("  voulu   produit   écart");
        let (dt, mut t) = (1.0f32 / 60.0, 0.0f32);
        let mut tris = Vec::new();
        for want in [0.0f32, 0.5, 1.0, 1.8, 2.5, 3.0, 4.0, 4.5, 5.5, 6.0, 7.0, 20.0] {
            // Une seconde de régime établi : le paramètre lissé a le
            // temps d'arriver, comme après un appui sur une touche.
            for _ in 0..60 {
                m.approach_param(crate::skinned::P_LOCO_SPEED, want, 0.12, dt);
                m.match_ground_speed(Some(m.param(crate::skinned::P_LOCO_SPEED)));
                tris.clear();
                m.append_triangles(t, &mut tris);
                t += dt;
            }
            let got = m.ground_speed();
            eprintln!(
                "  {want:6.3}  {got:7.3}  {:+7.1} %",
                if want > 1e-3 {
                    (got / want - 1.0) * 100.0
                } else {
                    0.0
                }
            );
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
