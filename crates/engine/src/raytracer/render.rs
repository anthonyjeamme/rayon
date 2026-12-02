//! La FRAME : préparation de la scène (poses, résidence, upload),
//! les passes de calcul, DLSS, le blit final et les chronos.

use bytemuck::{Pod, Zeroable};
use glam::Vec3;

use crate::camera::Camera;

use super::accel::{blas_entry, building_selection, terrain_lod_for, tree_lod_for, CharacterSlot};
use super::*;

/// Miroir exact du `struct RtUniforms` de raytrace.wgsl (attention aux
/// alignements : un vec3 occupe 16 octets, le champ f32 suivant se loge
/// dans le trou).
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(crate) struct RtUniforms {
    eye: [f32; 3],
    time: f32,
    right: [f32; 3],
    half_w: f32,
    up: [f32; 3],
    half_h: f32,
    forward: [f32; 3],
    sky_intensity: f32,
    size: [u32; 2],
    triangle_count: u32,
    traversal: u32,
    frame_index: u32,
    samples_per_frame: u32,
    reset: u32,
    furnace: u32,
    jitter: [f32; 2],
    near: f32,
    far: f32,
    jitter_fixed: u32,
    depth_linear: u32,
    light_count: u32,
    sun_enabled: u32,
    /// Nombre de triangles du décor : dans le buffer groupé (voie
    /// matérielle), les attributs de la première espèce commencent à
    /// cet offset, ceux de la seconde à static + char0.
    static_tri_count: u32,
    char0_tri_count: u32,
    debug_view: u32,
    sky_textured: u32,
    // La caméra de la frame précédente (motion vectors).
    prev_eye: [f32; 3],
    prev_half_w: f32,
    prev_right: [f32; 3],
    prev_half_h: f32,
    prev_up: [f32; 3],
    /// ReSTIR : bit 0 = réutilisation temporelle, bit 1 = jeter
    /// l'historique (lampes renumérotées par la résidence).
    restir: u32,
    prev_forward: [f32; 3],
    /// La couche de la texture du SOL (0 = sol non texturé) : le
    /// shader coupe sa lecture au-delà du fondu de distance.
    ground_layer: f32,
    /// Le second matériau du sol, la TERRE (mélange par pixel).
    dirt_base: f32,
    dirt_normal: f32,
    dirt_rough: f32,
    /// Biais de mip (≤ 0) : log2(rendu/affichage) — en DLSS, viser la
    /// taille du pixel d'AFFICHAGE que l'upscaler reconstruira.
    mip_bias: f32,
    /// Les flaques du sol : 1 = elles vivent, 0 = sol sec (monde nu).
    puddles: f32,
    max_bounces: u32,
    ris_candidates: u32,
    probe: u32,
    /// La brume de hauteur (voir fog_segment dans le shader).
    fog_density: f32,
    fog_height: f32,
    fog_base: f32,
    fog_g: f32,
    /// 1 : la brume du rayon caméra part à DLSS-RR (entrée transparence).
    fog_overlay: u32,
    /// La grille de brume volumétrique (1 = active), ses tranches.
    fog_grid: u32,
    fog_grid_near: f32,
    fog_grid_far: f32,
    /// La direction vers la lumière (−vers le soleil) ; 0 = l'historique.
    sun: [f32; 3],
    sun_pad: f32,
    /// L'air : aérosols (densité, diffusion vers l'avant), molécules.
    air_density: f32,
    air_g: f32,
    rayleigh: f32,
    air_pad: f32,
    /// Le vent et le contraste des bancs de brume (la marche par pixel
    /// recalcule la brume comme la grille).
    fog_wind: [f32; 3],
    fog_patchiness: f32,
    /// La poussière d'un volume clos (voir volumetric::FogUniforms).
    dust_min: [f32; 3],
    dust_density: f32,
    dust_max: [f32; 3],
    dust_g: f32,
}

impl RayTracer {
    /// Garantit la place pour `needed` triangles. Côté ATTRIBUTS (les
    /// deux buffers que toutes les voies lisent), et — si une voie
    /// logicielle le demande — côté ORACLE (positions chaudes, BVH,
    /// ordre). Un buffer wgpu ne grandit pas : on le recrée, puis on
    /// rattache les bind groups qui le référencent. C'est le découplage
    /// qui ouvre l'openworld : la scène rendue est dimensionnée à la
    /// création (groupée, compacte), la scène CUITE des oracles ne paie
    /// son vrai prix qu'au premier rendu logiciel.
    fn ensure_scene_capacity(&mut self, device: &wgpu::Device, needed: usize, software: bool) {
        let grow_attr = needed > self.attr_capacity;
        let grow_oracle = software && needed > self.oracle_capacity;
        if !grow_attr && !grow_oracle {
            return;
        }
        if grow_attr {
            self.triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("triangles"),
                size: (needed * std::mem::size_of::<Triangle>()) as u64,
                // COPY_SRC : recopie GPU→GPU vers la page « d'hier ».
                usage: wgpu::BufferUsages::STORAGE
                    | wgpu::BufferUsages::COPY_DST
                    | wgpu::BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            });
            self.prev_triangle_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("triangles précédents"),
                size: (needed * std::mem::size_of::<Triangle>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.attr_capacity = needed;
            // Buffers neufs : le statique qu'ils contenaient n'existe
            // plus, la voie matérielle devra le ré-envoyer.
            self.hw_static_valid = false;
        }
        if grow_oracle {
            self.tri_pos_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("positions des triangles"),
                size: (needed * std::mem::size_of::<TrianglePos>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.order_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ordre BVH"),
                size: (needed * std::mem::size_of::<u32>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.bvh_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("nœuds BVH"),
                size: (2 * needed * std::mem::size_of::<crate::bvh::BvhNode>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            self.oracle_capacity = needed;
        }
        // Recrée aussi l'accumulateur — donc repart l'échantillonnage.
        // Correct : si la capacité a bougé, la scène envoyée au GPU a
        // changé de forme, l'accumulation précédente était caduque.
        // DLSS SURVIT à cette recréation : contrairement à resize(), la
        // résolution ne bouge pas, et DLSS ne retient aucune de nos
        // textures — elles lui sont repassées à chaque évaluation. Le
        // lâcher ici plantait le viewer à la première frontière de chunk
        // (dlss_this_frame déjà décidé, unwrap sur un None trois lignes
        // plus bas) — un crash que les tests, sans DLSS, ne voyaient pas.
        // On lui demande juste d'oublier son historique temporel.
        if let Some(state) = &mut self.dlss {
            state.reset_history = true;
        }
        self.rebuild_size_dependent(device);
    }

    /// Dessine une image. `accumulate: false` = image indépendante (scène
    /// en mouvement) ; `true` = s'ajoute à l'accumulateur (pause) — le
    /// bruit fond à mesure que les échantillons s'empilent.
    pub fn render(
        &mut self,
        gpu: &crate::gpu::GpuContext,
        target: &wgpu::TextureView,
        camera: &Camera,
        time_secs: f32,
        accumulate: bool,
    ) {
        let queue = &gpu.queue;
        // La frame s'encode ET se soumet ici : depuis dlss_wgpu 3, DLSS rend
        // ses commandes dans un buffer À PART, à soumettre juste après le
        // nôtre — et ce qui suit DLSS (le blit) doit donc vivre dans un
        // troisième. L'appelant n'a plus d'encodeur à fournir.
        let mut main_encoder =
            gpu.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frame — passes du path tracer"),
                });
        let encoder = &mut main_encoder;
        // En pause (accumulation), DLSS est court-circuité : l'image qui
        // converge est l'étalon, elle reste pure.
        let dlss_this_frame = self.dlss.is_some() && !accumulate;
        // Le chrono CPU par tranche (timing::CPU_NAMES) : `lap` verse
        // le temps écoulé depuis le dernier appel dans une tranche.
        let mut cpu = [0.0f32; timing::CPU_COUNT];
        let mut mark = std::time::Instant::now();
        let mut lap = |slot: usize| {
            let now = std::time::Instant::now();
            cpu[slot] += (now - mark).as_secs_f32() * 1000.0;
            mark = now;
        };
        // Les BLAS/TLAS reconstruits cette frame sont-ils chronométrés ?
        let mut accel_timed = false;
        // --- L'animation du personnage ----------------------------------
        // 1. Poser le squelette au temps t et skinner les sommets (CPU) ;
        // 2. Reconstruire le BVH sur la scène complète ;
        // 3. Renvoyer les deux au GPU.
        // Temps figé (pause) : rien de tout ça, la scène n'a pas bougé.
        // Le MONDE suit l'œil : au passage d'une frontière de chunk, la
        // résidence change — nouveaux BLAS, assemblage et lampes refaits,
        // et la scène est marquée à reconstruire.
        let residency_changed = self.update_residency(gpu, queue, camera.eye);
        if residency_changed {
            self.last_scene_time = None;
            // L'assemblage statique a changé : sa copie GPU est périmée.
            self.hw_static_valid = false;
        }
        lap(0);
        let time_changed = self.last_scene_time != Some(time_secs);
        let mode_changed = self.last_scene_traversal != Some(self.traversal);
        if time_changed || mode_changed {
            self.last_scene_time = Some(time_secs);
            self.last_scene_traversal = Some(self.traversal);
            if time_changed {
                // Les poses de la frame deviennent les précédentes.
                for slot in &mut self.slots {
                    std::mem::swap(&mut slot.local_prev, &mut slot.local);
                    slot.local.clear();
                    slot.model.append_triangles(time_secs, &mut slot.local);
                    // Toute première frame : le présent tient lieu de passé.
                    if slot.local_prev.is_empty() {
                        slot.local_prev = slot.local.clone();
                    }
                }
            }
            lap(1);

            if self.traversal == Traversal::Hardware {
                // Voie matérielle : géométrie GROUPÉE [statique | espèces
                // locales], le TLAS place les instances — la horde est
                // gratuite, chaque espèce n'existe qu'une fois.
                //
                // ET ON NE RÉ-ENVOIE QUE CE QUI BOUGE : le statique
                // (~170 Mo de triangles avec l'herbe dense, ×2 pages)
                // partait au GPU À CHAQUE FRAME — un demi-Go de bus pour
                // des chunks immobiles. Il ne part plus qu'au changement
                // de résidence ; la frame n'écrit que la TRANCHE des
                // personnages, à la fin du buffer. `current_triangles` et
                // `prev_triangles` ne portent ici que cette tranche.
                self.current_triangles.clear();
                self.prev_triangles.clear();
                for (si, slot) in self.slots.iter().enumerate() {
                    self.current_triangles.extend_from_slice(&slot.local);
                    // La pose précédente, exprimée dans le repère de
                    // l'instance COURANTE : le shader applique
                    // object_to_world (courant) aux triangles précédents —
                    // pour une instance qui BOUGE, on pré-multiplie par
                    // (courant⁻¹ × précédent), et le shader retombe
                    // exactement sur la position monde d'hier. Exact tant
                    // qu'une espèce n'a qu'UNE instance (le personnage) ;
                    // une foule mobile demanderait les transformations
                    // précédentes par instance, côté shader.
                    let rel = self
                        .instances
                        .iter()
                        .position(|(s, _)| *s as usize == si)
                        .map(|k| self.instances[k].1.inverse() * self.instances_prev[k].1)
                        .unwrap_or(glam::Mat4::IDENTITY);
                    if rel == glam::Mat4::IDENTITY {
                        self.prev_triangles.extend_from_slice(&slot.local_prev);
                    } else {
                        for t in &slot.local_prev {
                            let mut w = *t;
                            w.v0 = rel.transform_point3(Vec3::from(t.v0)).to_array();
                            w.v1 = rel.transform_point3(Vec3::from(t.v1)).to_array();
                            w.v2 = rel.transform_point3(Vec3::from(t.v2)).to_array();
                            self.prev_triangles.push(w);
                        }
                    }
                }
                // Le personnage a pu bouger (et le terrain changer de
                // niveau) : leurs emplacements du TLAS se réécrivent.
                self.refresh_tlas_instances(camera.eye);
                let static_len = self.static_region.len();
                // La région des espèces se mesure aux CAPACITÉS des
                // slots (tri_count), pas aux poses du moment : les bases
                // d'attributs de la flore dans le TLAS sont calculées
                // ainsi — les deux doivent tomber au même octet.
                let species_total: usize =
                    self.slots.iter().map(|s| s.tri_count).sum();
                let flora_total: usize =
                    self.flora_slots.iter().map(|f| f.tri_count).sum();
                let building_total: usize =
                    self.building_slots.iter().map(|f| f.tri_count).sum();
                let tree_total: usize =
                    self.tree_slots.iter().map(|f| f.tri_count).sum();
                let scene_total: usize =
                    self.scene_slot.iter().map(|f| f.tri_count).sum();
                let total = static_len
                    + species_total
                    + flora_total
                    + building_total
                    + tree_total
                    + scene_total;
                // Aujourd'hui la groupée tient toujours (dimensionnée à la
                // création) ; le jour où des espèces arrivent en streaming,
                // c'est ici qu'elles trouveront de la place.
                self.ensure_scene_capacity(&gpu.device, total, false);
                lap(2);
                if !self.hw_static_valid {
                    // Le statique : UNE traversée du bus, puis la page
                    // « d'hier » se recopie GPU→GPU (immobile, sa
                    // position d'hier EST sa position d'aujourd'hui —
                    // et ~170 Mo de moins par échange de résidence).
                    queue.write_buffer(
                        &self.triangle_buffer,
                        0,
                        bytemuck::cast_slice(&self.static_region),
                    );
                    // Les attributs de la FLORE puis du BÂTIMENT, en
                    // local, après la région des espèces — immobiles.
                    let mut off =
                        ((static_len + species_total) * std::mem::size_of::<Triangle>()) as u64;
                    for f in self
                        .flora_slots
                        .iter()
                        .chain(self.building_slots.iter())
                        .chain(self.tree_slots.iter())
                        .chain(self.scene_slot.iter())
                    {
                        if f.tri_count > 0 {
                            queue.write_buffer(
                                &self.triangle_buffer,
                                off,
                                bytemuck::cast_slice(&f.tris),
                            );
                        }
                        off += (f.tri_count * std::mem::size_of::<Triangle>()) as u64;
                    }
                    // Tout l'immobile d'un bloc : [statique | espèces |
                    // flore … scène]. La tranche des espèces au milieu
                    // sera réécrite par la frame juste après — copier
                    // large et laisser la frame repasser dessus est
                    // plus simple que deux copies trouées.
                    let immobile_end = off;
                    let mut enc =
                        gpu.device
                            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                                label: Some("page d'hier du statique"),
                            });
                    enc.copy_buffer_to_buffer(
                        &self.triangle_buffer,
                        0,
                        &self.prev_triangle_buffer,
                        0,
                        immobile_end,
                    );
                    queue.submit([enc.finish()]);
                    self.hw_static_valid = true;
                }
                let tail_off = (static_len * std::mem::size_of::<Triangle>()) as u64;
                if !self.current_triangles.is_empty() {
                    queue.write_buffer(
                        &self.triangle_buffer,
                        tail_off,
                        bytemuck::cast_slice(&self.current_triangles),
                    );
                    queue.write_buffer(
                        &self.prev_triangle_buffer,
                        tail_off,
                        bytemuck::cast_slice(&self.prev_triangles),
                    );
                }
                self.triangle_count = total as u32;

                // Les poses vers le pilote, puis reconstruction des BLAS
                // de la horde et du TLAS — dans des soumissions SÉPARÉES
                // (appris à la dure : sans frontière de soumission, la
                // construction court avec la passe de calcul).
                for slot in &self.slots {
                    let flat: Vec<[f32; 3]> =
                        slot.local.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                    queue.write_buffer(&slot.blas_vertex_buffer, 0, bytemuck::cast_slice(&flat));
                }
                lap(3);
                // Les chronos GPU des constructions : deux timestamps
                // hors passe autour de chacune, si la carte sait faire.
                let accel_queries = self
                    .timer
                    .as_ref()
                    .filter(|t| t.inside_encoders)
                    .map(|t| &t.query_set);
                accel_timed = accel_queries.is_some();
                let mut blas_encoder =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("construction BLAS horde"),
                        });
                let entries: Vec<wgpu::BlasBuildEntry> = self
                    .slots
                    .iter()
                    .map(|s| {
                        blas_entry(
                            &s.blas,
                            &s.blas_size,
                            &s.blas_vertex_buffer,
                            &s.blas_index_buffer,
                        )
                    })
                    .collect();
                if let Some(q) = accel_queries {
                    blas_encoder.write_timestamp(q, timing::PAIR_BLAS * 2);
                }
                blas_encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
                if let Some(q) = accel_queries {
                    blas_encoder.write_timestamp(q, timing::PAIR_BLAS * 2 + 1);
                }
                queue.submit([blas_encoder.finish()]);
                let mut tlas_encoder =
                    gpu.device
                        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                            label: Some("construction TLAS"),
                        });
                if let Some(q) = accel_queries {
                    tlas_encoder.write_timestamp(q, timing::PAIR_TLAS * 2);
                }
                tlas_encoder
                    .build_acceleration_structures(std::iter::empty(), std::iter::once(&self.tlas));
                if let Some(q) = accel_queries {
                    tlas_encoder.write_timestamp(q, timing::PAIR_TLAS * 2 + 1);
                }
                queue.submit([tlas_encoder.finish()]);
                lap(4);
            } else {
                // Voies logicielles (les oracles) : la scène est CUITE —
                // chaque instance dupliquée en espace monde. Lourd, mais
                // c'est le prix de la vérité : c'est exactement ce que le
                // test « cuit vs instancié » compare au matériel.
                let bake = |use_prev: bool,
                            statics: &[Triangle],
                            slots: &[CharacterSlot],
                            instances: &[(u32, glam::Mat4)],
                            out: &mut Vec<Triangle>| {
                    out.clear();
                    out.extend_from_slice(statics);
                    for (slot_index, m) in instances {
                        let slot = &slots[*slot_index as usize];
                        let local = if use_prev { &slot.local_prev } else { &slot.local };
                        let rot = glam::Mat3::from_mat4(*m);
                        for t in local.iter() {
                            let mut w = *t;
                            w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                            w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                            w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                            w.n0 = (rot * Vec3::from(t.n0)).to_array();
                            w.n1 = (rot * Vec3::from(t.n1)).to_array();
                            w.n2 = (rot * Vec3::from(t.n2)).to_array();
                            out.push(w);
                        }
                    }
                };
                let mut current = std::mem::take(&mut self.current_triangles);
                let mut prev = std::mem::take(&mut self.prev_triangles);
                // Le statique de l'ORACLE : les props de chaque chunk +
                // LE niveau de terrain que la voie matérielle pose
                // (même sélection, même œil) — static_region contient
                // les trois niveaux, en cuire plus d'un doublerait la
                // matière et l'oracle divergerait.
                let mut oracle_statics: Vec<Triangle> = Vec::new();
                let square = self.resident_square();
                for (key, props, lods) in &self.chunk_regions {
                    oracle_statics.extend_from_slice(&self.static_region[props.clone()]);
                    let lod = terrain_lod_for(*key, camera.eye, square);
                    oracle_statics
                        .extend_from_slice(&self.static_region[lods[lod].clone()]);
                }
                bake(false, &oracle_statics, &self.slots, &self.instances, &mut current);
                // La scène d'hier se cuit avec les transformations
                // d'HIER : les motion vectors du personnage en dépendent.
                bake(true, &oracle_statics, &self.slots, &self.instances_prev, &mut prev);
                // La FLORE cuite en monde, recette du shader (mat3 de
                // l'object_to_world sur les normales — l'échelle uniforme
                // se lave à la normalisation) : l'oracle juge donc
                // l'instanciation EXACTEMENT, comme pour le personnage.
                // La flore ne bouge pas : les deux pages reçoivent les
                // mêmes transformations.
                let bake_flora = |out: &mut Vec<Triangle>| {
                    for key in &self.resident {
                        let Some(cg) = self.chunks_gpu.get(key) else {
                            continue;
                        };
                        for (var, m) in &cg.chunk.flora {
                            let rot = glam::Mat3::from_mat4(*m);
                            for t in &self.flora_slots[*var as usize].tris {
                                let mut w = *t;
                                w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                                w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                                w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                                out.push(w);
                            }
                        }
                    }
                };
                bake_flora(&mut current);
                bake_flora(&mut prev);
                // Les MURS, cuits chacun à la COUPE D'AMAS que la voie
                // matérielle pose (même œil, même fonction) — l'oracle
                // juge aussi cette sélection, mur par mur.
                if !self.building_slots.is_empty() {
                    for m in &self.building_instances {
                        let rot = glam::Mat3::from_mat4(*m);
                        let selected = building_selection(camera.eye, m, &self.building_infos);
                        let bake_building = |out: &mut Vec<Triangle>| {
                            for (slot, keep) in self.building_slots.iter().zip(&selected) {
                                if !*keep {
                                    continue;
                                }
                                for t in &slot.tris {
                                    let mut w = *t;
                                    w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                                    w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                                    w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                                    w.n0 = (rot * Vec3::from(t.n0)).to_array();
                                    w.n1 = (rot * Vec3::from(t.n1)).to_array();
                                    w.n2 = (rot * Vec3::from(t.n2)).to_array();
                                    out.push(w);
                                }
                            }
                        };
                        bake_building(&mut current);
                        bake_building(&mut prev);
                    }
                }
                // Les ARBRES, cuits chacun au niveau que la voie
                // matérielle pose (même œil) — chunks et forêt
                // lointaine confondus (celle-ci n'existe qu'en
                // résidence pleine, où aucun oracle ne tourne).
                if !self.tree_slots.is_empty() {
                    for (sp, m) in &self.tree_instances {
                        let rot = glam::Mat3::from_mat4(*m);
                        // Le MÊME emplacement que la voie matérielle
                        // (espèce × niveaux + niveau) : c'est le contrat
                        // que l'oracle hw/sw vérifie au pixel près.
                        let slot = (*sp as usize * TREE_LODS
                            + tree_lod_for(camera.eye, m))
                        .min(self.tree_slots.len() - 1);
                        let bake_tree = |out: &mut Vec<Triangle>| {
                            for t in &self.tree_slots[slot].tris {
                                let mut w = *t;
                                w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                                w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                                w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                                out.push(w);
                            }
                        };
                        bake_tree(&mut current);
                        bake_tree(&mut prev);
                    }
                }
                // L'horizon, en résidence pleine (aucun test n'y va).
                if self.resident_radius < 0 {
                    for t in &self.far_terrain {
                        current.extend_from_slice(&t.tris);
                        prev.extend_from_slice(&t.tris);
                    }
                    // La scène invitée, cuite à sa pose.
                    if let Some(sc) = &self.scene_slot {
                        let m = self.scene_instance;
                        let rot = glam::Mat3::from_mat4(m);
                        for out in [&mut current, &mut prev] {
                            for t in &sc.tris {
                                let mut w = *t;
                                w.v0 = m.transform_point3(Vec3::from(t.v0)).to_array();
                                w.v1 = m.transform_point3(Vec3::from(t.v1)).to_array();
                                w.v2 = m.transform_point3(Vec3::from(t.v2)).to_array();
                                w.n0 = (rot * Vec3::from(t.n0)).to_array();
                                w.n1 = (rot * Vec3::from(t.n1)).to_array();
                                w.n2 = (rot * Vec3::from(t.n2)).to_array();
                                out.push(w);
                            }
                        }
                    }
                }
                self.current_triangles = current;
                self.prev_triangles = prev;

                // La scène cuite paie son prix ICI, pas à la création :
                // premier rendu logiciel (ou scène qui a grossi) → les
                // buffers d'oracle prennent leur vraie taille.
                self.ensure_scene_capacity(&gpu.device, self.current_triangles.len(), true);

                let (nodes, order) = crate::bvh::build(&self.current_triangles);
                self.nodes = nodes;
                self.order = order;
                queue.write_buffer(&self.order_buffer, 0, bytemuck::cast_slice(&self.order));
                queue.write_buffer(&self.bvh_buffer, 0, bytemuck::cast_slice(&self.nodes));
                let positions: Vec<TrianglePos> =
                    self.current_triangles.iter().map(TrianglePos::from).collect();
                queue.write_buffer(&self.tri_pos_buffer, 0, bytemuck::cast_slice(&positions));

                // La voie CUITE envoie la scène ENTIÈRE (c'est l'oracle,
                // il paie le prix de la vérité) — et laisse le buffer
                // dans un état que la voie matérielle devra réécrire.
                self.hw_static_valid = false;
                self.triangle_count = self.current_triangles.len() as u32;
                queue.write_buffer(
                    &self.triangle_buffer,
                    0,
                    bytemuck::cast_slice(&self.current_triangles),
                );
                queue.write_buffer(
                    &self.prev_triangle_buffer,
                    0,
                    bytemuck::cast_slice(&self.prev_triangles),
                );
            }

            // Les transformations de cette frame deviennent celles
            // d'hier — au même rythme que les poses (le temps qui bouge).
            if time_changed {
                self.instances_prev.clone_from(&self.instances);
            }
            // (Voies logicielles : toute la cuisson tombe ici.)
            lap(2);
        }
        self.frame_index = self.frame_index.wrapping_add(1);

        // La caméra décomposée en repère orthonormé pour fabriquer les
        // rayons : avant, droite, haut, et l'ouverture (tan du fov).
        let forward = (camera.target - camera.eye).normalize();
        let right = forward.cross(camera.up).normalize();
        let up = right.cross(forward);
        let half_h = (camera.fov_y_deg.to_radians() * 0.5).tan();
        let half_w = half_h * self.width as f32 / self.height.max(1) as f32;
        // La caméra d'hier (motion vectors) ; première frame : celle-ci.
        let prev_cam = self
            .prev_camera
            .unwrap_or((camera.eye, right, up, forward, half_w, half_h));
        self.prev_camera = Some((camera.eye, right, up, forward, half_w, half_h));

        // Le jitter sous-pixel : imposé par DLSS quand il est actif (il
        // doit connaître le décalage pour recombiner les images).
        let render_res = glam::UVec2::new(self.width, self.height);
        let jitter = if dlss_this_frame {
            glam::Vec2::from(match &self.dlss.as_ref().unwrap().kind {
                DlssKind::SuperResolution(c) => {
                    c.suggested_jitter(self.frame_index, render_res.to_array())
                }
                DlssKind::RayReconstruction(c) => {
                    c.suggested_jitter(self.frame_index, render_res.to_array())
                }
            })
        } else {
            glam::Vec2::ZERO
        };
        let depth_linear =
            matches!(&self.dlss, Some(s) if matches!(s.kind, DlssKind::RayReconstruction(_)));

        // La GRILLE de brume volumétrique : Gap, brume non nulle, voie
        // matérielle (ses rayons d'ombre passent par le TLAS) et monde
        // ouvert — jamais dans les tests.
        let fog_grid_on = self.fog_volumetric
            && (self.fog.density > 0.0 || self.air.density > 0.0 || self.air.rayleigh > 0.0)
            && self.resident_radius < 0
            && matches!(self.traversal, Traversal::Hardware);
        // La poussière de la salle aux rayons : FORTE (pour les essais,
        // la lame de lumière doit sauter aux yeux) — à 0,12/m, la salle
        // garde 10 % de sa transparence sur sa longueur.
        const DUST_DENSITY: f32 = 0.12;
        const DUST_G: f32 = 0.55;
        let dust = crate::world::hall_dust();
        let openings = crate::world::hall_openings();
        let uniforms = RtUniforms {
            eye: camera.eye.to_array(),
            time: time_secs,
            right: right.to_array(),
            half_w,
            up: up.to_array(),
            half_h,
            forward: forward.to_array(),
            sky_intensity: self.sky_intensity,
            size: [self.width, self.height],
            triangle_count: self.triangle_count,
            traversal: match self.traversal {
                Traversal::BruteForce => 0,
                Traversal::SoftwareBvh => 1,
                Traversal::Hardware => 2,
            },
            frame_index: self.frame_index,
            samples_per_frame: self.samples_per_frame,
            reset: !accumulate as u32,
            furnace: self.furnace as u32,
            jitter: jitter.to_array(),
            near: camera.near,
            far: camera.far,
            jitter_fixed: dlss_this_frame as u32,
            depth_linear: depth_linear as u32,
            light_count: self.light_count,
            sun_enabled: self.sun_enabled as u32,
            static_tri_count: self.static_region.len() as u32,
            char0_tri_count: self.slots.first().map_or(0, |s| s.tri_count) as u32,
            debug_view: self.debug_view as u32,
            // En PLEINE JOURNÉE, l'image du couchant s'efface devant le
            // ciel procédural bleu (le repli est devenu le beau temps).
            sky_textured: (self.sky_textured && !self.sky_day) as u32,
            prev_eye: prev_cam.0.to_array(),
            prev_half_w: prev_cam.4,
            prev_right: prev_cam.1.to_array(),
            prev_half_h: prev_cam.5,
            prev_up: prev_cam.2.to_array(),
            // La réutilisation temporelle ne vaut qu'à un échantillon
            // par frame — le régime du temps réel (et de l'instrument
            // d'accumulation qui mesure son biais). Bit 1 : la résidence
            // a renuméroté les lampes — l'historique ment, qu'il soit
            // jeté.
            restir: if self.restir_temporal && self.samples_per_frame == 1 {
                1 | (((residency_changed || self.restir_drop_history) as u32) << 1)
                    | ((self.restir_spatial as u32) << 2)
            } else {
                0
            } | ((self.radiance_cache as u32) << 3),
            prev_forward: prev_cam.3.to_array(),
            ground_layer: self.ground_layer,
            dirt_base: self.ground_dirt.base,
            dirt_normal: self.ground_dirt.normal,
            dirt_rough: self.ground_dirt.roughness,
            mip_bias: (self.height as f32 / self.display_height.max(1) as f32)
                .log2()
                .min(0.0),
            puddles: if crate::world::props_enabled() { 1.0 } else { 0.0 },
            max_bounces: self.max_bounces.max(1),
            ris_candidates: self.ris_candidates.max(1),
            probe: self.probe,
            fog_density: self.fog.density,
            fog_height: self.fog.height,
            fog_base: self.fog.base,
            fog_g: self.fog.g,
            fog_overlay: (depth_linear && dlss_this_frame && self.fog_via_dlss) as u32,
            fog_grid: fog_grid_on as u32,
            fog_grid_near: super::volumetric::NEAR,
            fog_grid_far: super::volumetric::FAR,
            sun: match self.sun_hour {
                Some(h) => (-super::volumetric::sun_towards(h)).to_array(),
                None => [0.0; 3],
            },
            sun_pad: 0.0,
            air_density: self.air.density,
            air_g: self.air.g,
            rayleigh: self.air.rayleigh,
            air_pad: 0.0,
            fog_wind: self.fog_wind.to_array(),
            fog_patchiness: self.fog_patchiness,
            dust_min: dust.map_or([0.0; 3], |d| d.0),
            dust_density: if dust.is_some() { DUST_DENSITY } else { 0.0 },
            dust_max: dust.map_or([0.0; 3], |d| d.1),
            dust_g: DUST_G,
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));

        // La BRUME VOLUMÉTRIQUE (voir volumetric.rs) : injection puis
        // cumul, avant le noyau qui lit le cumul.
        if fog_grid_on {
            let to_sun = match self.sun_hour {
                Some(h) => super::volumetric::sun_towards(h),
                None => -glam::Vec3::new(-0.45, -1.0, -0.25).normalize(),
            };
            // La même teinte que sun_energy() du noyau.
            let k = {
                let t = ((to_sun.y - 0.02) / (0.5 - 0.02)).clamp(0.0, 1.0);
                t * t * (3.0 - 2.0 * t)
            };
            let tint = glam::Vec3::new(1.0, 0.55, 0.28).lerp(glam::Vec3::ONE, k);
            let sun_energy = glam::Vec3::new(1.9, 1.72, 1.42) * tint;
            // La lumière du ciel que reçoit la brume : l'horizon laiteux
            // du ciel de jour, ou un gris sombre la nuit.
            let sky = if self.sky_day {
                glam::Vec3::new(0.72, 0.80, 0.93) * self.sky_intensity
            } else {
                glam::Vec3::new(0.30, 0.28, 0.34) * self.sky_intensity
            };
            self.fog_grid.dispatch(
                queue,
                encoder,
                super::volumetric::FogUniforms {
                    eye: camera.eye.to_array(),
                    time: time_secs,
                    right: right.to_array(),
                    half_w,
                    up: up.to_array(),
                    half_h,
                    forward: forward.to_array(),
                    frame: self.frame_index,
                    prev_eye: prev_cam.0.to_array(),
                    prev_half_w: prev_cam.4,
                    prev_right: prev_cam.1.to_array(),
                    prev_half_h: prev_cam.5,
                    prev_up: prev_cam.2.to_array(),
                    history: 0.0,
                    prev_forward: prev_cam.3.to_array(),
                    sun_on: if self.sun_enabled { 1.0 } else { 0.0 },
                    to_sun: to_sun.to_array(),
                    g: self.fog.g,
                    sun_energy: sun_energy.to_array(),
                    density: self.fog.density,
                    sky: sky.to_array(),
                    height: self.fog.height,
                    wind: self.fog_wind.to_array(),
                    base: self.fog.base,
                    near: 0.0,
                    far: 0.0,
                    patchiness: self.fog_patchiness,
                    air_density: self.air.density,
                    dims: [0; 3],
                    air_g: self.air.g,
                    rayleigh: self.air.rayleigh,
                    pad1: 0.0,
                    pad2: 0.0,
                    pad3: 0.0,
                    dust_min: dust.map_or([0.0; 3], |d| d.0),
                    dust_density: if dust.is_some() { DUST_DENSITY } else { 0.0 },
                    dust_max: dust.map_or([0.0; 3], |d| d.1),
                    dust_g: DUST_G,
                    open0_min: openings.map_or([0.0; 3], |o| o[0].0),
                    open_count: if openings.is_some() { 2 } else { 0 },
                    open0_max: openings.map_or([0.0; 3], |o| o[0].1),
                    open_wall: crate::world::HALL_WALL,
                    open1_min: openings.map_or([0.0; 3], |o| o[1].0),
                    open_pad1: 0.0,
                    open1_max: openings.map_or([0.0; 3], |o| o[1].1),
                    open_pad2: 0.0,
                },
            );
        }

        // Passe 0 (tap spatial actif) : la carte de duplication — elle
        // lit la page d'hier des réservoirs, que la passe 1 lira aussi,
        // et compte les copies d'échantillons entre voisins ; la fusion
        // s'en sert pour fondre le plafond de confiance là où le tap
        // spatial a essaimé. Sans tap spatial, rien n'essaime : la
        // passe (≈ 2 Go/s de lectures) serait du gaspillage.
        // Les chronos : chaque passe écrit sa paire début/fin dans le
        // query set. La paire d'une passe conditionnelle n'existe que
        // si la passe tourne — le bitmask des paires écrites se déduit
        // des mêmes conditions, à la fin.
        let ts = |pair: u32| -> Option<wgpu::ComputePassTimestampWrites<'_>> {
            self.timer.as_ref().map(|t| wgpu::ComputePassTimestampWrites {
                query_set: &t.query_set,
                beginning_of_pass_write_index: Some(pair * 2),
                end_of_pass_write_index: Some(pair * 2 + 1),
            })
        };

        if (uniforms.restir & 4) != 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe duplication ReSTIR"),
                timestamp_writes: ts(0),
            });
            pass.set_pipeline(&self.dedup_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 0 bis (cache de radiance) : replier les dépôts de la
        // frame passée dans les valeurs résolues — le rendu qui suit
        // lit un cache à jour et dépose dans des accumulateurs vides.
        if (uniforms.restir & 8) != 0 {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe résolution cache"),
                timestamp_writes: ts(1),
            });
            pass.set_pipeline(&self.cache_resolve_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(1_048_576 / 256, 1, 1);
        }

        // Passe 1 : le calcul. Un groupe de 8×8 pixels par workgroup.
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("passe raytracing"),
                timestamp_writes: ts(2),
            });
            pass.set_pipeline(&self.compute_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 1 bis (étage spatial actif) : les paires réciproques
        // corrigent la page du JOUR sur place — le résultat nourrit le
        // tap temporel de la frame suivante, pas l'image de celle-ci.
        if (uniforms.restir & 4) != 0 {
            {
                let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("passe spatiale ReSTIR"),
                    timestamp_writes: ts(3),
                });
                pass.set_pipeline(&self.spatial_pipeline);
                pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
                pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
            }
            // La recopie scratch → page du jour, dans SA passe : la
            // frontière de passe garantit que le gather est posé.
            // (Hors du chrono « spatial » — ~une copie de 7 Mo.)
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
                label: Some("recopie spatiale ReSTIR"),
                timestamp_writes: None,
            });
            pass.set_pipeline(&self.spatial_copy_pipeline);
            pass.set_bind_group(0, &self.size_dep.compute_bind_group, &[]);
            pass.dispatch_workgroups(self.width.div_ceil(8), self.height.div_ceil(8), 1);
        }

        // Passe 2 (mode DLSS) : la reconstruction. DLSS lit les buffers
        // basse résolution et écrit l'image pleine résolution — en Ray
        // Reconstruction, il DÉBRUITE en plus, guidé par le G-buffer.
        let mut blit_from_dlss = false;
        // Le buffer de commandes de DLSS, à soumettre juste après le nôtre.
        let mut dlss_commands: Option<wgpu::CommandBuffer> = None;
        if dlss_this_frame {
            // Le chrono DLSS : deux timestamps HORS passe (l'évaluation
            // n'est pas une passe à nous), si la carte sait faire.
            if let Some(t) = &self.timer {
                if t.inside_encoders {
                    encoder.write_timestamp(&t.query_set, 8);
                }
            }
            let dlss = self.dlss.as_mut().unwrap();
            let result = match &mut dlss.kind {
                DlssKind::SuperResolution(context) => {
                    let params =
                        dlss_wgpu::super_resolution::DlssSuperResolutionRenderParameters {
                            color: &self.size_dep.hdr_view,
                            depth: &self.size_dep.depth_view,
                            motion_vectors: &self.size_dep.mv_view,
                            exposure:
                                dlss_wgpu::super_resolution::DlssSuperResolutionExposure::Automatic,
                            bias: None,
                            dlss_output: &dlss.output_view,
                            reset: dlss.reset_history,
                            jitter_offset: jitter.to_array(),
                            partial_texture_size: Some(render_res.to_array()),
                            motion_vector_scale: None,
                        };
                    context.render(params, encoder, &gpu.adapter)
                }
                DlssKind::RayReconstruction(context) => {
                    let params =
                        dlss_wgpu::ray_reconstruction::DlssRayReconstructionRenderParameters {
                            diffuse_albedo: &self.size_dep.diffuse_view,
                            specular_albedo: &self.size_dep.specular_view,
                            normals: &self.size_dep.normal_rough_view,
                            roughness: None, // dans l'alpha des normales (Packed)
                            color: &self.size_dep.hdr_view,
                            depth: &self.size_dep.depth_view,
                            motion_vectors: &self.size_dep.mv_view,
                            // Le mouvement de ce qui se REFLÈTE, calculé à
                            // part : sans lui le débruiteur traîne les
                            // reflets du cube d'or, qui ne bouge pas alors
                            // que ce qu'il montre danse.
                            specular_guide:
                                dlss_wgpu::ray_reconstruction::DlssRayReconstructionSpecularGuide::SpecularMotionVectors(
                                    &self.size_dep.spec_mv_view,
                                ),
                            // La brume du rayon caméra, posée par-dessus
                            // sans débruitage (opacité nulle sans brume).
                            transparency_overlay: self.fog_via_dlss.then_some(
                                dlss_wgpu::ray_reconstruction::DlssRayReconstructionTransparencyOverlay::Premultiplied(
                                    &self.size_dep.fog_view,
                                ),
                            ),
                            color_before_transparency: None,
                            screen_space_subsurface_scattering_guide: None,
                            depth_of_field_guide: None,
                            responsivity_mask: None,
                            alpha: None,
                            dlss_output_alpha: None,
                            dlss_output: &dlss.output_view,
                            reset: dlss.reset_history,
                            jitter_offset: jitter.to_array(),
                            partial_texture_size: Some(render_res.to_array()),
                            motion_vector_scale: None,
                        };
                    context.render(params, encoder, &gpu.adapter)
                }
            };
            match result {
                Ok(commands) => {
                    dlss.reset_history = false;
                    blit_from_dlss = true;
                    dlss_commands = Some(commands);
                }
                Err(err) => log::error!("évaluation DLSS : {err}"),
            }
        }
        // Ce qui suit DLSS (fin de son chrono, blit, résolution des
        // chronos) s'encode APRÈS lui : dans un encodeur à part quand DLSS
        // a rendu, dans le nôtre sinon.
        let mut post_encoder = blit_from_dlss.then(|| {
            gpu.device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                    label: Some("frame — après DLSS"),
                })
        });
        let encoder: &mut wgpu::CommandEncoder = match post_encoder.as_mut() {
            Some(post) => post,
            None => encoder,
        };
        if dlss_this_frame {
            if let Some(t) = &self.timer {
                if t.inside_encoders {
                    encoder.write_timestamp(&t.query_set, 9);
                }
            }
        }

        // Passe 3 : la recopie plein écran vers la cible — depuis la
        // sortie DLSS (HDR, tone mapping au passage) ou depuis l'image
        // du path tracer (déjà tone mappée).
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("passe blit"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: target,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                multiview_mask: None,
                timestamp_writes: self.timer.as_ref().map(|t| {
                    wgpu::RenderPassTimestampWrites {
                        query_set: &t.query_set,
                        beginning_of_pass_write_index: Some(timing::PAIR_BLIT * 2),
                        end_of_pass_write_index: Some(timing::PAIR_BLIT * 2 + 1),
                    }
                }),
                occlusion_query_set: None,
            });
            if blit_from_dlss {
                let dlss = self.dlss.as_ref().unwrap();
                pass.set_pipeline(&self.tonemap_blit_pipeline);
                pass.set_bind_group(0, &dlss.output_blit_bind_group, &[]);
            } else {
                pass.set_pipeline(&self.blit_pipeline);
                pass.set_bind_group(0, &self.size_dep.blit_bind_group, &[]);
            }
            pass.draw(0..3, 0..1);
        }

        // Les chronos : résoudre les paires écrites cette frame vers le
        // buffer de lecture. Les conditions reproduisent celles des
        // passes — résoudre une query jamais écrite est interdit.
        if let Some(t) = &mut self.timer {
            // Le noyau et le blit tournent toujours.
            let mut written = 0b100u32 | (1 << timing::PAIR_BLIT);
            if accel_timed {
                written |= (1 << timing::PAIR_BLAS) | (1 << timing::PAIR_TLAS);
            }
            if (uniforms.restir & 4) != 0 {
                written |= 0b1001; // duplication + spatiale
            }
            if (uniforms.restir & 8) != 0 {
                written |= 0b10; // résolution du cache
            }
            if dlss_this_frame && t.inside_encoders {
                written |= 0b10000;
            }
            for p in 0..timing::PASS_COUNT as u32 {
                if written & (1 << p) != 0 {
                    encoder.resolve_query_set(
                        &t.query_set,
                        2 * p..2 * p + 2,
                        &t.resolve,
                        u64::from(p) * 256,
                    );
                }
            }
            encoder.copy_buffer_to_buffer(&t.resolve, 0, &t.staging, 0, t.resolve.size());
            t.written = written;
        }
        // La soumission, dans l'ordre : nos passes, DLSS, puis l'après-DLSS.
        let mut buffers = vec![main_encoder.finish()];
        buffers.extend(dlss_commands);
        buffers.extend(post_encoder.map(|e| e.finish()));
        queue.submit(buffers);
        lap(5);
        self.cpu_ms = cpu;
    }
}
