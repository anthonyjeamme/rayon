//! Les structures d'ACCÉLÉRATION et la résidence : fabrique de BLAS,
//! GPU des chunks, flore/bâtiments/horizon instanciés, sélection des
//! niveaux de détail, et l'écriture des instances du TLAS.

use glam::Vec3;

use super::*;

/// Une espèce de la horde : le modèle animé, sa pose de la frame (espace
/// LOCAL, pieds à l'origine — le TLAS place les instances), et son BLAS.
pub(crate) struct CharacterSlot {
    pub(crate) model: crate::skinned::SkinnedModel,
    pub(crate) local: Vec<Triangle>,
    pub(crate) local_prev: Vec<Triangle>,
    pub(crate) tri_count: usize,
    pub(crate) blas_vertex_buffer: wgpu::Buffer,
    pub(crate) blas_index_buffer: wgpu::Buffer,
    pub(crate) blas_size: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub(crate) blas: wgpu::Blas,
}

/// Capacité du buffer de lampes : fixe, pour ne jamais rattacher les
/// bind groups au passage d'une frontière de chunk. 25 chunks résidents
/// × ~3 lampes, plus les ~96 appliques d'une scène invitée (le Bistro)
/// — de la marge.
///
/// (Porté à 1 024 pour la place de fête de Gap : ~270 ampoules de
/// guirlandes, plus les lanternes.)
pub(crate) const LIGHT_CAPACITY: usize = 1024;

/// La GRILLE de lampes : un carré de cellules XZ posé sur la boîte des
/// lampes ± leur portée. Chaque cellule liste les lampes dont la
/// fenêtre de portée peut l'atteindre — la sélection pondérée itère la
/// LISTE LOCALE (souvent vide dans la nature, ~dizaines au village) au
/// lieu des ~200 lampes résidentes à chaque impact. La liste est
/// CONSERVATRICE (distance cellule→centre ≤ portée) : toute lampe de
/// poids non nul y figure, l'estimateur ne change pas d'un bit.
pub(crate) const LIGHT_GRID_DIM: usize = 48;
/// Capacité du buffer en u32 : en-tête (4) + cellules (2 par case) +
/// liste d'index (le reste).
/// La liste est dimensionnée au PIRE cas — chaque lampe dans chaque
/// case (~9 Mo) : une place de fête serrée met des centaines de lampes
/// dans les mêmes cases, et l'ancien plafond (262 144) sautait.
pub(crate) const LIGHT_GRID_U32S: usize =
    4 + 2 * LIGHT_GRID_DIM * LIGHT_GRID_DIM + LIGHT_CAPACITY * LIGHT_GRID_DIM * LIGHT_GRID_DIM;

/// Construit le contenu du buffer de grille. Layout (u32) :
/// [0] origine x (bits f32), [1] origine z, [2] 1/cellule (bits f32),
/// [3] dim (0 = pas de grille), puis dim² paires (offset absolu, count),
/// puis les index de lampes.
pub(crate) fn light_grid(lights: &[QuadLight]) -> Vec<u32> {
    let dim = LIGHT_GRID_DIM;
    let mut out = vec![0u32; 4 + 2 * dim * dim];
    if lights.is_empty() {
        return out; // dim = 0 : le shader retombe sur la liste identité
    }
    let centers: Vec<(f32, f32, f32)> = lights
        .iter()
        .map(|l| {
            (
                l.corner[0] + 0.5 * (l.edge1[0] + l.edge2[0]),
                l.corner[2] + 0.5 * (l.edge1[2] + l.edge2[2]),
                l.range,
            )
        })
        .collect();
    let mut min = (f32::MAX, f32::MAX);
    let mut max = (f32::MIN, f32::MIN);
    for &(cx, cz, r) in &centers {
        min.0 = min.0.min(cx - r);
        min.1 = min.1.min(cz - r);
        max.0 = max.0.max(cx + r);
        max.1 = max.1.max(cz + r);
    }
    let extent = (max.0 - min.0).max(max.1 - min.1).max(1.0);
    let cell = extent / dim as f32;
    out[0] = f32::to_bits(min.0);
    out[1] = f32::to_bits(min.1);
    out[2] = f32::to_bits(1.0 / cell);
    out[3] = dim as u32;
    for cz in 0..dim {
        for cx in 0..dim {
            let x0 = min.0 + cx as f32 * cell;
            let z0 = min.1 + cz as f32 * cell;
            let offset = out.len() as u32;
            let mut count = 0u32;
            for (i, &(lx, lz, r)) in centers.iter().enumerate() {
                // Distance du centre de lampe à la CASE (AABB XZ).
                let dx = (x0 - lx).max(lx - (x0 + cell)).max(0.0);
                let dz = (z0 - lz).max(lz - (z0 + cell)).max(0.0);
                if dx * dx + dz * dz <= r * r {
                    out.push(i as u32);
                    count += 1;
                }
            }
            let base = 4 + 2 * (cz * dim + cx);
            out[base] = offset;
            out[base + 1] = count;
        }
    }
    assert!(
        out.len() <= LIGHT_GRID_U32S,
        "grille de lampes pleine ({} u32)",
        out.len()
    );
    out
}

/// Plafond d'instances du TLAS : chunks + horizon + forêt (~4000), et
/// la PRAIRIE massive (~5000 bouquets) — de la marge encore.
///
/// (Porté à 65 536 pour la forêt de Gap : jusqu'à ~7 000 arbres posés
/// un par un dans la première coquille. Le matériel en accepte bien
/// plus — c'est notre choix, pas une limite de la carte.)
pub(crate) const MAX_TLAS_INSTANCES: u32 = 65536;
/// Une matrice glam → les 12 flottants (3×4, lignes) d'une instance TLAS.
pub(crate) fn to_rows_4x3(m: &glam::Mat4) -> [f32; 12] {
    let t = m.transpose().to_cols_array();
    t[..12].try_into().unwrap()
}

/// La fabrique de BLAS : buffers de sommets/indices identité + la
/// structure du pilote, prête à construire. Partagée entre la horde
/// (à la création) et les chunks (à chaque changement de résidence).
pub(crate) fn make_blas_raw(
    device: &wgpu::Device,
    label: &str,
    count: usize,
    fast_build: bool,
) -> (
    wgpu::Buffer,
    wgpu::Buffer,
    wgpu::BlasTriangleGeometrySizeDescriptor,
    wgpu::Blas,
) {
    let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: (count * 3 * 12) as u64, // 3 sommets × vec3<f32>
        usage: wgpu::BufferUsages::BLAS_INPUT | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    let identity_indices: Vec<u32> = (0..(count * 3) as u32).collect();
    let index_buffer = wgpu::util::DeviceExt::create_buffer_init(
        device,
        &wgpu::util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(&identity_indices),
            usage: wgpu::BufferUsages::BLAS_INPUT,
        },
    );
    let size = wgpu::BlasTriangleGeometrySizeDescriptor {
        vertex_format: wgpu::VertexFormat::Float32x3,
        vertex_count: (count * 3) as u32,
        index_format: Some(wgpu::IndexFormat::Uint32),
        index_count: Some((count * 3) as u32),
        flags: wgpu::AccelerationStructureGeometryFlags::OPAQUE,
    };
    let blas = device.create_blas(
        &wgpu::CreateBlasDescriptor {
            label: Some(label),
            flags: if fast_build {
                wgpu::AccelerationStructureFlags::PREFER_FAST_BUILD
            } else {
                wgpu::AccelerationStructureFlags::PREFER_FAST_TRACE
            },
            update_mode: wgpu::AccelerationStructureUpdateMode::Build,
        },
        wgpu::BlasGeometrySizeDescriptors::Triangles {
            descriptors: vec![size.clone()],
        },
    );
    (vertex_buffer, index_buffer, size, blas)
}

/// Le GPU d'un chunk résident : sa géométrie porte son propre BLAS,
/// référencé par le TLAS tant que le chunk est dans la résidence.
pub(crate) struct ChunkGpu {
    pub(crate) chunk: std::sync::Arc<crate::world::Chunk>,
    pub(crate) vertex_buffer: wgpu::Buffer,
    pub(crate) index_buffer: wgpu::Buffer,
    pub(crate) size: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub(crate) blas: wgpu::Blas,
    pub(crate) tri_count: usize,
    /// Les GROUPES de terrain : un BLAS par niveau de détail,
    /// préconstruits — la sélection par distance ne fait que choisir
    /// lequel le TLAS pose, chaque frame, sans rien reconstruire.
    pub(crate) terrain: [TerrainLodGpu; 3],
}

/// Un niveau de terrain d'un chunk : son BLAS, prêt. Les triangles
/// vivent dans le Chunk (assemblage des attributs + cuisson oracle).
pub(crate) struct TerrainLodGpu {
    pub(crate) _vertex_buffer: wgpu::Buffer,
    pub(crate) _index_buffer: wgpu::Buffer,
    pub(crate) size: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub(crate) blas: wgpu::Blas,
    pub(crate) tri_count: usize,
}

/// Les MURS : les poses des instances du bâtiment — (x, z, cap), le
/// pied recalé sur le terrain. Plusieurs exemplaires : chacun élit SON
/// niveau de détail par sa propre distance, et la mixité se voit.
pub(crate) fn building_transforms() -> Vec<glam::Mat4> {
    // Monde nu : pas de murs (voir world::props_enabled).
    if !crate::world::props_enabled() {
        return Vec::new();
    }
    [
        (3.0f32, -6.5f32, 0.35f32), // l'historique, face au spawn
        (-16.0, 9.0, 1.2),
        (22.0, 14.0, 2.4),
        (-24.0, -18.0, 4.0),
        (14.0, -30.0, 5.5),
        (38.0, -44.0, 0.9), // sur les pentes : le niveau lointain
    ]
    .into_iter()
    .map(|(x, z, yaw)| {
        // Enfoncés de 45 cm : le pied est posé à la hauteur du PIVOT,
        // et sur une pente le coin aval flottait — un mur ruiné qui
        // mord dans la terre est aussi plus crédible qu'un mur posé.
        let y = -1.45 + crate::world::terrain_height(x, z);
        glam::Mat4::from_translation(Vec3::new(x, y, z)) * glam::Mat4::from_rotation_y(yaw)
    })
    .collect()
}

/// Le budget d'ERREUR D'ÉCRAN du bâtiment, par mètre de distance :
/// l'erreur géométrique tolérée (l'écart orthogonal aux plans
/// d'origine, en mètres) croît linéairement avec l'éloignement. À
/// 1080p / 60° de champ, 1 px sous-tend ~1 mm/m : le facteur tolère
/// ~2 px d'écart — calé à l'œil, comme les paliers qu'il remplace.
const BUILDING_ERR_PER_M: f32 = 0.002;

/// La COUPE d'une instance de bâtiment : quels amas de la hiérarchie
/// cet œil dessine. L'œil est ramené en espace LOCAL de l'instance
/// (pose sans échelle) et chaque amas juge son quotient erreur /
/// distance contre le budget — un mur est fin du côté du joueur et
/// grossier de l'autre, en même temps. Voie matérielle et oracle
/// logiciel appellent la MÊME fonction : la sélection fait partie du
/// contrat qu'ils se doivent.
pub(crate) fn building_selection(
    eye: Vec3,
    m: &glam::Mat4,
    infos: &[crate::mesh::ClusterInfo],
) -> Vec<bool> {
    let eye_local = m.inverse().transform_point3(eye).to_array();
    infos
        .iter()
        .map(|info| crate::mesh::cluster_selected(info, eye_local, BUILDING_ERR_PER_M))
        .collect()
}

/// Le niveau d'un ARBRE, par distance à son pied. Les paliers sont plus
/// larges que ceux des murs : la couronne se lit de loin — en plein
/// jour, l'éclaircissement du décimé se voyait à 90 m, les paliers ont
/// été repoussés (et le niveau 2 densifié) à l'œil.
pub(crate) fn tree_lod_for(eye: Vec3, m: &glam::Mat4) -> usize {
    let p = m.w_axis;
    let d = ((eye.x - p.x).powi(2) + (eye.z - p.z).powi(2)).sqrt();
    if d < 50.0 {
        0
    } else if d < 160.0 {
        1
    } else {
        2
    }
}

/// La FORÊT LOINTAINE : un semis déterministe par cellules de 15 m, de
/// la lisière de la démo jusqu'à ~800 m — la CHARGE qui éprouve les
/// niveaux de détail (posée seulement en résidence pleine, jamais dans
/// les tests). Un MASQUE de bruit à grande échelle dessine des MASSIFS
/// et des clairières — une forêt, pas un verger. Mêmes barrières que
/// les arbres des chunks : ni cimes enneigées, ni à-pics.
pub(crate) fn far_tree_transforms(species: usize) -> Vec<(u32, glam::Mat4)> {
    let mut out = Vec::new();
    if species == 0 {
        return out;
    }
    // Monde nu : pas de forêt lointaine non plus.
    if !crate::world::props_enabled() {
        return out;
    }
    let cell = 15.0f32;
    let n = 54i32; // ±810 m
    for tz in -n..n {
        for tx in -n..n {
            let r_cell = (tx.abs().max(tz.abs()) as f32 + 0.5) * cell;
            if r_cell < 60.0 {
                continue; // la démo sème déjà les siens
            }
            let px = (tx as f32 + crate::world::hashf(tx, tz, 951)) * cell;
            let pz = (tz as f32 + crate::world::hashf(tx, tz, 952)) * cell;
            // Le masque de massifs : au-dessus du seuil le bois est
            // dense (une cellule = un arbre), en dessous rien — les
            // lisières tombent où le bruit passe le seuil.
            if crate::world::fbm(px * 0.008, pz * 0.008, 940, 3) < 0.58 {
                continue;
            }
            let hy = crate::world::terrain_height(px, pz);
            if hy > 20.0 {
                continue;
            }
            let e = 1.2;
            let gx = (crate::world::terrain_height(px + e, pz)
                - crate::world::terrain_height(px - e, pz))
                / (2.0 * e);
            let gz = (crate::world::terrain_height(px, pz + e)
                - crate::world::terrain_height(px, pz - e))
                / (2.0 * e);
            if (gx * gx + gz * gz).sqrt() > 0.5 {
                continue;
            }
            let yaw = crate::world::hashf(tx, tz, 953) * std::f32::consts::TAU;
            let scale = 0.85 + crate::world::hashf(tx, tz, 954) * 0.35;
            let sp = (crate::world::hash(tx, tz, 955) as usize % species) as u32;
            // Enfoncés de 20 cm, comme ceux des chunks : le pied aval
            // ne flotte plus sur les pentes.
            out.push((
                sp,
                glam::Mat4::from_translation(Vec3::new(px, -1.2 + hy, pz))
                    * glam::Mat4::from_rotation_y(yaw)
                    * glam::Mat4::from_scale(Vec3::splat(scale)),
            ));
        }
    }
    log::info!("forêt lointaine : {} arbres", out.len());
    out
}

/// Quel niveau de terrain pour ce chunk, vu de cet œil ? Des paliers
/// nets — le BLAS étant préconstruit, le swap est gratuit ; le petit
/// « pop » à la frontière est couvert par les jupes et la distance.
/// En monde ouvert (`mobile`), l'anneau de chunks au BORD du carré de
/// résidence est FORCÉ en L2 : ses cellules de 2 m vivent sur la même
/// grille et la même bande de relief que la coquille voisine — la
/// couture du carré est exacte au bit près, sans jupe qui travaille.
pub(crate) fn terrain_lod_for(
    key: (i32, i32),
    eye: Vec3,
    square: Option<(i32, i32, i32, i32)>,
) -> usize {
    // Le bord du carré RÉSIDENT — celui qui est à l'écran, pas celui
    // que l'œil élirait : pendant qu'un nouveau carré cuit, l'ancien
    // reste affiché et son anneau L2 doit rester cousu à la coquille.
    if let Some((min_x, max_x, min_z, max_z)) = square {
        if key.0 == min_x || key.0 == max_x || key.1 == min_z || key.1 == max_z {
            return 2;
        }
    }
    let cx = (key.0 as f32 + 0.5) * crate::world::CHUNK_SIZE;
    let cz = (key.1 as f32 + 0.5) * crate::world::CHUNK_SIZE;
    let d = ((eye.x - cx).powi(2) + (eye.z - cz).powi(2)).sqrt();
    if d < 30.0 {
        0
    } else if d < 60.0 {
        1
    } else {
        2
    }
}

/// Une VARIANTE de flore : le maillage LOCAL (attributs du groupé +
/// cuisson des oracles) et son BLAS — construit UNE fois à la création,
/// posé par le TLAS dans chaque chunk résident. C'est l'architecture du
/// personnage étendue au décor : la densité ne coûte plus que des
/// matrices.
pub(crate) struct FloraGpu {
    pub(crate) tris: Vec<Triangle>,
    /// Gardés vivants par symétrie avec ChunkGpu (le BLAS est déjà
    /// construit, ils ne servent plus qu'à d'éventuels rebuilds).
    pub(crate) _vertex_buffer: wgpu::Buffer,
    pub(crate) _index_buffer: wgpu::Buffer,
    pub(crate) size: wgpu::BlasTriangleGeometrySizeDescriptor,
    pub(crate) blas: wgpu::Blas,
    pub(crate) tri_count: usize,
}

/// L'entrée de construction d'un BLAS : le pilote lit sommets + indices
/// identité. Le même triplet partout — horde, chunks, terrain, flore,
/// bâtiment, horizon — donc écrit UNE fois.
pub(crate) fn blas_entry<'a>(
    blas: &'a wgpu::Blas,
    size: &'a wgpu::BlasTriangleGeometrySizeDescriptor,
    vertex_buffer: &'a wgpu::Buffer,
    index_buffer: &'a wgpu::Buffer,
) -> wgpu::BlasBuildEntry<'a> {
    wgpu::BlasBuildEntry {
        blas,
        geometry: wgpu::BlasGeometries::TriangleGeometries(vec![wgpu::BlasTriangleGeometry {
            size,
            vertex_buffer,
            first_vertex: 0,
            vertex_stride: 12,
            index_buffer: Some(index_buffer),
            first_index: Some(0),
            transform_buffer: None,
            transform_buffer_offset: None,
        }]),
    }
}

impl FloraGpu {
    /// Monte un maillage LOCAL : sommets envoyés, BLAS prêt à
    /// construire (la fournée initiale s'en charge). Le moule commun de
    /// la flore, du bâtiment et des tuiles d'horizon.
    pub(crate) fn upload(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        label: &str,
        tris: Vec<Triangle>,
    ) -> Self {
        let tri_count = tris.len();
        let (vertex_buffer, index_buffer, size, blas) =
            make_blas_raw(device, label, tri_count.max(1), false);
        let flat: Vec<[f32; 3]> = tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
        if !flat.is_empty() {
            queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&flat));
        }
        FloraGpu {
            tris,
            _vertex_buffer: vertex_buffer,
            _index_buffer: index_buffer,
            size,
            blas,
            tri_count,
        }
    }

    /// Son entrée de construction, pour la fournée.
    pub(crate) fn build_entry(&self) -> wgpu::BlasBuildEntry<'_> {
        blas_entry(&self.blas, &self.size, &self._vertex_buffer, &self._index_buffer)
    }
}


impl RayTracer {
    /// Fait suivre la résidence des chunks à l'œil. Retourne vrai si
    /// elle a changé — attributs, lampes et instances du TLAS ont alors
    /// été refaits, et l'appelant doit reconstruire la scène de frame.
    ///
    /// En mode asynchrone, la résidence effective est « désirés ∩
    /// prêts » : la frontière ne fige plus la frame, les chunks
    /// manquants se demandent au chargeur et l'assemblage se refait à
    /// chaque livraison. La toute première résidence reste bloquante
    /// même en asynchrone : on n'ouvre pas le viewer sur un monde vide.
    pub(crate) fn update_residency(
        &mut self,
        gpu: &crate::gpu::GpuContext,
        queue: &wgpu::Queue,
        eye: Vec3,
    ) -> bool {
        // Monde ouvert : la tuile de coquille sur laquelle le carré se
        // cale, avec HYSTÉRÉSIS (voir shell_tile_with_hysteresis — sans
        // elle, tourner la caméra près d'une frontière réécrivait tout
        // le statique plusieurs fois par seconde).
        let mut horizon_target = None;
        let desired = if self.resident_radius < 0 {
            let tile = crate::world::shell_tile_with_hysteresis(eye, self.resident_tile);
            self.resident_tile = Some(tile);
            horizon_target = Some(tile);
            crate::world::World::resident_square_of_tile(tile)
        } else {
            crate::world::World::resident_around_radius(eye, self.resident_radius)
        };
        self.loader.drain();
        // Monde ouvert : la mémoïse des chunks cuits ne grandit pas
        // sans borne pendant les promenades.
        if self.resident_radius < 0 {
            self.loader.evict_far(eye, 260.0);
        }
        let blocking = !self.async_chunks || self.chunks_gpu.is_empty();
        if blocking {
            self.loader.get_now_all(&desired);
        } else {
            for &key in &desired {
                self.loader.request(key);
            }
        }
        let ready: Vec<(i32, i32)> = desired
            .iter()
            .copied()
            .filter(|&k| self.loader.get(k).is_some())
            .collect();
        // L'HORIZON MOBILE (Gap) : calé sur la même tuile que le carré,
        // calculé en arrière-plan — et échangé AVEC lui, jamais seul :
        // la première coquille doit entourer le carré affiché.
        let horizon_ok = match horizon_target {
            Some(tile) if super::horizon::mobile() && tile != self.horizon_tile => {
                if self.horizon_job.as_ref().is_some_and(|j| j.tile != tile) {
                    self.horizon_job = None; // visé une tuile qu'on a quittée
                }
                if self.horizon_job.is_none() {
                    self.horizon_job = Some(super::horizon::HorizonJob::spawn(
                        tile,
                        &self.far_keys,
                        self.horizon_ground,
                        self.forest.clone(),
                    ));
                }
                self.horizon_job.as_mut().unwrap().ready(blocking)
            }
            _ => true,
        };
        if ready == self.resident && horizon_ok && self.horizon_job.is_none() {
            return false;
        }
        if !horizon_ok && !self.resident.is_empty() {
            return false;
        }
        // On n'échange JAMAIS un carré incomplet : chaque échange refait
        // l'assemblage statique en entier (~170 Mo ×2 pages vers le GPU)
        // — le faire à chaque chunk livré était les « lenteurs par
        // à-coup » d'Anthony (2026-08-23). Et l'éclipse des tuiles
        // d'horizon (rect englobant des prêts) supposait le carré plein :
        // sur un carré troué, elle retirait la coquille au-dessus de
        // chunks pas encore livrés — des TROUS transitoires. On garde
        // donc l'ancien carré à l'écran jusqu'à ce que le nouveau soit
        // entier : un seul échange, jamais de vide.
        if ready.len() < desired.len() && !self.resident.is_empty() {
            return false;
        }

        let swap_start = std::time::Instant::now();
        if let Some(job) = self.horizon_job.take_if(|j| j.built.is_some()) {
            self.install_horizon(gpu, queue, job);
        }
        // Les chunks partis rendent leur GPU (BLAS compris) ; les
        // livrés construisent le leur.
        self.chunks_gpu.retain(|k, _| desired.contains(k));
        let mut fresh: Vec<(i32, i32)> = Vec::new();
        for &key in &ready {
            if self.chunks_gpu.contains_key(&key) {
                continue;
            }
            let chunk = self.loader.get(key).expect("chunk prêt").clone();
            let tri_count = chunk.triangle_count();
            let (vertex_buffer, index_buffer, size, blas) =
                make_blas_raw(&gpu.device, "BLAS chunk", tri_count.max(1), false);
            // Les positions seules comptent pour le BLAS : l'index de
            // lampe des attributs sera global, celui-ci est indifférent.
            let geo = chunk.geometry(0);
            let flat: Vec<[f32; 3]> =
                geo.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
            if !flat.is_empty() {
                queue.write_buffer(&vertex_buffer, 0, bytemuck::cast_slice(&flat));
            }
            // Les trois niveaux de terrain : un BLAS chacun, montés ici,
            // construits avec la fournée.
            let terrain = std::array::from_fn(|l| {
                let tris = &chunk.terrain_lods[l];
                let (vb, ib, size, blas) = make_blas_raw(
                    &gpu.device,
                    "BLAS terrain",
                    tris.len().max(1),
                    false,
                );
                let flat: Vec<[f32; 3]> =
                    tris.iter().flat_map(|t| [t.v0, t.v1, t.v2]).collect();
                if !flat.is_empty() {
                    queue.write_buffer(&vb, 0, bytemuck::cast_slice(&flat));
                }
                TerrainLodGpu {
                    _vertex_buffer: vb,
                    _index_buffer: ib,
                    size,
                    blas,
                    tri_count: tris.len(),
                }
            });
            self.chunks_gpu.insert(
                key,
                ChunkGpu {
                    chunk,
                    vertex_buffer,
                    index_buffer,
                    size,
                    blas,
                    tri_count,
                    terrain,
                },
            );
            fresh.push(key);
        }
        if !fresh.is_empty() {
            let mut encoder =
                gpu.device
                    .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                        label: Some("construction BLAS chunks"),
                    });
            let entries: Vec<wgpu::BlasBuildEntry> = fresh
                .iter()
                .flat_map(|k| {
                    let c = &self.chunks_gpu[k];
                    std::iter::once(blas_entry(
                        &c.blas,
                        &c.size,
                        &c.vertex_buffer,
                        &c.index_buffer,
                    ))
                    .chain(c.terrain.iter().map(|t| {
                        blas_entry(&t.blas, &t.size, &t._vertex_buffer, &t._index_buffer)
                    }))
                })
                .collect();
            encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
            queue.submit([encoder.finish()]);
        }

        // L'assemblage : les attributs des chunks bout à bout, les
        // lampes renumérotées GLOBALEMENT au passage (le triangle de
        // lampe porte l'index de SA lampe dans le buffer résident).
        self.static_region.clear();
        self.chunk_regions.clear();
        let mut lights: Vec<QuadLight> = Vec::new();
        let mut bases: Vec<(usize, (i32, i32))> = Vec::new();
        for &key in &ready {
            let slot = &self.chunks_gpu[&key];
            bases.push((self.static_region.len(), key));
            let light_base = lights.len();
            let props_start = self.static_region.len();
            self.static_region.extend(slot.chunk.geometry(light_base));
            let props_end = self.static_region.len();
            // Les trois niveaux de terrain, bout à bout : le TLAS ne
            // posera qu'UN des trois, mais leurs attributs vivent tous
            // dans le groupé (le swap de niveau est alors gratuit).
            let lod_ranges = std::array::from_fn(|l| {
                let start = self.static_region.len();
                self.static_region.extend_from_slice(&slot.chunk.terrain_lods[l]);
                start..self.static_region.len()
            });
            self.chunk_regions.push((key, props_start..props_end, lod_ranges));
            lights.extend_from_slice(&slot.chunk.lights);
        }
        // L'HORIZON — en résidence PLEINE seulement (les tests, à
        // résidence réduite, ne le voient jamais : le brute force paie
        // chaque triangle par rayon). Ses attributs suivent les chunks.
        self.far_bases.clear();
        if self.resident_radius < 0 {
            for t in &self.far_terrain {
                self.far_bases.push(self.static_region.len());
                self.static_region.extend_from_slice(&t.tris);
            }
        }
        // Les ARBRES à poser : ceux des chunks prêts, plus la forêt
        // lointaine en résidence pleine. La liste ne change qu'ici —
        // le NIVEAU de chacun, lui, se re-choisit chaque frame.
        self.tree_instances.clear();
        for &key in &ready {
            self.tree_instances
                .extend_from_slice(&self.chunks_gpu[&key].chunk.trees);
        }
        if self.resident_radius < 0 {
            self.tree_instances.extend_from_slice(&self.far_trees);
        }
        // Les LAMPES de la scène invitée, à la suite des lanternes —
        // en résidence pleine seulement, comme sa géométrie. Aucun
        // triangle émissif ne leur correspond (les ampoules brillent
        // par leur GLOW de matériau) : un rayon BRDF ne peut pas les
        // toucher, le MIS des lampes ne les concerne donc jamais.
        if self.resident_radius < 0 && self.scene_slot.is_some() {
            let m = self.scene_instance;
            let rot = glam::Mat3::from_mat4(m);
            lights.extend(self.scene_lights.iter().map(|l| {
                QuadLight::new(
                    m.transform_point3(Vec3::from(l.corner)),
                    rot * Vec3::from(l.edge1),
                    rot * Vec3::from(l.edge2),
                    l.emission,
                )
            }));
        }
        assert!(
            lights.len() <= LIGHT_CAPACITY,
            "trop de lampes résidentes ({})",
            lights.len()
        );
        if !lights.is_empty() {
            queue.write_buffer(&self.light_buffer, 0, bytemuck::cast_slice(&lights));
        }
        self.light_count = lights.len() as u32;
        queue.write_buffer(
            &self.light_grid_buffer,
            0,
            bytemuck::cast_slice(&light_grid(&lights)),
        );

        // Le TLAS : les chunks à l'identité, puis la FLORE instanciée,
        // puis la horde. custom_data encode (base d'attributs << 1) |
        // local : plus d'offsets câblés dans le shader, chaque instance
        // porte le sien.
        let species_total: usize = self.slots.iter().map(|s| s.tri_count).sum();
        let mut flora_bases = Vec::with_capacity(self.flora_slots.len());
        let mut fb = self.static_region.len() + species_total;
        for f in &self.flora_slots {
            flora_bases.push(fb);
            fb += f.tri_count;
        }
        let tlas = &mut self.tlas;
        let chunks_gpu = &self.chunks_gpu;
        let flora_slots = &self.flora_slots;
        let far_slots = &self.far_terrain;
        let far_bases = &self.far_bases;
        let identity = to_rows_4x3(&glam::Mat4::IDENTITY);
        let mut idx = 0usize;
        for (base, key) in &bases {
            let slot = &chunks_gpu[key];
            if slot.tri_count == 0 {
                continue;
            }
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &slot.blas,
                identity,
                (*base as u32) << 1,
                0xFF,
            ));
            idx += 1;
        }
        self.tlas_chunk_slots = idx;
        // La flore : une instance TLAS par bouquet — le bit « local »
        // levé, le shader applique object_to_world aux normales et aux
        // positions d'hier, exactement comme pour le personnage.
        for (_, key) in &bases {
            for (var, m) in &chunks_gpu[key].chunk.flora {
                let f = &flora_slots[*var as usize];
                if f.tri_count == 0 || idx >= MAX_TLAS_INSTANCES as usize - 8 {
                    // Marge pour la horde : mieux vaut des bouquets en
                    // moins qu'un dépassement du TLAS.
                    continue;
                }
                tlas[idx] = Some(wgpu::TlasInstance::new(
                    &f.blas,
                    to_rows_4x3(m),
                    ((flora_bases[*var as usize] as u32) << 1) | 1,
                    0xFF,
                ));
                idx += 1;
            }
        }
        // L'horizon : reposé à chaque recentrage — les tuiles que le
        // carré de résidence mobile recouvre ENTIÈREMENT s'éclipsent
        // (le sol fin des chunks les remplace, aligné au bit près sur
        // leurs voisines). far_bases est vide en résidence réduite —
        // le zip ne produit alors rien.
        let (mut rx0, mut rz0) = (f32::MAX, f32::MAX);
        let (mut rx1, mut rz1) = (f32::MIN, f32::MIN);
        for &(cx, cz) in &ready {
            rx0 = rx0.min(cx as f32 * crate::world::CHUNK_SIZE);
            rz0 = rz0.min(cz as f32 * crate::world::CHUNK_SIZE);
            rx1 = rx1.max((cx + 1) as f32 * crate::world::CHUNK_SIZE);
            rz1 = rz1.max((cz + 1) as f32 * crate::world::CHUNK_SIZE);
        }
        for ((t, base), &(tx0, tz0, tsize)) in
            far_slots.iter().zip(far_bases.iter()).zip(self.far_bounds.iter())
        {
            let covered = tx0 >= rx0 - 0.1
                && tz0 >= rz0 - 0.1
                && tx0 + tsize <= rx1 + 0.1
                && tz0 + tsize <= rz1 + 0.1;
            if covered || t.tri_count == 0 || idx >= MAX_TLAS_INSTANCES as usize - 8 {
                continue;
            }
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &t.blas,
                identity,
                (*base as u32) << 1,
                0xFF,
            ));
            idx += 1;
        }
        // La SCÈNE INVITÉE (le Bistro), en résidence pleine : une seule
        // instance locale — ses attributs ferment le groupé, après les
        // arbres (l'ordre d'upload de render.rs, au triangle près).
        if self.resident_radius < 0 {
            if let Some(sc) = &self.scene_slot {
                let building_total: usize =
                    self.building_slots.iter().map(|f| f.tri_count).sum();
                let tree_total: usize = self.tree_slots.iter().map(|f| f.tri_count).sum();
                let base = fb + building_total + tree_total;
                if sc.tri_count > 0 && idx < MAX_TLAS_INSTANCES as usize - 8 {
                    tlas[idx] = Some(wgpu::TlasInstance::new(
                        &sc.blas,
                        to_rows_4x3(&self.scene_instance),
                        ((base as u32) << 1) | 1,
                        0xFF,
                    ));
                    idx += 1;
                }
            }
        }
        self.tlas_flora_end = idx;
        // Le carré résident AVANT le rafraîchissement : l'anneau L2 du
        // bord se juge sur ce qui est réellement affiché.
        self.resident = ready;
        self.refresh_tlas_instances(eye);
        // Ce que l'échange a coûté. Un ÉCHANGE EST CHER (tout
        // l'assemblage repart vers le GPU) : le chiffrer dans les logs
        // évite d'avoir à le supposer quand quelqu'un signale des
        // à-coups — c'est comme ça que l'hystérésis de la tuile a été
        // trouvée.
        log::info!(
            "carré résident échangé : {} chunks, {} triangles statiques, {:.0} ms",
            self.resident.len(),
            self.static_region.len(),
            swap_start.elapsed().as_secs_f32() * 1000.0
        );
        true
    }

    /// Pose la disposition d'horizon calculée : les tuiles déjà là se
    /// gardent (BLAS compris), les nouvelles montent et se construisent.
    fn install_horizon(
        &mut self,
        gpu: &crate::gpu::GpuContext,
        queue: &wgpu::Queue,
        job: super::horizon::HorizonJob,
    ) {
        let result = job.built.expect("recentrage fini");
        // Les arbres PROCHES de la nouvelle première coquille : ils
        // prennent la place de la « forêt lointaine » des mondes bornés
        // (ajoutée aux arbres des chunks à l'assemblage qui suit).
        if self.forest.is_some() {
            self.far_trees = result.near_trees;
        }
        let mut built: std::collections::HashMap<super::horizon::HorizonKey, Vec<Triangle>> =
            result.tiles.into_iter().collect();
        let mut old: std::collections::HashMap<super::horizon::HorizonKey, FloraGpu> = self
            .far_keys
            .drain(..)
            .zip(self.far_terrain.drain(..))
            .collect();
        self.far_bounds.clear();
        let mut fresh = Vec::new();
        for spec in &job.specs {
            let tile = match old.remove(&spec.key) {
                Some(t) => t,
                None => {
                    let tris = built
                        .remove(&spec.key)
                        .unwrap_or_else(|| {
                            super::horizon::build_tile(spec, self.horizon_ground, self.forest.as_deref())
                        });
                    fresh.push(self.far_terrain.len());
                    FloraGpu::upload(&gpu.device, queue, "BLAS horizon", tris)
                }
            };
            self.far_terrain.push(tile);
            self.far_keys.push(spec.key);
            self.far_bounds.push((spec.origin.x, spec.origin.z, spec.size));
        }
        if !fresh.is_empty() {
            let mut encoder = gpu.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("construction BLAS horizon"),
            });
            let entries: Vec<wgpu::BlasBuildEntry> =
                fresh.iter().map(|&i| self.far_terrain[i].build_entry()).collect();
            encoder.build_acceleration_structures(entries.iter(), std::iter::empty());
            queue.submit([encoder.finish()]);
        }
        self.horizon_tile = job.tile;
    }

    /// Les bornes (chunks inclus) du carré résident AFFICHÉ — None hors
    /// monde ouvert. C'est sur CE rect que l'anneau du bord reste en L2,
    /// cousu à la coquille : pas sur la tuile de l'œil, qui peut avoir
    /// changé pendant que le nouveau carré cuit encore.
    pub(crate) fn resident_square(&self) -> Option<(i32, i32, i32, i32)> {
        if self.resident_radius >= 0 || self.resident.is_empty() {
            return None;
        }
        let (mut min_x, mut max_x) = (i32::MAX, i32::MIN);
        let (mut min_z, mut max_z) = (i32::MAX, i32::MIN);
        for &(x, z) in &self.resident {
            min_x = min_x.min(x);
            max_x = max_x.max(x);
            min_z = min_z.min(z);
            max_z = max_z.max(z);
        }
        Some((min_x, max_x, min_z, max_z))
    }

    /// (Ré)écrit les instances par-FRAME du TLAS, après [chunks |
    /// flore] : le TERRAIN (le niveau de détail choisi par distance —
    /// les groupes de maillage v1) puis les PERSONNAGES. À chaque frame
    /// en voie matérielle.
    pub(crate) fn refresh_tlas_instances(&mut self, eye: Vec3) {
        let mut species_base = self.static_region.len();
        let species_bases: Vec<usize> = self
            .slots
            .iter()
            .map(|s| {
                let b = species_base;
                species_base += s.tri_count;
                b
            })
            .collect();
        let flora_total: usize = self.flora_slots.iter().map(|f| f.tri_count).sum();
        let chunk_regions = &self.chunk_regions;
        let chunks_gpu = &self.chunks_gpu;
        let square = self.resident_square();
        let building_slots = &self.building_slots;
        let tree_slots = &self.tree_slots;
        let tlas = &mut self.tlas;
        let mut idx = self.tlas_flora_end;
        // Le BÂTIMENT : une instance TLAS par AMAS retenu — la coupe
        // par œil de la hiérarchie, et chaque mur a la sienne.
        if !building_slots.is_empty() {
            for m in &self.building_instances {
                let selected = building_selection(eye, m, &self.building_infos);
                // `species_base` a fini sa course à static + espèces :
                // la région du bâtiment commence après la flore.
                let mut base = species_base + flora_total;
                for (t, keep) in building_slots.iter().zip(&selected) {
                    if *keep && t.tri_count > 0 && idx < MAX_TLAS_INSTANCES as usize - 4 {
                        tlas[idx] = Some(wgpu::TlasInstance::new(
                            &t.blas,
                            to_rows_4x3(m),
                            ((base as u32) << 1) | 1,
                            0xFF,
                        ));
                        idx += 1;
                    }
                    base += t.tri_count;
                }
            }
        }
        // Les ARBRES : chunks + forêt lointaine, chacun élit son niveau
        // par distance — la charge lointaine ne paie que le décimé.
        let building_total: usize = building_slots.iter().map(|f| f.tri_count).sum();
        if !tree_slots.is_empty() {
            for (sp, m) in &self.tree_instances {
                // Les emplacements sont rangés à plat : espèce × niveaux
                // + niveau (voir scene::TREE_LODS).
                let slot = (*sp as usize * TREE_LODS + tree_lod_for(eye, m))
                    .min(tree_slots.len() - 1);
                let mut base = species_base + flora_total + building_total;
                for f in tree_slots.iter().take(slot) {
                    base += f.tri_count;
                }
                let t = &tree_slots[slot];
                if t.tri_count > 0 && idx < MAX_TLAS_INSTANCES as usize - 4 {
                    tlas[idx] = Some(wgpu::TlasInstance::new(
                        &t.blas,
                        to_rows_4x3(m),
                        ((base as u32) << 1) | 1,
                        0xFF,
                    ));
                    idx += 1;
                }
            }
        }
        // Le terrain : UN niveau par chunk, celui que la distance élit.
        // Le swap est gratuit (BLAS préconstruits, attributs déjà
        // montés) — c'est toute l'architecture : choisir, pas refaire.
        let identity = to_rows_4x3(&glam::Mat4::IDENTITY);
        for (key, _props, lods) in chunk_regions {
            let Some(cg) = chunks_gpu.get(key) else {
                continue;
            };
            let lod = terrain_lod_for(*key, eye, square);
            let t = &cg.terrain[lod];
            if t.tri_count == 0 || idx >= MAX_TLAS_INSTANCES as usize - 8 {
                continue;
            }
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &t.blas,
                identity,
                (lods[lod].start as u32) << 1,
                0xFF,
            ));
            idx += 1;
        }
        for (slot_index, m) in &self.instances {
            tlas[idx] = Some(wgpu::TlasInstance::new(
                &self.slots[*slot_index as usize].blas,
                to_rows_4x3(m),
                ((species_bases[*slot_index as usize] as u32) << 1) | 1,
                0xFF,
            ));
            idx += 1;
        }
        for i in idx..MAX_TLAS_INSTANCES as usize {
            tlas[i] = None;
        }
    }
}
