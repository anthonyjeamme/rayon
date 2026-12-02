//! Les CHRONOS GPU par passe — l'instrument du « pourquoi 42 fps ».

use super::*;

/// Les CHRONOS GPU par passe — l'instrument du « pourquoi 42 fps ».
/// Huit paires de timestamps (début/fin) : duplication ReSTIR,
/// résolution du cache, megakernel, étage spatial, DLSS, construction
/// des BLAS de la horde, construction du TLAS, blit. Résolues dans
/// un buffer chaque frame, lues à la demande (bloquant — parcimonie).
/// Absent si la carte n'offre pas TIMESTAMP_QUERY.
pub(crate) struct GpuTimer {
    pub(crate) query_set: wgpu::QuerySet,
    /// La destination de resolve_query_set : une paire par tranche de
    /// 256 octets (l'alignement qu'exige l'API).
    pub(crate) resolve: wgpu::Buffer,
    pub(crate) staging: wgpu::Buffer,
    /// Nanosecondes par tick d'horloge GPU.
    pub(crate) period_ns: f32,
    /// Les paires réellement écrites à la dernière frame (les passes
    /// conditionnelles ne le sont pas toujours) — bitmask.
    pub(crate) written: u32,
    /// Le device sait-il timestamper HORS passe ? (l'encadrement DLSS)
    pub(crate) inside_encoders: bool,
    /// Dernières mesures, en millisecondes, dans l'ordre de PASS_NAMES.
    pub(crate) ms: [f32; PASS_COUNT],
}

/// Le nombre de passes chronométrées sur le GPU.
pub const PASS_COUNT: usize = 8;

/// Les noms des passes chronométrées, dans l'ordre des paires.
pub const PASS_NAMES: [&str; PASS_COUNT] =
    ["dedup", "cache", "noyau", "spatial", "dlss", "blas", "tlas", "blit"];

/// Les paires des constructions BLAS et TLAS, et du blit.
pub(crate) const PAIR_BLAS: u32 = 5;
pub(crate) const PAIR_TLAS: u32 = 6;
pub(crate) const PAIR_BLIT: u32 = 7;

/// Le nombre de tranches du temps CPU de `render`.
pub const CPU_COUNT: usize = 6;

/// Les tranches du temps CPU de `render`, dans l'ordre de
/// [`RayTracer::cpu_timings`] : résidence des chunks, skinning,
/// assemblage de la scène (poses d'hier, instances du TLAS), envois de
/// buffers au GPU, encodage et soumission des BLAS/TLAS, encodage et
/// soumission des passes (uniforms, DLSS compris).
pub const CPU_NAMES: [&str; CPU_COUNT] =
    ["résidence", "skinning", "assemblage", "envois", "blas/tlas", "passes"];

impl RayTracer {
    /// Lit les chronos GPU par passe de la DERNIÈRE frame soumise, en
    /// millisecondes, dans l'ordre de [`PASS_NAMES`]. BLOQUE jusqu'à ce
    /// que le GPU termine — un point de synchronisation complet, à
    /// appeler à cadence lente (le viewer : 2 fois par seconde).
    pub fn read_pass_timings(&mut self, device: &wgpu::Device) -> Option<[f32; PASS_COUNT]> {
        let t = self.timer.as_mut()?;
        let slice = t.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::wait_indefinitely()).ok()?;
        {
            let data = slice.get_mapped_range().ok()?;
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            for p in 0..PASS_COUNT {
                t.ms[p] = if t.written & (1 << p) != 0 {
                    let i = p * 32; // 256 octets par paire = 32 u64
                    ticks[i + 1].saturating_sub(ticks[i]) as f32 * t.period_ns / 1.0e6
                } else {
                    0.0
                };
            }
        }
        t.staging.unmap();
        Some(t.ms)
    }

    /// Le temps CPU de la DERNIÈRE frame passé dans `render`, en
    /// millisecondes, dans l'ordre de [`CPU_NAMES`].
    pub fn cpu_timings(&self) -> [f32; CPU_COUNT] {
        self.cpu_ms
    }
}

impl GpuTimer {
    /// Les chronos par passe, si la carte les offre. 8 paires ; le
    /// buffer de résolution loge chaque paire à un multiple de 256
    /// octets (l'alignement qu'exige resolve_query_set).
    pub(crate) fn new(device: &wgpu::Device, queue: &wgpu::Queue) -> Option<Self> {
        device
            .features()
            .contains(wgpu::Features::TIMESTAMP_QUERY)
            .then(|| GpuTimer {
                query_set: device.create_query_set(&wgpu::QuerySetDescriptor {
                    label: Some("chronos par passe"),
                    ty: wgpu::QueryType::Timestamp,
                    count: 2 * PASS_COUNT as u32,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("chronos — résolution"),
                    size: PASS_COUNT as u64 * 256,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                staging: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("chronos — lecture"),
                    size: PASS_COUNT as u64 * 256,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
                written: 0,
                inside_encoders: device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
                ms: [0.0; PASS_COUNT],
            })
    }
}
