//! Les CHRONOS GPU par passe — l'instrument du « pourquoi 42 fps ».

use super::*;

/// Les CHRONOS GPU par passe — l'instrument du « pourquoi 42 fps ».
/// Cinq paires de timestamps (début/fin) : duplication ReSTIR,
/// résolution du cache, megakernel, étage spatial, DLSS. Résolues dans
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
    pub(crate) ms: [f32; 5],
}

/// Les noms des passes chronométrées, dans l'ordre des paires.
pub const PASS_NAMES: [&str; 5] = ["dedup", "cache", "noyau", "spatial", "dlss"];

impl RayTracer {
    /// Lit les chronos GPU par passe de la DERNIÈRE frame soumise, en
    /// millisecondes, dans l'ordre de [`PASS_NAMES`]. BLOQUE jusqu'à ce
    /// que le GPU termine — un point de synchronisation complet, à
    /// appeler à cadence lente (le viewer : 2 fois par seconde).
    pub fn read_pass_timings(&mut self, device: &wgpu::Device) -> Option<[f32; 5]> {
        let t = self.timer.as_mut()?;
        let slice = t.staging.slice(..);
        slice.map_async(wgpu::MapMode::Read, |_| {});
        device.poll(wgpu::PollType::Wait).ok()?;
        {
            let data = slice.get_mapped_range();
            let ticks: &[u64] = bytemuck::cast_slice(&data);
            for p in 0..5 {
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
}

impl GpuTimer {
    /// Les chronos par passe, si la carte les offre. 5 paires ; le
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
                    count: 10,
                }),
                resolve: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("chronos — résolution"),
                    size: 4 * 256 + 16,
                    usage: wgpu::BufferUsages::QUERY_RESOLVE | wgpu::BufferUsages::COPY_SRC,
                    mapped_at_creation: false,
                }),
                staging: device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("chronos — lecture"),
                    size: 4 * 256 + 16,
                    usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
                    mapped_at_creation: false,
                }),
                period_ns: queue.get_timestamp_period(),
                written: 0,
                inside_encoders: device
                    .features()
                    .contains(wgpu::Features::TIMESTAMP_QUERY_INSIDE_ENCODERS),
                ms: [0.0; 5],
            })
    }
}
