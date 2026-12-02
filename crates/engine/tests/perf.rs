//! Le BANC du moteur, côté tests : le coût d'une image dans le monde que
//! le viewer ouvre (Gap), sans passer par l'exécutable du viewer — donc
//! lançable pendant que le viewer tourne.
//!
//! Mêmes réglages que la fenêtre : ReSTIR temporel et spatial, cache de
//! radiance, DLSS Ray Reconstruction en profil Performance, 2560×1417.
//! La vue du viewer à l'apparition.
//!
//! Tout se mesure en A/B ALTERNÉ : la base et une variante (un bit de
//! `RayTracer::probe`) se relaient plusieurs fois dans le même processus.
//! C'est la seule mesure qui tienne quand autre chose occupe la carte
//! graphique — les chiffres absolus bougent, l'écart reste.
//!
//! `cargo test -p engine --test perf -- --ignored dump_perf --nocapture`
//! `RAYON_PERF_PROBES=16384,32768` choisit les variantes (bits de sonde).
//! `RAYON_PERF_WORLD=terrain` change de monde (défaut : gap).

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::raytracer::{DlssMode, RayTracer, PASS_COUNT, PASS_NAMES};
use glam::Vec3;

const W: u32 = 2560;
const H: u32 = 1417;
const WARMUP: u32 = 24;
const FRAMES: u32 = 48;
const ROUNDS: usize = 3;
/// Les variantes mesurées quand RAYON_PERF_PROBES n'est pas posée : les
/// anciens comportements que la passe en cours remplace.
const DEFAULT_PROBES: [u32; 1] = [16384];

/// Ce qu'une série de frames a mesuré : ms par image de bout en bout, et
/// le temps GPU par passe.
struct Mesure {
    frame_ms: f64,
    gpu: [f64; PASS_COUNT],
}

fn measure(
    gpu: &GpuContext,
    rt: &mut RayTracer,
    view: &wgpu::TextureView,
    camera: &Camera,
    clock: &mut u32,
) -> Mesure {
    let mut frame = |rt: &mut RayTracer| {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Le temps avance : skinning et BLAS/TLAS à chaque image.
        rt.render(gpu, &mut encoder, view, camera, *clock as f32 / 60.0, false);
        *clock += 1;
        gpu.queue.submit([encoder.finish()]);
    };
    for _ in 0..WARMUP {
        frame(rt);
    }
    gpu.device.poll(wgpu::PollType::Wait).unwrap();
    let start = std::time::Instant::now();
    for _ in 0..FRAMES {
        frame(rt);
    }
    gpu.device.poll(wgpu::PollType::Wait).unwrap();
    let frame_ms = start.elapsed().as_secs_f64() * 1000.0 / FRAMES as f64;
    // Le détail GPU : une lecture bloquante par image, dans une boucle à
    // part qui ne fausse pas le débit.
    let mut sum = [0.0f64; PASS_COUNT];
    let mut n = 0u32;
    for _ in 0..FRAMES / 2 {
        frame(rt);
        if let Some(t) = rt.read_pass_timings(&gpu.device) {
            for p in 0..PASS_COUNT {
                sum[p] += t[p] as f64;
            }
            n += 1;
        }
    }
    Mesure {
        frame_ms,
        gpu: sum.map(|s| s / n.max(1) as f64),
    }
}

#[test]
#[ignore]
fn dump_perf() {
    let world = std::env::var("RAYON_PERF_WORLD").unwrap_or_else(|_| "gap".into());
    std::env::set_var("RAYON_WORLD", &world);
    // Sans validation Vulkan : le chiffre d'un build livré.
    std::env::set_var("WGPU_VALIDATION", "0");
    std::env::set_var("WGPU_DEBUG", "0");
    let probes: Vec<u32> = std::env::var("RAYON_PERF_PROBES")
        .ok()
        .map(|s| s.split(',').filter_map(|p| p.trim().parse().ok()).collect())
        .unwrap_or_else(|| DEFAULT_PROBES.to_vec());

    let gpu = pollster::block_on(GpuContext::new(true)).expect("connexion GPU");
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cible perf"),
        size: wgpu::Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut rt = RayTracer::new(&gpu.device, &gpu.queue, format, W, H);
    rt.restir_temporal = true;
    rt.restir_spatial = true;
    rt.radiance_cache = true;
    let got = rt.set_dlss_mode(
        &gpu.device,
        &gpu.queue,
        gpu.dlss.as_ref(),
        DlssMode::RayReconstruction,
    );
    let (rw, rh) = rt.render_resolution();
    eprintln!("PERF monde {world}, {W}x{H}, DLSS {got:?}, rendu interne {rw}x{rh}");

    // La caméra du viewer à l'apparition : l'orbite par défaut, posée sur
    // le sol du monde.
    let spawn = Vec3::from(engine::raytracer::character_spawn());
    let ground = -1.0 + engine::world::terrain_height_render(spawn.x, spawn.z);
    let base = Vec3::new(spawn.x, ground + 1.0, spawn.z);
    let orbit = Camera::default_orbit();
    let views = [("devant", 1.0f32)];
    let mut clock = 0u32;
    for (name, sign) in views {
        let camera = Camera {
            eye: base + Vec3::new(orbit.eye.x, orbit.eye.y, orbit.eye.z * sign),
            target: base + orbit.target,
            ..orbit
        };
        rt.probe = 0;
        let m = measure(&gpu, &mut rt, &view, &camera, &mut clock);
        eprintln!(
            "PERF vue {name} : {:.2} ms/image ({:.1} fps)",
            m.frame_ms,
            1000.0 / m.frame_ms
        );
        let line: Vec<String> = PASS_NAMES
            .iter()
            .zip(m.gpu)
            .map(|(n, ms)| format!("{n} {ms:.2}"))
            .collect();
        eprintln!("PERF   GPU (ms) : {}", line.join(" · "));
        // Les variantes : (nom, réglage posé, réglage rétabli). Chacune
        // alterne avec la base ; l'écart du noyau dit ce que l'étage coûte.
        let mut variants: Vec<(String, Knob, u32)> = Vec::new();
        if std::env::var("RAYON_PERF_FULL").is_ok() {
            variants.extend(full_breakdown());
        }
        for &bits in &probes {
            variants.push((format!("sonde {bits}"), |_, _| {}, bits));
        }
        for (label, knob, bits) in &variants {
            let mut sums = [[0.0f64; 2]; 2];
            for _ in 0..ROUNDS {
                for (side, on) in [false, true].into_iter().enumerate() {
                    knob(&mut rt, on);
                    rt.probe = if on { *bits } else { 0 };
                    let m = measure(&gpu, &mut rt, &view, &camera, &mut clock);
                    sums[side][0] += m.frame_ms;
                    sums[side][1] += m.gpu[2];
                }
            }
            knob(&mut rt, false);
            rt.probe = 0;
            let n = ROUNDS as f64;
            eprintln!(
                "PERF   {label:<32} : base {:.2} ms (noyau {:.2}) — variante {:.2} ms (noyau {:.2}, {:+.2})",
                sums[0][0] / n,
                sums[0][1] / n,
                sums[1][0] / n,
                sums[1][1] / n,
                (sums[1][1] - sums[0][1]) / n
            );
        }
    }
}

/// Un réglage du moteur posé (true) ou rétabli (false).
type Knob = fn(&mut RayTracer, bool);

/// La décomposition du noyau, étage par étage (`RAYON_PERF_FULL=1` ; elle
/// dure plus de cinq minutes).
fn full_breakdown() -> Vec<(String, Knob, u32)> {
    vec![
            ("1 rebond au lieu de 8".into(), |r, on| r.max_bounces = if on { 1 } else { 8 }, 0),
            ("2 rebonds au lieu de 8".into(), |r, on| r.max_bounces = if on { 2 } else { 8 }, 0),
            ("sans cache de radiance".into(), |r, on| r.radiance_cache = !on, 0),
            ("sans ReSTIR".into(), |r, on| r.restir_temporal = !on, 0),
            ("sans soleil".into(), |r, on| r.sun_enabled = !on, 0),
            // Une vue de diagnostic : le rayon caméra, la résolution de
            // l'impact et les guides, sans aucun chemin de lumière.
            (
                "rayon caméra seul (vue albédo)".into(),
                |r, on| {
                    r.debug_view = if on {
                        engine::raytracer::DebugView::Albedo
                    } else {
                        engine::raytracer::DebugView::Off
                    }
                },
                0,
            ),
        ("sonde 2 : arrêt après le rayon de rebond".into(), |_, _| {}, 2),
        ("sonde 16 : arrêt avant le cache".into(), |_, _| {}, 16),
        ("sonde 32 : cache toujours mûr".into(), |_, _| {}, 32),
    ]
}
