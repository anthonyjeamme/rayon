//! Banc de mesure : le coût réel d'une frame du path tracer, hors écran.
//!
//! `cargo run --release -p viewer -- --bench 2560x1417 [--dlss off|sr|rr]`
//!
//! Rend un lot de frames comme le ferait la fenêtre (temps qui avance,
//! donc skinning + rebuild BLAS/TLAS + upload à chaque frame), avec les
//! MÊMES réglages que la fenêtre : ReSTIR temporel et spatial, cache de
//! radiance, DLSS Ray Reconstruction si la machine l'offre. Trois chiffres :
//! - le débit réel (ms/frame de bout en bout) ;
//! - le temps CPU passé dans `render` (skinning, BLAS/TLAS, uploads) ;
//! - le détail GPU par passe (dedup, cache, noyau, spatial, dlss).
//! C'est le tableau de bord du sprint de performance : un chiffre avant,
//! un chiffre après, pas d'impression.

use anyhow::Result;

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::raytracer::{DlssMode, RayTracer, PASS_NAMES};

const WARMUP_FRAMES: u32 = 8;
const MEASURE_FRAMES: u32 = 60;

pub fn run(width: u32, height: u32, dlss: DlssMode) -> Result<()> {
    let gpu = pollster::block_on(GpuContext::new(dlss != DlssMode::Off))?;
    let camera = Camera::default_orbit();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cible bench"),
        size: wgpu::Extent3d {
            width,
            height,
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
    let mut raytracer = RayTracer::new(&gpu.device, &gpu.queue, format, width, height);
    // Les réglages par défaut de la fenêtre (viewer/src/main.rs) : le
    // banc mesure le chemin réellement joué.
    raytracer.restir_temporal = true;
    raytracer.restir_spatial = true;
    raytracer.radiance_cache = true;
    let got = raytracer.set_dlss_mode(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), dlss);
    let (rw, rh) = raytracer.render_resolution();
    println!("bench {width}x{height} — DLSS {got:?}, rendu interne {rw}x{rh}");

    let mut cpu_ms = 0.0f64;
    let frame = |raytracer: &mut RayTracer, i: u32, cpu: &mut f64| {
        let t0 = std::time::Instant::now();
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Le temps avance : la scène est re-skinnée et les BLAS/TLAS
        // reconstruits à chaque frame, comme dans la fenêtre.
        raytracer.render(&gpu, &mut encoder, &view, &camera, i as f32 / 60.0, false);
        gpu.queue.submit([encoder.finish()]);
        *cpu += t0.elapsed().as_secs_f64() * 1000.0;
    };

    let mut ignored = 0.0;
    for i in 0..WARMUP_FRAMES {
        frame(&mut raytracer, i, &mut ignored);
    }
    gpu.device.poll(wgpu::PollType::Wait)?;

    // 1. Le débit : frames enchaînées sans synchronisation, comme en jeu.
    let start = std::time::Instant::now();
    for i in 0..MEASURE_FRAMES {
        frame(&mut raytracer, WARMUP_FRAMES + i, &mut cpu_ms);
    }
    gpu.device.poll(wgpu::PollType::Wait)?;
    let ms = start.elapsed().as_secs_f64() * 1000.0 / MEASURE_FRAMES as f64;
    let cpu = cpu_ms / MEASURE_FRAMES as f64;
    println!("  débit : {ms:.2} ms/frame ({:.1} fps)", 1000.0 / ms);
    println!("  CPU dans render : {cpu:.2} ms/frame");

    // 2. Le détail GPU : une lecture des chronos par frame (bloquante,
    // d'où une boucle À PART qui ne fausse pas le débit).
    let mut sum = [0.0f64; 5];
    let mut n = 0u32;
    let mut ignored = 0.0;
    for i in 0..MEASURE_FRAMES {
        frame(&mut raytracer, WARMUP_FRAMES + MEASURE_FRAMES + i, &mut ignored);
        if let Some(t) = raytracer.read_pass_timings(&gpu.device) {
            for p in 0..5 {
                sum[p] += t[p] as f64;
            }
            n += 1;
        }
    }
    if n == 0 {
        println!("  chronos GPU indisponibles (pas de TIMESTAMP_QUERY)");
    } else {
        let total: f64 = sum.iter().sum::<f64>() / n as f64;
        for p in 0..5 {
            println!("  GPU {:<8}: {:.2} ms", PASS_NAMES[p], sum[p] / n as f64);
        }
        println!("  GPU total : {total:.2} ms (hors BLAS/TLAS et blit)");
    }
    Ok(())
}
