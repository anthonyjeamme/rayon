//! Banc de mesure : le coût réel d'une frame du path tracer, hors écran.
//!
//! `cargo run -p viewer -- --bench 2560x1417`
//!
//! Rend un lot de frames comme le ferait la fenêtre (temps qui avance,
//! donc skinning + rebuild BVH + upload à chaque frame), et mesure le
//! débit réel. C'est le tableau de bord du sprint de performance : un
//! chiffre avant, un chiffre après, pas d'impression.

use anyhow::Result;

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::raytracer::RayTracer;

const WARMUP_FRAMES: u32 = 8;
const MEASURE_FRAMES: u32 = 60;


pub fn run(width: u32, height: u32) -> Result<()> {
    let gpu = pollster::block_on(GpuContext::new(false))?;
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
    // Comme la fenêtre (où le ReSTIR temporel est éteint par défaut) :
    // le banc mesure le chemin réellement joué.

    let mut frame = |i: u32| {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Le temps avance : la scène est re-skinnée et le BVH reconstruit
        // à chaque frame, comme dans la fenêtre.
        raytracer.render(&gpu, &mut encoder, &view, &camera, i as f32 / 60.0, false);
        gpu.queue.submit([encoder.finish()]);
    };

    for i in 0..WARMUP_FRAMES {
        frame(i);
    }
    gpu.device.poll(wgpu::PollType::Wait)?;

    let start = std::time::Instant::now();
    for i in 0..MEASURE_FRAMES {
        frame(WARMUP_FRAMES + i);
    }
    gpu.device.poll(wgpu::PollType::Wait)?;
    let elapsed = start.elapsed();

    let ms = elapsed.as_secs_f64() * 1000.0 / MEASURE_FRAMES as f64;
    println!("bench {width}x{height} : {ms:.2} ms/frame ({:.1} fps)", 1000.0 / ms);
    Ok(())
}
