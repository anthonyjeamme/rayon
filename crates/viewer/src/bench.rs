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

/// Reproduction hors écran du bug de redimensionnement, en quatre
/// variantes discriminantes.
pub fn repro_resize() -> anyhow::Result<()> {
    use engine::raytracer::DlssMode;
    let gpu = pollster::block_on(GpuContext::new(true))?;
    let camera = Camera::default_orbit();
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;

    let render_and_save = |rt: &mut RayTracer, w: u32, h: u32, t0: u32, path: &str| {
        let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("cible repro"),
            size: wgpu::Extent3d {
                width: w,
                height: h,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let view = target.create_view(&Default::default());
        for i in 0..5u32 {
            let mut enc = gpu
                .device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
            rt.render(&gpu, &mut enc, &view, &camera, (t0 + i) as f32 / 60.0, false);
            gpu.queue.submit([enc.finish()]);
        }
        let bytes_per_row = (w * 4).next_multiple_of(256);
        let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (bytes_per_row * h) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut enc = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &readback,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(bytes_per_row),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        gpu.queue.submit([enc.finish()]);
        let slice = readback.slice(..);
        slice.map_async(wgpu::MapMode::Read, |r| r.unwrap());
        gpu.device.poll(wgpu::PollType::Wait).unwrap();
        let data = slice.get_mapped_range();
        let mut pixels = Vec::with_capacity((w * h * 4) as usize);
        for row in data.chunks(bytes_per_row as usize) {
            pixels.extend_from_slice(&row[..(w * 4) as usize]);
        }
        drop(data);
        std::fs::create_dir_all("captures").unwrap();
        image::RgbaImage::from_raw(w, h, pixels)
            .unwrap()
            .save(path)
            .unwrap();
        println!("écrit : {path}");
    };

    // 1. Grand, RR, tout frais — attendu : correct.
    let mut rt = RayTracer::new(&gpu.device, &gpu.queue, format, 2560, 1417);
    rt.set_dlss_mode(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), DlssMode::RayReconstruction);
    render_and_save(&mut rt, 2560, 1417, 0, "captures/repro-1-grand.png");

    // 2. Après resize, RR — le bug observé.
    rt.resize(&gpu.device, 1280, 720);
    rt.set_dlss_mode(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), DlssMode::RayReconstruction);
    render_and_save(&mut rt, 1280, 720, 5, "captures/repro-2-apres-resize.png");

    // 3. Même état, DLSS coupé — isole la couche DLSS.
    rt.set_dlss_mode(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), DlssMode::Off);
    render_and_save(&mut rt, 1280, 720, 10, "captures/repro-3-sans-dlss.png");

    // 4. Un raytracer TOUT FRAIS en petit, RR — sans resize préalable.
    let mut rt2 = RayTracer::new(&gpu.device, &gpu.queue, format, 1280, 720);
    rt2.set_dlss_mode(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), DlssMode::RayReconstruction);
    render_and_save(&mut rt2, 1280, 720, 0, "captures/repro-4-frais.png");

    // 5. TOUT FRAIS, jamais de DLSS, plusieurs frames — le cœur seul.
    let mut rt3 = RayTracer::new(&gpu.device, &gpu.queue, format, 1280, 720);
    render_and_save(&mut rt3, 1280, 720, 0, "captures/repro-5-sans-dlss-multiframe.png");

    // 6. Pareil, mais traversée LOGICIELLE — isole les cœurs RT.
    let mut rt4 = RayTracer::new(&gpu.device, &gpu.queue, format, 1280, 720);
    rt4.traversal = engine::raytracer::Traversal::SoftwareBvh;
    render_and_save(&mut rt4, 1280, 720, 0, "captures/repro-6-logiciel-multiframe.png");

    Ok(())
}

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
