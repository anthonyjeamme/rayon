//! Rendu hors écran → fichier PNG.
//!
//! Même moteur, même shader que la fenêtre, mais la cible est une texture
//! ordinaire au lieu de la surface d'une fenêtre. Le chemin complet :
//! rendre dans la texture → la copier dans un buffer lisible par le CPU →
//! rapatrier les octets → écrire le PNG.

use anyhow::{Context, Result};

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::raytracer::RayTracer;
use engine::renderer::Renderer;

use crate::RenderMode;

pub fn capture(path: &str, width: u32, height: u32, mode: RenderMode) -> Result<()> {
    let gpu = pollster::block_on(GpuContext::new(Some(&crate::dlss_config())))?;

    // Rgba8UnormSrgb : 8 bits par canal, encodage sRGB — exactement ce
    // qu'attend un PNG, donc les octets copiés sont directement les bons.
    let format = wgpu::TextureFormat::Rgba8UnormSrgb;
    let texture = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cible hors écran"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        // On dessine dedans (RENDER_ATTACHMENT) puis on la copie (COPY_SRC).
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });

    let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
    let camera = Camera::default_orbit();

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("encodeur capture"),
        });
    // Temps figé, choisi pour donner un bel angle aux deux modes.
    match mode {
        RenderMode::Raster => {
            let renderer = Renderer::new(&gpu.device, format, width, height);
            renderer.render(&gpu.queue, &mut encoder, &view, &camera, 0.8);
        }
        RenderMode::RayTraced => {
            let raytracer = RayTracer::new(&gpu.device, format, width, height);
            raytracer.render(&gpu.queue, &mut encoder, &view, &camera, 0.8);
        }
    }

    // Le GPU impose que chaque ligne copiée soit alignée sur 256 octets ;
    // on copie donc avec des lignes éventuellement rembourrées, qu'on
    // retaillera avant d'écrire le PNG.
    let bytes_per_pixel = 4u32;
    let unpadded_bytes_per_row = width * bytes_per_pixel;
    let padded_bytes_per_row = unpadded_bytes_per_row.next_multiple_of(256);

    let readback = gpu.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("buffer de relecture"),
        size: (padded_bytes_per_row * height) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });

    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &readback,
            layout: wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(padded_bytes_per_row),
                rows_per_image: None,
            },
        },
        texture.size(),
    );

    gpu.queue.submit([encoder.finish()]);

    // Le buffer vit côté GPU : on demande son « mapping » (le rendre
    // visible au CPU) puis on attend que le GPU ait tout fini.
    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| {
        result.expect("mapping du buffer de relecture échoué");
    });
    gpu.device
        .poll(wgpu::PollType::Wait)
        .context("attente du GPU échouée")?;

    let data = slice.get_mapped_range();
    // On retire le rembourrage de fin de ligne éventuel.
    let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
    for row in data.chunks(padded_bytes_per_row as usize) {
        pixels.extend_from_slice(&row[..unpadded_bytes_per_row as usize]);
    }
    drop(data);
    readback.unmap();

    let img = image::RgbaImage::from_raw(width, height, pixels)
        .context("dimensions de capture incohérentes")?;
    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    img.save(path).with_context(|| format!("écriture de {path}"))?;

    println!("Capture enregistrée : {path} ({width}x{height})");
    Ok(())
}
