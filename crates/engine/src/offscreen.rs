//! Rendu hors écran → pixels bruts (RGBA, 8 bits par canal).
//!
//! C'est la pièce maîtresse de la testabilité du moteur : même scène,
//! même caméra, même temps figé → même image, au pixel près. Les tests
//! de référence (`crates/engine/tests/golden.rs`) et les captures du
//! viewer passent tous les deux par ici.

use anyhow::{Context, Result};

use crate::camera::Camera;
use crate::gpu::GpuContext;
use crate::raytracer::RayTracer;
use crate::renderer::Renderer;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OffscreenMode {
    Raster,
    RayTraced,
    /// Le raytracer SANS le BVH : l'oracle. Même image attendue,
    /// beaucoup plus lentement — sert aux tests et aux comparaisons.
    RayTracedBruteForce,
}

/// Rend une image complète et rapatrie ses pixels vers le CPU.
/// Le trajet : rendre dans une texture → la copier dans un buffer →
/// attendre le GPU → lire les octets (en retirant le rembourrage de
/// fin de ligne que le GPU impose, aligné sur 256 octets).
pub fn render_to_rgba(
    gpu: &GpuContext,
    mode: OffscreenMode,
    width: u32,
    height: u32,
    camera: &Camera,
    time_secs: f32,
) -> Result<Vec<u8>> {
    // Rgba8UnormSrgb : exactement l'encodage qu'attend un PNG.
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
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&Default::default());

    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("encodeur hors écran"),
        });
    match mode {
        OffscreenMode::Raster => {
            Renderer::new(&gpu.device, format, width, height)
                .render(&gpu.queue, &mut encoder, &view, camera, time_secs);
        }
        OffscreenMode::RayTraced => {
            let mut raytracer = RayTracer::new(&gpu.device, format, width, height);
            raytracer.render(&gpu.queue, &mut encoder, &view, camera, time_secs);
        }
        OffscreenMode::RayTracedBruteForce => {
            let mut raytracer = RayTracer::new(&gpu.device, format, width, height);
            raytracer.use_bvh = false;
            raytracer.render(&gpu.queue, &mut encoder, &view, camera, time_secs);
        }
    }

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

    let slice = readback.slice(..);
    slice.map_async(wgpu::MapMode::Read, |result| {
        result.expect("mapping du buffer de relecture échoué");
    });
    gpu.device
        .poll(wgpu::PollType::Wait)
        .context("attente du GPU échouée")?;

    let data = slice.get_mapped_range();
    let mut pixels = Vec::with_capacity((unpadded_bytes_per_row * height) as usize);
    for row in data.chunks(padded_bytes_per_row as usize) {
        pixels.extend_from_slice(&row[..unpadded_bytes_per_row as usize]);
    }
    drop(data);
    readback.unmap();
    Ok(pixels)
}
