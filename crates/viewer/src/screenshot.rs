//! Capture PNG : le rendu hors écran vit dans le moteur
//! (`engine::offscreen`), ici on ne fait plus qu'appeler et enregistrer.

use anyhow::{Context, Result};

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba, OffscreenMode};

pub fn capture(path: &str, width: u32, height: u32, mode: OffscreenMode) -> Result<()> {
    let gpu = pollster::block_on(GpuContext::new(Some(&crate::dlss_config())))?;
    let camera = Camera::default_orbit();
    // Temps figé : la capture est déterministe, donc comparable.
    let pixels = render_to_rgba(&gpu, mode, width, height, &camera, 0.8)?;

    if let Some(parent) = std::path::Path::new(path).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)?;
        }
    }
    let img = image::RgbaImage::from_raw(width, height, pixels)
        .context("dimensions de capture incohérentes")?;
    img.save(path).with_context(|| format!("écriture de {path}"))?;

    println!("Capture enregistrée : {path} ({width}x{height}, {mode:?})");
    Ok(())
}
