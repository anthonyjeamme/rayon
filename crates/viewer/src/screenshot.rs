//! Capture PNG : le rendu hors écran vit dans le moteur
//! (`engine::offscreen`), ici on ne fait plus qu'appeler et enregistrer.

use anyhow::{Context, Result};

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::{render_to_rgba_configured, OffscreenConfig, OffscreenMode};
use engine::raytracer::DebugView;

pub fn capture(
    path: &str,
    width: u32,
    height: u32,
    mode: OffscreenMode,
    view: Option<DebugView>,
    yaw_deg: f32,
) -> Result<()> {
    let gpu = pollster::block_on(GpuContext::new(true))?;
    let mut camera = Camera::default_orbit();
    // `--yaw` : la caméra pivote autour de son œil — pour regarder ce que
    // le cadrage standard tourne le dos (le ciel, la sortie de la pièce).
    if yaw_deg != 0.0 {
        let dir = camera.target - camera.eye;
        let rot = glam::Mat3::from_rotation_y(yaw_deg.to_radians());
        camera.target = camera.eye + rot * dir;
    }
    // Une vue de diagnostic est déterministe : un seul échantillon suffit,
    // et il donne exactement la même image que mille.
    let spp = if view.is_some() { 1 } else { 16 };
    // Temps figé : la capture est déterministe, donc comparable.
    let pixels = render_to_rgba_configured(
        &gpu,
        mode,
        width,
        height,
        &camera,
        0.8,
        spp,
        OffscreenConfig {
            debug_view: view,
            ..Default::default()
        },
    )?;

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
