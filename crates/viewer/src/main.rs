//! Le viewer : ouvre une fenêtre et y affiche le rendu du moteur.
//!
//! - `cargo run -p viewer` : la fenêtre interactive. Touche R pour basculer
//!   rastérisation ↔ raytracing, Échap pour quitter.
//! - `cargo run -p viewer -- --screenshot capture.png [--rt]` : rend une
//!   image hors écran (raytracée avec `--rt`), l'enregistre en PNG et
//!   s'arrête. Aucune fenêtre — pratique pour vérifier automatiquement.

mod screenshot;

use std::sync::Arc;

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::event::WindowEvent;
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, NamedKey};
use winit::window::{Window, WindowId};

use engine::camera::Camera;
use engine::gpu::{DlssConfig, GpuContext};
use engine::raytracer::RayTracer;
use engine::renderer::Renderer;

/// Les deux façons de fabriquer une image, au choix (touche R).
#[derive(Clone, Copy, PartialEq)]
pub enum RenderMode {
    Raster,
    RayTraced,
}

impl RenderMode {
    fn title(self) -> &'static str {
        match self {
            RenderMode::Raster => "rayon — rastérisation (R pour basculer)",
            RenderMode::RayTraced => "rayon — raytracing v0, brute force (R pour basculer)",
        }
    }
}

/// Chemins DLSS de ce poste de travail (SDK vendorisé dans le dépôt).
fn dlss_config() -> DlssConfig {
    let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .components()
        .collect::<std::path::PathBuf>();
    DlssConfig {
        dll_dir: root.join(r"third_party\dlss\lib\Windows_x86_64\rel"),
        log_dir: root.join(r"target\ngx-logs"),
    }
}

fn main() -> Result<()> {
    // Les logs du moteur et de wgpu. `RUST_LOG=info` pour voir, par exemple,
    // quel GPU a été choisi ; les erreurs wgpu sortent toujours.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,engine=info"))
        .init();

    let args: Vec<String> = std::env::args().collect();
    if let Some(pos) = args.iter().position(|a| a == "--screenshot") {
        let path = args
            .get(pos + 1)
            .filter(|a| !a.starts_with("--"))
            .cloned()
            .unwrap_or_else(|| "captures/capture.png".to_string());
        let mode = if args.iter().any(|a| a == "--rt") {
            RenderMode::RayTraced
        } else {
            RenderMode::Raster
        };
        return screenshot::capture(&path, 1280, 720, mode);
    }

    let event_loop = EventLoop::new()?;
    // `Wait` : la boucle dort tant qu'il ne se passe rien. Comme on
    // redemande une image après chaque image affichée, on redessine en
    // continu quand même — au rythme de l'écran (vsync).
    event_loop.set_control_flow(ControlFlow::Wait);

    let mut app = App { state: None };
    event_loop.run_app(&mut app)?;
    Ok(())
}

/// Tout ce qui n'existe qu'une fois la fenêtre ouverte.
struct State {
    window: Arc<Window>,
    /// La surface : le lien entre wgpu et les pixels de la fenêtre.
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    gpu: GpuContext,
    renderer: Renderer,
    raytracer: RayTracer,
    camera: Camera,
    mode: RenderMode,
    /// Point de départ du chronomètre : pilote l'animation.
    start: std::time::Instant,
}

struct App {
    state: Option<State>,
}

impl ApplicationHandler for App {
    /// winit impose de créer la fenêtre ici (et pas avant la boucle) :
    /// sur certaines plateformes, rien ne peut exister plus tôt.
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.state.is_none() {
            match State::new(event_loop) {
                Ok(state) => self.state = Some(state),
                Err(err) => {
                    eprintln!("Initialisation impossible : {err:#}");
                    event_loop.exit();
                }
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                match &event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    Key::Character(c) if c.eq_ignore_ascii_case("r") => {
                        state.mode = match state.mode {
                            RenderMode::Raster => RenderMode::RayTraced,
                            RenderMode::RayTraced => RenderMode::Raster,
                        };
                        state.window.set_title(state.mode.title());
                    }
                    _ => {}
                }
            }
            WindowEvent::Resized(size) => state.resize(size.width, size.height),
            WindowEvent::RedrawRequested => {
                state.render();
                // On redemande tout de suite la prochaine image :
                // c'est ce qui fait tourner le rendu en continu.
                state.window.request_redraw();
            }
            _ => {}
        }
    }
}

impl State {
    fn new(event_loop: &ActiveEventLoop) -> Result<Self> {
        let mode = RenderMode::Raster;
        let window = Arc::new(event_loop.create_window(
            Window::default_attributes()
                .with_title(mode.title())
                .with_inner_size(winit::dpi::PhysicalSize::new(1280, 720)),
        )?);

        // `block_on` : wgpu est async, mais au démarrage on peut simplement
        // attendre — il n'y a rien d'autre à faire tant que le GPU n'est pas là.
        let gpu = pollster::block_on(GpuContext::new(Some(&dlss_config())))?;
        let surface = gpu.instance.create_surface(window.clone())?;

        // Le format de pixels que l'écran attend. On préfère un format sRGB :
        // le GPU y convertit nos couleurs « linéaires » (celles dans
        // lesquelles on calcule) vers l'espace dans lequel les écrans
        // affichent. Sans ça, tout paraît délavé.
        let caps = surface.get_capabilities(&gpu.adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);

        let size = window.inner_size();
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: size.width.max(1),
            height: size.height.max(1),
            // AutoVsync : synchronisé avec l'écran, jamais de déchirure.
            present_mode: wgpu::PresentMode::AutoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);

        let renderer = Renderer::new(&gpu.device, format, config.width, config.height);
        let raytracer = RayTracer::new(&gpu.device, format, config.width, config.height);

        window.request_redraw();
        Ok(Self {
            window,
            surface,
            config,
            gpu,
            renderer,
            raytracer,
            camera: Camera::default_orbit(),
            mode,
            start: std::time::Instant::now(),
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        // Une fenêtre réduite en barre des tâches a une taille de 0 :
        // une surface de 0 pixel est une erreur, on ignore.
        if width == 0 || height == 0 {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.renderer.resize(&self.gpu.device, width, height);
        self.raytracer.resize(&self.gpu.device, width, height);
    }

    fn render(&mut self) {
        // On demande à la surface la texture de la prochaine image à l'écran.
        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            // Surface perdue ou périmée (redimensionnement, changement
            // d'écran…) : on la reconfigure et on retentera à l'image suivante.
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
            Err(err) => {
                log::warn!("image sautée : {err}");
                return;
            }
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        // L'encodeur enregistre les commandes de dessin ; le GPU ne
        // travaille qu'au `submit`.
        let mut encoder = self
            .gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("encodeur de frame"),
            });
        let time = self.start.elapsed().as_secs_f32();
        match self.mode {
            RenderMode::Raster => {
                self.renderer
                    .render(&self.gpu.queue, &mut encoder, &view, &self.camera, time);
            }
            RenderMode::RayTraced => {
                self.raytracer
                    .render(&self.gpu.queue, &mut encoder, &view, &self.camera, time);
            }
        }
        self.gpu.queue.submit([encoder.finish()]);

        self.window.pre_present_notify();
        frame.present();
    }
}
