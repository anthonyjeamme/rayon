//! Le viewer : ouvre une fenêtre et y affiche le rendu du moteur.
//!
//! - `cargo run -p viewer` : la fenêtre interactive (raytracing en direct,
//!   Échap pour quitter). Le temps de calcul par image s'affiche dans le
//!   titre — c'est notre thermomètre pour les optimisations à venir.
//! - `cargo run -p viewer -- --screenshot capture.png [--raster]` : rend
//!   une image hors écran, l'enregistre en PNG et s'arrête. `--raster`
//!   pour l'ancien rendu rastérisé (conservé comme point de comparaison).

mod bench;
mod screenshot;

use std::collections::HashSet;
use std::sync::Arc;

use anyhow::Result;
use winit::application::ApplicationHandler;
use winit::event::{DeviceEvent, DeviceId, ElementState, MouseButton, WindowEvent};
use winit::event_loop::{ActiveEventLoop, ControlFlow, EventLoop};
use winit::keyboard::{Key, KeyCode, NamedKey, PhysicalKey};
use winit::window::{Window, WindowId};

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::offscreen::OffscreenMode;
use engine::raytracer::{DebugView, DlssMode, RayTracer, Traversal};

fn main() -> Result<()> {
    // Les logs du moteur et de wgpu. `RUST_LOG=info` pour voir, par exemple,
    // quel GPU a été choisi ; les erreurs wgpu sortent toujours.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,engine=info"))
        .init();

    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "--repro-resize") {
        return bench::repro_resize();
    }
    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let (w, h) = args
            .get(pos + 1)
            .and_then(|s| s.split_once('x'))
            .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .unwrap_or((2560, 1417));
        return bench::run(w, h);
    }
    if let Some(pos) = args.iter().position(|a| a == "--screenshot") {
        let path = args
            .get(pos + 1)
            .filter(|a| !a.starts_with("--"))
            .cloned()
            .unwrap_or_else(|| "captures/capture.png".to_string());
        let mode = if args.iter().any(|a| a == "--raster") {
            OffscreenMode::Raster
        } else if args.iter().any(|a| a == "--brute") {
            OffscreenMode::RayTracedBruteForce
        } else {
            OffscreenMode::RayTraced
        };
        // `--view <nom>` : capture une vue de diagnostic plutôt que le
        // rendu — pour inspecter le maillage sans ouvrir la fenêtre.
        let view = args
            .iter()
            .position(|a| a == "--view")
            .and_then(|p| args.get(p + 1))
            .and_then(|name| {
                DebugView::ALL
                    .iter()
                    .copied()
                    .find(|v| v.label() == name.as_str())
                    .or_else(|| {
                        eprintln!(
                            "vue « {name} » inconnue — au choix : {}",
                            DebugView::ALL
                                .iter()
                                .map(|v| v.label())
                                .collect::<Vec<_>>()
                                .join(", ")
                        );
                        None
                    })
            });
        return screenshot::capture(&path, 1280, 720, mode, view);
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
    raytracer: RayTracer,
    camera: Camera,
    /// Le temps de la scène. Il n'avance que hors pause : en pause, la
    /// scène est figée et l'image ACCUMULE ses échantillons — le bruit
    /// fond, l'image converge vers l'étalon.
    anim_time: f32,
    paused: bool,
    /// Mode DLSS demandé (touche D pour cycler Off → SR → RR).
    dlss_wanted: DlssMode,
    // La caméra libre : touches physiques ZQSD/WASD enfoncées, regard à
    // la souris (bouton droit maintenu), orientation en yaw/pitch.
    pressed: HashSet<KeyCode>,
    looking: bool,
    yaw: f32,
    pitch: f32,
    last_frame: std::time::Instant,
    // Le compteur de performance affiché dans le titre.
    frames: u32,
    last_report: std::time::Instant,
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

    fn device_event(&mut self, _event_loop: &ActiveEventLoop, _id: DeviceId, event: DeviceEvent) {
        // Le regard : les deltas BRUTS de la souris (indépendants du
        // curseur), tant que le bouton droit est maintenu.
        if let (Some(state), DeviceEvent::MouseMotion { delta }) = (self.state.as_mut(), event) {
            if state.looking && !state.paused {
                state.yaw += delta.0 as f32 * 0.0032;
                state.pitch = (state.pitch - delta.1 as f32 * 0.0032).clamp(-1.5, 1.5);
            }
        }
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(state) = self.state.as_mut() else {
            return;
        };
        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            // Le regard : bouton droit maintenu.
            WindowEvent::MouseInput {
                state: button_state,
                button: MouseButton::Right,
                ..
            } => {
                state.looking = button_state == ElementState::Pressed;
                state.window.set_cursor_visible(!state.looking);
            }
            // Le déplacement : touches PHYSIQUES (ZQSD sur un clavier
            // français, WASD ailleurs — même position, winit s'en charge).
            WindowEvent::KeyboardInput { event, .. }
                if matches!(
                    event.physical_key,
                    PhysicalKey::Code(
                        KeyCode::KeyW | KeyCode::KeyA | KeyCode::KeyS | KeyCode::KeyD
                    )
                ) =>
            {
                if let PhysicalKey::Code(code) = event.physical_key {
                    if event.state.is_pressed() {
                        state.pressed.insert(code);
                    } else {
                        state.pressed.remove(&code);
                    }
                }
                // (les lettres tombent aussi dans les raccourcis logiques
                // plus bas via un nouvel événement — pas ici)
            }
            WindowEvent::KeyboardInput { event, .. } if event.state.is_pressed() => {
                match &event.logical_key {
                    Key::Named(NamedKey::Escape) => event_loop.exit(),
                    // Espace : pause. La scène se fige, l'image converge.
                    Key::Named(NamedKey::Space) => state.paused = !state.paused,
                    // Tab : cycle les vues de diagnostic (maillage,
                    // densité de triangles, groupes, normales, UV…).
                    Key::Named(NamedKey::Tab) => {
                        state.raytracer.debug_view = state.raytracer.debug_view.next();
                        log::info!("vue : {}", state.raytracer.debug_view.label());
                    }
                    // F2 : bascule cœurs RT ↔ BVH logiciel (comparaison).
                    Key::Named(NamedKey::F2) => {
                        state.raytracer.traversal = match state.raytracer.traversal {
                            Traversal::Hardware => Traversal::SoftwareBvh,
                            _ => Traversal::Hardware,
                        };
                    }
                    // F1 : cycle DLSS Off → SuperResolution → RayReconstruction.
                    Key::Named(NamedKey::F1) => {
                        let next = match state.dlss_wanted {
                            DlssMode::Off => DlssMode::SuperResolution,
                            DlssMode::SuperResolution => DlssMode::RayReconstruction,
                            DlssMode::RayReconstruction => DlssMode::Off,
                        };
                        state.dlss_wanted = state.raytracer.set_dlss_mode(
                            &state.gpu.device,
                            &state.gpu.queue,
                            state.gpu.dlss.as_ref(),
                            next,
                        );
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
        let window = Arc::new(event_loop.create_window(
            Window::default_attributes()
                .with_title("rayon — raytracing")
                .with_inner_size(winit::dpi::PhysicalSize::new(1280, 720)),
        )?);

        // `block_on` : wgpu est async, mais au démarrage on peut simplement
        // attendre — il n'y a rien d'autre à faire tant que le GPU n'est pas là.
        let gpu = pollster::block_on(GpuContext::new(true))?;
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
            // Sans vsync : la mesure de performance dans le titre reflète
            // le vrai coût du rendu, pas la cadence de l'écran.
            present_mode: wgpu::PresentMode::AutoNoVsync,
            alpha_mode: caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);

        let mut raytracer =
            RayTracer::new(&gpu.device, &gpu.queue, format, config.width, config.height);
        // Ray Reconstruction (upscaling + débruitage IA) d'entrée si la
        // machine le permet. Touche D pour cycler Off → SR → RR.
        let dlss_wanted = raytracer.set_dlss_mode(
            &gpu.device,
            &gpu.queue,
            gpu.dlss.as_ref(),
            DlssMode::RayReconstruction,
        );

        window.request_redraw();
        // L'orientation initiale, déduite de la caméra par défaut.
        let camera = Camera::default_orbit();
        let dir = (camera.target - camera.eye).normalize();
        let yaw = dir.x.atan2(-dir.z);
        let pitch = dir.y.asin();
        Ok(Self {
            window,
            surface,
            config,
            gpu,
            raytracer,
            camera,
            anim_time: 0.0,
            paused: false,
            dlss_wanted,
            pressed: HashSet::new(),
            looking: false,
            yaw,
            pitch,
            last_frame: std::time::Instant::now(),
            frames: 0,
            last_report: std::time::Instant::now(),
        })
    }

    fn resize(&mut self, width: u32, height: u32) {
        // Une fenêtre réduite en barre des tâches a une taille de 0 :
        // une surface de 0 pixel est une erreur, on ignore.
        if width == 0 || height == 0 {
            return;
        }
        log::info!("resize fenêtre : {width}x{height}");
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.gpu.device, &self.config);
        self.raytracer.resize(&self.gpu.device, width, height);
        if self.dlss_wanted != DlssMode::Off {
            self.dlss_wanted = self.raytracer.set_dlss_mode(
                &self.gpu.device,
                &self.gpu.queue,
                self.gpu.dlss.as_ref(),
                self.dlss_wanted,
            );
        }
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
        let dt = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = std::time::Instant::now();
        if !self.paused {
            self.anim_time += dt;

            // La caméra libre : l'orientation vient du yaw/pitch (souris),
            // le déplacement des touches — dans le plan du regard.
            let forward = glam::Vec3::new(
                self.pitch.cos() * self.yaw.sin(),
                self.pitch.sin(),
                -self.pitch.cos() * self.yaw.cos(),
            );
            let right = forward.cross(glam::Vec3::Y).normalize();
            let mut movement = glam::Vec3::ZERO;
            if self.pressed.contains(&KeyCode::KeyW) {
                movement += forward;
            }
            if self.pressed.contains(&KeyCode::KeyS) {
                movement -= forward;
            }
            if self.pressed.contains(&KeyCode::KeyD) {
                movement += right;
            }
            if self.pressed.contains(&KeyCode::KeyA) {
                movement -= right;
            }
            self.camera.eye += movement.normalize_or_zero() * 3.0 * dt;
            self.camera.target = self.camera.eye + forward;
        }
        self.raytracer.render(
            &self.gpu,
            &mut encoder,
            &view,
            &self.camera,
            self.anim_time,
            self.paused, // en pause : accumuler au lieu de repartir de zéro
        );
        self.gpu.queue.submit([encoder.finish()]);

        self.window.pre_present_notify();
        frame.present();

        // Le thermomètre : temps moyen par image, rafraîchi 2× par seconde.
        self.frames += 1;
        let elapsed = self.last_report.elapsed();
        if elapsed.as_secs_f32() >= 0.5 {
            let ms = elapsed.as_secs_f32() * 1000.0 / self.frames as f32;
            let rt = match self.raytracer.traversal {
                Traversal::Hardware => " [RT matériel]",
                Traversal::SoftwareBvh => " [BVH logiciel]",
                Traversal::BruteForce => " [brute force]",
            };
            let mode = if self.paused {
                " — PAUSE, l'image converge (Espace pour reprendre)"
            } else {
                " (ZQSD + clic droit : caméra, Espace : pause, Tab : vue, F1 : DLSS, F2 : matériel/logiciel)"
            };
            let view = match self.raytracer.debug_view {
                DebugView::Off => String::new(),
                v => format!(" — VUE {}", v.label()),
            };
            let dlss = match self.raytracer.dlss_mode() {
                DlssMode::Off => String::new(),
                mode => {
                    let (rw, rh) = self.raytracer.render_resolution();
                    let name = match mode {
                        DlssMode::SuperResolution => "SR",
                        _ => "RR (débruitage)",
                    };
                    format!(
                        " — DLSS {name} {rw}x{rh}→{}x{}",
                        self.config.width, self.config.height
                    )
                }
            };
            self.window.set_title(&format!(
                "rayon — path tracing{rt}{view} — {ms:.1} ms/image ({:.0} fps){dlss}{mode}",
                1000.0 / ms
            ));
            self.frames = 0;
            self.last_report = std::time::Instant::now();
        }
    }
}
