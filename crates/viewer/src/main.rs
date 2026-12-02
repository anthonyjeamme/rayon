//! Le viewer : ouvre une fenêtre et y affiche le rendu du moteur.
//!
//! - `cargo run -p viewer` : la fenêtre interactive (raytracing en direct,
//!   Échap pour quitter). Le temps de calcul par image s'affiche dans le
//!   titre — c'est notre thermomètre pour les optimisations à venir.
//! - `cargo run -p viewer -- --screenshot capture.png [--brute|--view <nom>]` :
//!   rend une image hors écran, l'enregistre en PNG et s'arrête.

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
use engine::raytracer::{DebugView, DlssMode, DlssPreset, Gait, RayTracer};

fn main() -> Result<()> {
    // Les logs du moteur et de wgpu. `RUST_LOG=info` pour voir, par exemple,
    // quel GPU a été choisi ; les erreurs wgpu sortent toujours.
    env_logger::Builder::from_env(env_logger::Env::default().default_filter_or("warn,engine=info"))
        .init();

    let args: Vec<String> = std::env::args().collect();

    // CE QU'ON OUVRE. Un monde par lancement — le défaut est GAP (le
    // relief réel de la cuvette de Gap, assets/gap), les autres se
    // demandent par leur option :
    //   (rien)     Gap
    //   --terrain  le terrain nu procédural (la page blanche d'avant)
    //   --demo     l'ancien monde de démo, celui des tests et des goldens
    //   --bistro   le terrain nu + la scène invitée (assets/bistro)
    //   --displace le BANC : sol plat, vide, et un cube de briques cuit
    //              par notre displacement (docs/displacement.md)
    // Les deux variables restent maîtresses si elles sont déjà posées
    // (RAYON_WORLD, RAYON_SCENE) : les tests ne les posent jamais et
    // gardent donc la démo, quoi que fasse le viewer.
    let bench = args.iter().any(|a| a == "--displace");
    if bench {
        if std::env::var("RAYON_WORLD").is_err() {
            std::env::set_var("RAYON_WORLD", "displace");
        }
        if std::env::var("RAYON_SCENE").is_err() {
            std::env::set_var("RAYON_SCENE", "displace");
        }
    } else if std::env::var("RAYON_WORLD").is_err() && !args.iter().any(|a| a == "--demo") {
        // Gap, sauf --terrain ou --bistro (le Bistro se pose dans une
        // clairière du terrain procédural) — et sauf carte absente.
        let gap = !args.iter().any(|a| a == "--terrain" || a == "--bistro");
        if gap && std::path::Path::new(engine::world::GAP_MAP).exists() {
            std::env::set_var("RAYON_WORLD", "gap");
        } else {
            if gap {
                log::warn!("{} absent — terrain procédural", engine::world::GAP_MAP);
            }
            std::env::set_var("RAYON_WORLD", "terrain");
        }
    }
    // --jour : Gap en plein jour (il s'ouvre de nuit ; touche N en jeu).
    if args.iter().any(|a| a == "--jour") {
        std::env::set_var("RAYON_JOUR", "1");
    }
    if args.iter().any(|a| a == "--bistro") && std::env::var("RAYON_SCENE").is_err() {
        let bistro = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/bistro/bistro.gltf");
        if std::path::Path::new(bistro).exists() {
            std::env::set_var("RAYON_SCENE", "bistro");
        } else {
            log::warn!("--bistro : {bistro} absent — le monde restera nu");
        }
    }
    log::info!(
        "monde : {} ; scène invitée : {}",
        match engine::world::world_kind() {
            engine::world::WorldKind::Demo => "démo complète",
            engine::world::WorldKind::Terrain => "terrain nu",
            engine::world::WorldKind::Gap => "Gap",
            engine::world::WorldKind::Displace => "banc de displacement",
        },
        std::env::var("RAYON_SCENE").unwrap_or_else(|_| "aucune".into())
    );
    if let Some(pos) = args.iter().position(|a| a == "--bench") {
        let (w, h) = args
            .get(pos + 1)
            .and_then(|s| s.split_once('x'))
            .and_then(|(w, h)| Some((w.parse().ok()?, h.parse().ok()?)))
            .unwrap_or((2560, 1417));
        // DLSS comme la fenêtre (RR) sauf demande contraire.
        let dlss = match args
            .iter()
            .position(|a| a == "--dlss")
            .and_then(|p| args.get(p + 1))
            .map(String::as_str)
        {
            Some("off") => DlssMode::Off,
            Some("sr") => DlssMode::SuperResolution,
            _ => DlssMode::RayReconstruction,
        };
        // `--key valeur` → la valeur, si elle est là.
        let opt = |key: &str| {
            args.iter()
                .position(|a| a == key)
                .and_then(|p| args.get(p + 1))
                .map(String::as_str)
        };
        let preset = match opt("--dlss-preset") {
            None => DlssPreset::Performance,
            Some(s) => DlssPreset::parse(s).ok_or_else(|| {
                anyhow::anyhow!(
                    "--dlss-preset {s} : attendu ultra, performance, balanced, quality ou dlaa"
                )
            })?,
        };
        // Les vérifications injectées dans le shader (voir
        // engine::raytracer::pipelines) : all, loops ou none.
        if let Some(mode) = opt("--shader-checks") {
            std::env::set_var("RAYON_SHADER_CHECKS", mode);
        }
        // Sans validation Vulkan : le chiffre d'un build livré.
        if args.iter().any(|a| a == "--no-validation") {
            std::env::set_var("WGPU_VALIDATION", "0");
            std::env::set_var("WGPU_DEBUG", "0");
        }
        return bench::run(bench::Options {
            width: w,
            height: h,
            dlss,
            preset,
            max_bounces: opt("--bounces").and_then(|s| s.parse().ok()),
            ris_candidates: opt("--ris").and_then(|s| s.parse().ok()),
            variants: args.iter().any(|a| a == "--variants"),
            presets: args.iter().any(|a| a == "--presets"),
            ab_probe: opt("--ab-probe").and_then(|s| s.parse().ok()),
        });
    }
    if let Some(pos) = args.iter().position(|a| a == "--screenshot") {
        let path = args
            .get(pos + 1)
            .filter(|a| !a.starts_with("--"))
            .cloned()
            .unwrap_or_else(|| "captures/capture.png".to_string());
        let mode = if args.iter().any(|a| a == "--brute") {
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
        let yaw = args
            .iter()
            .position(|a| a == "--yaw")
            .and_then(|p| args.get(p + 1))
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);
        return screenshot::capture(&path, 1280, 720, mode, view, yaw);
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
    /// Le temps de la scène.
    anim_time: f32,
    /// Mode DLSS demandé (touche D pour cycler Off → SR → RR).
    dlss_wanted: DlssMode,
    // Le PERSONNAGE contrôlé : ZQSD le pousse dans le plan de la caméra,
    // Maj le fait courir ; il se tourne vers là où il va. La caméra
    // orbite autour de lui (souris, bouton droit ; molette : distance).
    pressed: HashSet<KeyCode>,
    looking: bool,
    yaw: f32,
    pitch: f32,
    char_pos: glam::Vec3,
    char_yaw: f32,
    /// La vitesse HORIZONTALE réelle : elle rejoint la consigne des
    /// touches en ~0,1 s au lieu de sauter. Ce n'est pas du confort de
    /// pilotage, c'est ce qui permet à l'animation d'être juste — le
    /// blendspace lit cette vitesse-là, et une vitesse qui saute fait
    /// sauter la pose.
    char_vel: glam::Vec3,
    /// La vitesse verticale du saut ; la gravité la ronge.
    char_vel_y: f32,
    /// En l'air (Espace) : falling_idle, jusqu'au sol.
    airborne: bool,
    /// La géométrie de COLLISION du secteur courant (murs, props,
    /// troncs). Reconstruite quand le personnage change de secteur — la
    /// rassembler coûte des millisecondes, la consulter des
    /// microsecondes.
    collision: engine::collide::CollisionWorld,
    /// Le secteur pour lequel elle a été construite.
    collision_sector: (i32, i32),
    cam_dist: f32,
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
            if state.looking {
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
            // La molette : la distance de la caméra au personnage.
            WindowEvent::MouseWheel { delta, .. } => {
                let scroll = match delta {
                    winit::event::MouseScrollDelta::LineDelta(_, y) => y,
                    winit::event::MouseScrollDelta::PixelDelta(p) => p.y as f32 / 60.0,
                };
                state.cam_dist = (state.cam_dist * (1.0 - scroll * 0.12)).clamp(1.8, 12.0);
            }
            // Le déplacement : touches PHYSIQUES (ZQSD sur un clavier
            // français, WASD ailleurs — même position, winit s'en charge),
            // plus Maj (la course).
            WindowEvent::KeyboardInput { event, .. }
                if matches!(
                    event.physical_key,
                    PhysicalKey::Code(
                        KeyCode::KeyW
                            | KeyCode::KeyA
                            | KeyCode::KeyS
                            | KeyCode::KeyD
                            | KeyCode::ShiftLeft
                            | KeyCode::ShiftRight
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
                    // Espace : SAUTER — une impulsion, la gravité fait le
                    // reste. (Maintenir la touche répète l'événement :
                    // le garde-fou, c'est d'avoir les pieds au sol.)
                    Key::Named(NamedKey::Space) => {
                        if !state.airborne {
                            state.airborne = true;
                            // La hauteur d'un saut vaut v²/2g : ×√2 sur
                            // l'impulsion double la hauteur (~2 m).
                            state.char_vel_y = 8.5;
                        }
                    }
                    // Tab : cycle les vues de diagnostic (maillage,
                    // densité de triangles, groupes, normales, UV…).
                    Key::Named(NamedKey::Tab) => {
                        state.raytracer.debug_view = state.raytracer.debug_view.next();
                        log::info!("vue : {}", state.raytracer.debug_view.label());
                    }
                    // N : jour ↔ nuit (Gap s'ouvre de nuit ; les rayons de
                    // soleil dans la brume ne se voient que de jour).
                    Key::Character(c) if c == "n" || c == "N" => {
                        let rt = &mut state.raytracer;
                        rt.sky_day = !rt.sky_day;
                        rt.sun_enabled = rt.sky_day;
                        rt.sky_intensity = if rt.sky_day {
                            engine::raytracer::DAY_SKY_INTENSITY
                        } else {
                            0.06
                        };
                        log::info!("{}", if rt.sky_day { "jour" } else { "nuit" });
                    }
                    // B : la brume — par l'entrée transparence de DLSS →
                    // mélangée à la couleur → éteinte → … (l'A/B de la
                    // brume avec DLSS-RR, en direct).
                    Key::Character(c) if c == "b" || c == "B" => {
                        let rt = &mut state.raytracer;
                        let label = if rt.fog.density <= 0.0 {
                            rt.fog = engine::raytracer::Fog::GAP_MORNING;
                            rt.fog_via_dlss = true;
                            "brume : par DLSS (transparence)"
                        } else if rt.fog_via_dlss {
                            rt.fog_via_dlss = false;
                            "brume : mélangée à la couleur"
                        } else {
                            rt.fog = engine::raytracer::Fog::NONE;
                            "brume : éteinte"
                        };
                        log::info!("{label}");
                    }
                    // Page précédente / suivante : l'HEURE du soleil, par
                    // demi-heure (Gap) — un soleil bas donne les rayons
                    // de lumière dans la brume.
                    Key::Named(NamedKey::PageUp) | Key::Named(NamedKey::PageDown) => {
                        let up = matches!(&event.logical_key, Key::Named(NamedKey::PageUp));
                        let rt = &mut state.raytracer;
                        let h = (rt.sun_hour.unwrap_or(12.0) + if up { 0.5 } else { -0.5 })
                            .clamp(5.5, 18.5);
                        rt.sun_hour = Some(h);
                        log::info!("soleil : {}h{:02}", h.floor(), ((h.fract()) * 60.0).round());
                    }
                    // R : ReSTIR temporel on/off — l'A/B du grain, en direct.
                    Key::Character(c) if c == "r" || c == "R" => {
                        state.raytracer.restir_temporal = !state.raytracer.restir_temporal;
                        log::info!(
                            "ReSTIR temporel : {}",
                            if state.raytracer.restir_temporal { "ON" } else { "OFF" }
                        );
                    }
                    // C : cache de radiance on/off — l'A/B des fps et de
                    // l'éclairage indirect.
                    Key::Character(c) if c == "c" || c == "C" => {
                        state.raytracer.radiance_cache = !state.raytracer.radiance_cache;
                        log::info!(
                            "cache de radiance : {}",
                            if state.raytracer.radiance_cache { "ON" } else { "OFF" }
                        );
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
                    // F2 : cycle du profil DLSS (Ultra Performance →
                    // Performance → Balanced → Quality → DLAA).
                    Key::Named(NamedKey::F2) => {
                        let next = state.raytracer.dlss_preset().next();
                        state.raytracer.set_dlss_preset(
                            &state.gpu.device,
                            &state.gpu.queue,
                            state.gpu.dlss.as_ref(),
                            next,
                        );
                        log::info!("profil DLSS : {}", next.label());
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
            color_space: wgpu::SurfaceColorSpace::default(),
            desired_maximum_frame_latency: 2,
        };
        surface.configure(&gpu.device, &config);

        let mut raytracer =
            RayTracer::new(&gpu.device, &gpu.queue, format, config.width, config.height);
        // Les chunks se cuisent en arrière-plan : la frontière de chunk
        // ne fige plus la frame (les tests, eux, restent bloquants).
        raytracer.async_chunks = true;
        // ReSTIR temporel : ALLUMÉ par défaut depuis l'ombrage à point
        // frais. Le verdict d'Anthony à l'œil (A/B touche R, avec et
        // sans DLSS) : moins de bruit sur les zones éclairées, identique
        // ailleurs — jamais pire. Le grain RESTANT vit dans les
        // PÉNOMBRES (zones stables en monde : le rayon d'ombre y est un
        // pile-ou-face que l'échantillonnage de lampes ne peut pas
        // aider, avec ou sans ReSTIR) : un chantier distinct.
        raytracer.restir_temporal = true;
        // L'étage SPATIAL (paires réciproques + visibilité + carte de
        // duplication + mémoire 5 frames) : biais +0,79 %, grain DLSS
        // 99 % du sans-ReSTIR, et il éteint la plaque granuleuse des
        // zones presque entièrement masquées (bas-droite du spawn).
        raytracer.restir_spatial = true;
        // Le CACHE DE RADIANCE : les chemins se terminent au 2ᵉ rebond
        // diffus dans la table de hachage monde (biais mesuré −0,07 %,
        // pièce noire 3 pixels résiduels après traversée de mur pendant
        // la chauffe — les chemins nés dans la matière ne déposent
        // rien). Touche C pour l'A/B (fps, éclairage indirect).
        raytracer.radiance_cache = true;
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
        // Avec une scène invitée, on apparaît 55 m au SUD d'elle
        // (character_spawn) : le cadrage historique regarde le sud, donc
        // le vide. π regarde le nord — la scène qu'on vient d'ouvrir.
        let yaw = if engine::raytracer::guest_scene() {
            std::f32::consts::PI
        } else {
            dir.x.atan2(-dir.z)
        };
        let pitch = dir.y.asin();
        Ok(Self {
            window,
            surface,
            config,
            gpu,
            raytracer,
            camera,
            anim_time: 0.0,
            dlss_wanted,
            pressed: HashSet::new(),
            looking: false,
            yaw,
            pitch,
            char_pos: glam::Vec3::from(engine::raytracer::character_spawn()),
            char_yaw: 0.0,
            char_vel: glam::Vec3::ZERO,
            char_vel_y: 0.0,
            airborne: false,
            collision: engine::collide::CollisionWorld::empty(),
            // Un secteur impossible : la première frame la construira.
            collision_sector: (i32::MIN, i32::MIN),
            cam_dist: 4.5,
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
            wgpu::CurrentSurfaceTexture::Success(frame)
            | wgpu::CurrentSurfaceTexture::Suboptimal(frame) => frame,
            // Surface perdue ou périmée (redimensionnement, changement
            // d'écran…) : on la reconfigure et on retentera à l'image suivante.
            wgpu::CurrentSurfaceTexture::Lost | wgpu::CurrentSurfaceTexture::Outdated => {
                self.surface.configure(&self.gpu.device, &self.config);
                return;
            }
            other => {
                log::warn!("image sautée : {other:?}");
                return;
            }
        };

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());

        let dt = self.last_frame.elapsed().as_secs_f32();
        self.last_frame = std::time::Instant::now();
        {
            self.anim_time += dt;

            // LE PERSONNAGE : les touches le poussent dans le plan de la
            // caméra (l'avant, c'est là où on regarde), Maj le fait
            // courir, et il se TOURNE vers là où il va — en douceur.
            let cam_fwd = glam::Vec3::new(self.yaw.sin(), 0.0, -self.yaw.cos());
            let cam_right = glam::Vec3::new(-cam_fwd.z, 0.0, cam_fwd.x);
            let mut movement = glam::Vec3::ZERO;
            if self.pressed.contains(&KeyCode::KeyW) {
                movement += cam_fwd;
            }
            if self.pressed.contains(&KeyCode::KeyS) {
                movement -= cam_fwd;
            }
            if self.pressed.contains(&KeyCode::KeyD) {
                movement += cam_right;
            }
            if self.pressed.contains(&KeyCode::KeyA) {
                movement -= cam_right;
            }
            let dir = movement.normalize_or_zero();
            let running = self.pressed.contains(&KeyCode::ShiftLeft)
                || self.pressed.contains(&KeyCode::ShiftRight);
            let gait = if self.airborne {
                Gait::Fall
            } else if dir == glam::Vec3::ZERO {
                Gait::Idle
            } else if running {
                Gait::Run
            } else {
                Gait::Walk
            };
            // Des vitesses choisies pour le TOUCHER, plus pour la cadence
            // des clips : c'est l'animation qui se cale dessus maintenant
            // (la vitesse part au moteur, qui ajuste la foulée).
            let wanted = match gait {
                Gait::Idle => 0.0,
                Gait::Walk => 1.8,
                // Le clip de course de Ch36 avance à 3,8 m/s (mesuré :
                // dump_clip_speeds) — un petit trot. 5,5 m/s le joue à
                // ×1,45 : une vraie course, la foulée reste calée.
                // DEBUG (Anthony, 2026-12-02) : ×5 pour traverser la carte
                // vite. La vraie valeur est 5.5.
                Gait::Run => 5.5 * 5.0,
                // En l'air : on garde un peu de contrôle.
                Gait::Fall => 2.5,
            };
            // La vitesse REJOINT sa consigne (≈ 95 % en 0,3 s) : c'est la
            // même grandeur qui déplace le personnage et qui choisit le
            // mélange d'animation, donc les deux ne peuvent pas se
            // contredire — un départ instantané ferait patiner le temps
            // que la pose rattrape.
            let target = dir * wanted;
            self.char_vel += (target - self.char_vel) * (1.0 - (-dt / 0.1).exp());
            self.char_pos += self.char_vel * dt;
            // Le SOL FIN (chunks à 25 cm, celui que la collision suit)
            // ne couvre que ±384 m, et son dernier anneau de chunks est
            // rendu en 2 m : au-delà, le sol affiché est celui de
            // l'horizon, plus grossier, et le personnage flottait ou
            // s'enfonçait de plusieurs décimètres. On s'arrête avant.
            // (Gap est ouvert : le sol fin y suit le joueur partout.)
            const WALK_LIMIT: f32 = 384.0 - engine::world::CHUNK_SIZE - 6.0;
            let bounded = engine::world::world_kind() != engine::world::WorldKind::Gap;
            for (p, v) in [
                (&mut self.char_pos.x, &mut self.char_vel.x),
                (&mut self.char_pos.z, &mut self.char_vel.z),
            ] {
                if bounded && p.abs() > WALK_LIMIT {
                    *p = p.clamp(-WALK_LIMIT, WALK_LIMIT);
                    *v = 0.0;
                }
            }
            let speed = self.char_vel.length();

            // Le SOL n'est plus un plan : le personnage ÉPOUSE le
            // terrain — il monte, descend, et ne passe plus au travers.
            // La hauteur RENDUE (couture des frontières comprise) : le
            // personnage marche sur ce que l'œil voit, pas sur la
            // fonction pleine.
            let ground =
                -1.0 + engine::world::terrain_height_render(self.char_pos.x, self.char_pos.z);
            if !self.airborne {
                self.char_pos.y = ground;
            }

            // La GRAVITÉ : elle ronge l'impulsion du saut, le terrain
            // arrête tout. Un peu plus lourde que la Terre — les sauts
            // de jeu qui flottent ont l'air cassés.
            if self.airborne {
                const GRAVITY: f32 = -18.0;
                self.char_vel_y += GRAVITY * dt;
                self.char_pos.y += self.char_vel_y * dt;
                if self.char_pos.y <= ground {
                    self.char_pos.y = ground;
                    self.char_vel_y = 0.0;
                    self.airborne = false;
                }
            }

            // LA COLLISION : le terrain est déjà exact (une fonction le
            // donne), il reste la matière POSÉE dessus — murs, props,
            // troncs. On rassemble le secteur une fois par changement de
            // secteur, on l'interroge à chaque frame.
            const SECTOR: f32 = 16.0;
            let sector = (
                (self.char_pos.x / SECTOR).floor() as i32,
                (self.char_pos.z / SECTOR).floor() as i32,
            );
            if sector != self.collision_sector {
                self.collision_sector = sector;
                // Le rayon couvre le secteur ET de quoi voir venir
                // l'obstacle du secteur suivant.
                self.collision = self
                    .raytracer
                    .collision_around(self.char_pos, SECTOR * 1.5);
            }
            let capsule = engine::collide::Capsule {
                foot: self.char_pos,
                height: 1.8, // Ch36 : 1,8 m
                radius: 0.35,
            };
            let push = self.collision.resolve(&capsule);
            self.char_pos += push;
            // Repoussé de côté : la part de vitesse qui rentrait dans le
            // mur ne sert plus à rien, et la garder ferait vibrer la
            // pose contre lui (et le blendspace annoncerait une marche
            // que les pieds ne font pas). On la retire, le reste glisse
            // le long du mur.
            if push.length_squared() > 1e-8 {
                let n = push.normalize();
                self.char_vel -= n * self.char_vel.dot(n).min(0.0);
                // Repoussé vers le HAUT en tombant : on a atterri sur
                // quelque chose plutôt que sur le terrain.
                if push.y > 0.0 && self.airborne && self.char_vel_y < 0.0 {
                    self.char_vel_y = 0.0;
                    self.airborne = false;
                }
            }
            // Le sol de référence reste le TERRAIN : chaque frame on y
            // retombe puis la collision nous en ressort. Conséquence
            // assumée : sortir d'une plateforme fait redescendre d'un
            // coup au lieu de tomber. Une vraie chute demanderait de
            // garder la hauteur d'appui d'une frame à l'autre.
            if dir != glam::Vec3::ZERO {
                // Le cap le plus court, lissé (≈ 90 % du chemin en 0,2 s).
                let target = dir.x.atan2(dir.z);
                let mut delta = target - self.char_yaw;
                while delta > std::f32::consts::PI {
                    delta -= std::f32::consts::TAU;
                }
                while delta < -std::f32::consts::PI {
                    delta += std::f32::consts::TAU;
                }
                self.char_yaw += delta * (1.0 - (-12.0 * dt).exp());
            }
            self.raytracer.drive_character(
                glam::Mat4::from_translation(self.char_pos)
                    * glam::Mat4::from_rotation_y(self.char_yaw),
                gait,
                speed,
                dt,
            );

            // La caméra d'épaule : elle orbite autour de la tête (souris,
            // bouton droit), à distance réglable (molette), jamais sous
            // le TERRAIN (15 cm de marge, comme l'ancien plan).
            let look = glam::Vec3::new(
                self.pitch.cos() * self.yaw.sin(),
                self.pitch.sin(),
                -self.pitch.cos() * self.yaw.cos(),
            );
            let head = self.char_pos + glam::Vec3::new(0.0, 1.7, 0.0);
            let mut eye = head - look * self.cam_dist;
            eye.y = eye
                .y
                .max(-0.85 + engine::world::terrain_height_render(eye.x, eye.z));
            self.camera.eye = eye;
            self.camera.target = head;
        }
        // (Le moteur encode et soumet la frame lui-même.)
        self.raytracer.render(
            &self.gpu,
            &view,
            &self.camera,
            self.anim_time,
            false, // pas d'accumulation : la scène vit en continu
        );

        self.window.pre_present_notify();
        self.gpu.queue.present(frame);

        // Le thermomètre : temps moyen par image, rafraîchi 2× par seconde.
        self.frames += 1;
        let elapsed = self.last_report.elapsed();
        if elapsed.as_secs_f32() >= 0.5 {
            let ms = elapsed.as_secs_f32() * 1000.0 / self.frames as f32;
            // Les raccourcis ne vivent plus ici (ils encombraient) —
            // seuls les états NON par défaut se signalent.
            let mode = if self.raytracer.restir_temporal {
                ""
            } else {
                " — ReSTIR OFF (R pour rallumer)"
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
                    let preset = match mode {
                        DlssMode::RayReconstruction => {
                            format!(" {}", self.raytracer.dlss_preset().label())
                        }
                        _ => String::new(),
                    };
                    format!(
                        " — DLSS {name}{preset} {rw}x{rh}→{}x{}",
                        self.config.width, self.config.height
                    )
                }
            };
            // La position et le chunk DU PERSONNAGE : la boussole du joueur.
            let eye = self.char_pos;
            let (cx, cz) = (
                (eye.x / engine::world::CHUNK_SIZE).floor() as i32,
                (eye.z / engine::world::CHUNK_SIZE).floor() as i32,
            );
            let cache = if self.raytracer.radiance_cache {
                ""
            } else {
                " — cache OFF (C pour rallumer)"
            };
            // Les chronos GPU par passe : où passent les millisecondes.
            // La lecture SYNCHRONISE le GPU — 2× par seconde, invisible.
            let passes = self
                .raytracer
                .read_pass_timings(&self.gpu.device)
                .map(|p| {
                    format!(
                        " — GPU noyau {:.1} + spat {:.1} + dup {:.1} + dlss {:.1} ms",
                        p[2], p[3], p[0], p[4]
                    )
                })
                .unwrap_or_default();
            self.window.set_title(&format!(
                "rayon — ({:.0}, {:.0}) chunk ({cx}, {cz}){view} — {ms:.1} ms/image \
                 ({:.0} fps){passes}{dlss}{mode}{cache}",
                eye.x,
                eye.z,
                1000.0 / ms
            ));
            self.frames = 0;
            self.last_report = std::time::Instant::now();
        }
    }
}
