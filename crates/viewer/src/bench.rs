//! Banc de mesure : le coût réel d'une frame du path tracer, hors écran.
//!
//! `cargo run -p viewer -- --bench 2560x1417 [--dlss off|sr|rr]
//!     [--dlss-preset ultra|performance|balanced|quality|dlaa]
//!     [--bounces N] [--ris N] [--no-validation] [--variants] [--presets]`
//!
//! Rend un lot de frames comme le ferait la fenêtre (temps qui avance,
//! donc skinning + rebuild BLAS/TLAS + upload à chaque frame), avec les
//! MÊMES réglages que la fenêtre : ReSTIR temporel et spatial, cache de
//! radiance, DLSS Ray Reconstruction si la machine l'offre. Les chiffres :
//! - le débit réel (ms/frame de bout en bout) ;
//! - le temps CPU par tranche (skinning, envois, BLAS/TLAS, passes,
//!   soumission) ;
//! - le détail GPU par passe (dedup, cache, noyau, spatial, dlss, blas,
//!   tlas, blit).
//! `--variants` rejoue ensuite le banc en coupant UNE chose à la fois
//! (rebonds, candidats RIS, cache, ReSTIR) : la différence avec la ligne
//! de base dit ce que chaque étage du noyau coûte.
//! `--ab-probe BITS` alterne 5 fois la base et la sonde BITS
//! (RayTracer::probe) : l'A/B qui résiste à une charge GPU de fond qui
//! varie pendant le banc.
//! `--presets` mesure chaque profil DLSS tour à tour.
//! `--no-validation` coupe la validation Vulkan (active en build dev).
//! C'est le tableau de bord du sprint de performance : un chiffre avant,
//! un chiffre après, pas d'impression.

use anyhow::Result;

use engine::camera::Camera;
use engine::gpu::GpuContext;
use engine::raytracer::{
    DlssMode, DlssPreset, RayTracer, CPU_COUNT, CPU_NAMES, PASS_COUNT, PASS_NAMES,
};

const WARMUP_FRAMES: u32 = 8;
const MEASURE_FRAMES: u32 = 60;

pub struct Options {
    pub width: u32,
    pub height: u32,
    pub dlss: DlssMode,
    pub preset: DlssPreset,
    /// Le plafond de rebonds (None : le défaut du moteur).
    pub max_bounces: Option<u32>,
    /// Les candidats RIS (None : le défaut du moteur).
    pub ris_candidates: Option<u32>,
    /// Rejouer le banc en coupant un étage du noyau à la fois.
    pub variants: bool,
    /// Mesurer chaque profil DLSS tour à tour.
    pub presets: bool,
    /// A/B alterné contre ces bits de sonde (RayTracer::probe).
    pub ab_probe: Option<u32>,
}

/// Ce qu'une série de frames a mesuré.
struct Measure {
    /// ms/frame de bout en bout.
    frame_ms: f64,
    /// Temps CPU de `render`, par tranche.
    cpu: [f64; CPU_COUNT],
    /// Temps CPU de la soumission de la frame au pilote.
    submit_ms: f64,
    /// Temps GPU par passe (None : pas de TIMESTAMP_QUERY).
    gpu: Option<[f64; PASS_COUNT]>,
}

pub fn run(opts: Options) -> Result<()> {
    let Options { width, height, dlss, .. } = opts;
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
    if let Some(b) = opts.max_bounces {
        raytracer.max_bounces = b;
    }
    if let Some(r) = opts.ris_candidates {
        raytracer.ris_candidates = r;
    }
    raytracer.set_dlss_preset(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), opts.preset);
    let got = raytracer.set_dlss_mode(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), dlss);
    let (rw, rh) = raytracer.render_resolution();
    let validation = if std::env::var("WGPU_VALIDATION").as_deref() == Ok("0") {
        "coupée"
    } else if cfg!(debug_assertions) {
        "active"
    } else {
        "absente (release)"
    };
    println!(
        "bench {width}x{height} — DLSS {got:?} {}, rendu interne {rw}x{rh}, \
         {} rebonds, {} candidats RIS, validation Vulkan {validation}",
        opts.preset.label(),
        raytracer.max_bounces,
        raytracer.ris_candidates,
    );

    // Le temps de scène continue d'une série à l'autre.
    let mut clock = 0u32;
    let base = measure(&gpu, &mut raytracer, &view, &camera, &mut clock)?;
    println!(
        "  débit : {:.2} ms/frame ({:.1} fps)",
        base.frame_ms,
        1000.0 / base.frame_ms
    );
    let cpu_total: f64 = base.cpu.iter().sum::<f64>() + base.submit_ms;
    println!("  CPU par frame : {cpu_total:.2} ms");
    for (name, ms) in CPU_NAMES.iter().zip(base.cpu) {
        println!("    CPU {name:<11}: {ms:.2} ms");
    }
    println!("    CPU {:<11}: {:.2} ms", "soumission", base.submit_ms);
    match base.gpu {
        None => println!("  chronos GPU indisponibles (pas de TIMESTAMP_QUERY)"),
        Some(g) => {
            for (name, ms) in PASS_NAMES.iter().zip(g) {
                println!("  GPU {name:<8}: {ms:.2} ms");
            }
            println!("  GPU total : {:.2} ms", g.iter().sum::<f64>());
        }
    }

    if opts.presets && got == DlssMode::RayReconstruction {
        println!("  profils DLSS (rendu interne : débit, noyau, dlss) :");
        for preset in DlssPreset::ALL {
            raytracer.set_dlss_preset(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), preset);
            let (rw, rh) = raytracer.render_resolution();
            let m = measure(&gpu, &mut raytracer, &view, &camera, &mut clock)?;
            let g = m.gpu.unwrap_or([0.0; PASS_COUNT]);
            println!(
                "    {:<12} {rw}x{rh} : débit {:.2} ms ({:.1} fps), noyau {:.2}, dlss {:.2}",
                preset.label(),
                m.frame_ms,
                1000.0 / m.frame_ms,
                g[2],
                g[4]
            );
        }
        raytracer.set_dlss_preset(&gpu.device, &gpu.queue, gpu.dlss.as_ref(), opts.preset);
    }

    if let Some(bits) = opts.ab_probe {
        println!("  A/B alterné, sonde {bits} (débit / noyau) :");
        let mut sums = [[0.0f64; 2]; 2];
        const ROUNDS: usize = 5;
        for round in 0..ROUNDS {
            for (side, probe) in [0u32, bits].into_iter().enumerate() {
                raytracer.probe = probe;
                let m = measure(&gpu, &mut raytracer, &view, &camera, &mut clock)?;
                let kernel = m.gpu.map_or(0.0, |g| g[2]);
                sums[side][0] += m.frame_ms;
                sums[side][1] += kernel;
                println!(
                    "    tour {round} sonde {probe:>3} : {:.2} ms / {kernel:.2} ms",
                    m.frame_ms
                );
            }
        }
        raytracer.probe = 0;
        let n = ROUNDS as f64;
        println!(
            "    moyenne base : {:.2} ms / {:.2} ms — sonde : {:.2} ms / {:.2} ms",
            sums[0][0] / n,
            sums[0][1] / n,
            sums[1][0] / n,
            sums[1][1] / n
        );
    }

    if opts.variants {
        // Une chose coupée à la fois ; chaque variante rétablit l'état
        // de base en sortant. Le noyau (indice 2) porte la différence.
        println!("  variantes (noyau GPU / débit, écart du noyau à la base) :");
        let base_kernel = base.gpu.map_or(0.0, |g| g[2]);
        let mut variant = |name: &str,
                           raytracer: &mut RayTracer,
                           set: &dyn Fn(&mut RayTracer),
                           unset: &dyn Fn(&mut RayTracer)|
         -> Result<()> {
            set(raytracer);
            let m = measure(&gpu, raytracer, &view, &camera, &mut clock)?;
            unset(raytracer);
            let kernel = m.gpu.map_or(0.0, |g| g[2]);
            println!(
                "    {name:<28}: noyau {kernel:6.2} ms ({:+.2}) — débit {:.2} ms",
                kernel - base_kernel,
                m.frame_ms
            );
            Ok(())
        };
        let bounces = raytracer.max_bounces;
        let ris = raytracer.ris_candidates;
        for b in [1u32, 2, 3, 4] {
            variant(
                &format!("{b} rebond(s) au lieu de {bounces}"),
                &mut raytracer,
                &|r| r.max_bounces = b,
                &|r| r.max_bounces = bounces,
            )?;
        }
        for c in [1u32, 3] {
            variant(
                &format!("{c} candidat(s) RIS au lieu de {ris}"),
                &mut raytracer,
                &|r| r.ris_candidates = c,
                &|r| r.ris_candidates = ris,
            )?;
        }
        variant(
            "sans cache de radiance",
            &mut raytracer,
            &|r| r.radiance_cache = false,
            &|r| r.radiance_cache = true,
        )?;
        variant(
            "sans ReSTIR spatial",
            &mut raytracer,
            &|r| r.restir_spatial = false,
            &|r| r.restir_spatial = true,
        )?;
        variant(
            "sans ReSTIR (temporel+spatial)",
            &mut raytracer,
            &|r| r.restir_temporal = false,
            &|r| r.restir_temporal = true,
        )?;
        for (name, bits) in [
            ("sonde : rebond borné à 50 m", 1u32),
            ("sonde : arrêt après le rayon", 2),
            ("sonde : soleil borné à 50 m", 4),
            ("sonde : arrêt avant le cache", 16),
            ("sonde : sans dépôt d'entretien", 8),
            ("sonde : cache toujours mûr", 32),
            ("sonde : arrêt si spéculaire", 64),
            ("cache sans critère de rugosité", 128),
            ("sonde : mûr + arrêt spéculaire", 96),
        ] {
            variant(name, &mut raytracer, &|r| r.probe = bits, &|r| r.probe = 0)?;
        }
        variant(
            "sans soleil",
            &mut raytracer,
            &|r| r.sun_enabled = false,
            &|r| r.sun_enabled = true,
        )?;
    }
    Ok(())
}

/// Une série : échauffement, puis le débit (frames enchaînées sans
/// synchronisation, comme en jeu), puis le détail GPU (une lecture
/// bloquante des chronos par frame, d'où une boucle À PART qui ne fausse
/// pas le débit).
fn measure(
    gpu: &GpuContext,
    raytracer: &mut RayTracer,
    view: &wgpu::TextureView,
    camera: &Camera,
    clock: &mut u32,
) -> Result<Measure> {
    let mut frame = |raytracer: &mut RayTracer, cpu: Option<(&mut [f64; CPU_COUNT], &mut f64)>| {
        let mut encoder = gpu
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
        // Le temps avance : la scène est re-skinnée et les BLAS/TLAS
        // reconstruits à chaque frame, comme dans la fenêtre.
        raytracer.render(gpu, &mut encoder, view, camera, *clock as f32 / 60.0, false);
        *clock += 1;
        let t0 = std::time::Instant::now();
        gpu.queue.submit([encoder.finish()]);
        if let Some((cpu, submit)) = cpu {
            *submit += t0.elapsed().as_secs_f64() * 1000.0;
            for (acc, ms) in cpu.iter_mut().zip(raytracer.cpu_timings()) {
                *acc += ms as f64;
            }
        }
    };

    for _ in 0..WARMUP_FRAMES {
        frame(raytracer, None);
    }
    gpu.device.poll(wgpu::PollType::Wait)?;

    let mut cpu = [0.0f64; CPU_COUNT];
    let mut submit_ms = 0.0f64;
    let start = std::time::Instant::now();
    for _ in 0..MEASURE_FRAMES {
        frame(raytracer, Some((&mut cpu, &mut submit_ms)));
    }
    gpu.device.poll(wgpu::PollType::Wait)?;
    let n = MEASURE_FRAMES as f64;
    let frame_ms = start.elapsed().as_secs_f64() * 1000.0 / n;
    for c in &mut cpu {
        *c /= n;
    }
    submit_ms /= n;

    let mut sum = [0.0f64; PASS_COUNT];
    let mut read = 0u32;
    for _ in 0..MEASURE_FRAMES {
        frame(raytracer, None);
        if let Some(t) = raytracer.read_pass_timings(&gpu.device) {
            for p in 0..PASS_COUNT {
                sum[p] += t[p] as f64;
            }
            read += 1;
        }
    }
    let gpu_ms = (read > 0).then(|| sum.map(|s| s / read as f64));
    Ok(Measure {
        frame_ms,
        cpu,
        submit_ms,
        gpu: gpu_ms,
    })
}
