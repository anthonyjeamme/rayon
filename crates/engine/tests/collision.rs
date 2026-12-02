//! La géométrie de COLLISION, mesurée sur le vrai monde.
//!
//! Les tests unitaires de `engine::collide` prouvent que la capsule
//! repousse juste ; ils ne disent rien de ce qu'on lui donne à repousser.
//! C'est ce que ces tests-là vérifient : que `collision_around` trouve
//! vraiment des murs là où il y en a, et rien là où il n'y en a pas.
//!
//! Ils demandent un GPU (le monde n'existe qu'une fois le raytracer
//! construit et une frame rendue — c'est le rendu qui décide de la
//! résidence des chunks).

use engine::camera::Camera;
use engine::collide::Capsule;
use engine::gpu::GpuContext;
use engine::raytracer::RayTracer;

/// Construit un raytracer, rend UNE frame (pour peupler la résidence) et
/// le rend à l'appelant.
fn monde_pret(gpu: &GpuContext) -> RayTracer {
    let mut rt = RayTracer::new(
        &gpu.device,
        &gpu.queue,
        wgpu::TextureFormat::Rgba8UnormSrgb,
        320,
        180,
    );
    let target = gpu.device.create_texture(&wgpu::TextureDescriptor {
        label: Some("cible collision"),
        size: wgpu::Extent3d {
            width: 320,
            height: 180,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&Default::default());
    let mut encoder = gpu
        .device
        .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: None });
    rt.render(gpu, &mut encoder, &view, &Camera::default_orbit(), 0.0, false);
    gpu.queue.submit([encoder.finish()]);
    let _ = gpu.device.poll(wgpu::PollType::Wait);
    rt
}

/// LE test qui manquait : la collection trouve-t-elle de la matière là où
/// le monde en pose ?
///
/// Le mur historique est posé en (3, −6,5) face au spawn. Un personnage
/// planté dedans doit être repoussé ; le même à trente mètres de là ne
/// doit pas bouger d'un pouce.
#[test]
fn les_murs_arretent_le_personnage() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let rt = monde_pret(&gpu);
    let mur = glam::Vec3::new(3.0, -1.0, -6.5);
    let monde = rt.collision_around(mur, 24.0);
    eprintln!(
        "collision autour du mur : {} triangles",
        monde.triangle_count()
    );
    assert!(
        !monde.is_empty(),
        "aucune géométrie de collision autour du mur historique — \
         la collecte ne trouve pas les instances de bâtiment"
    );
    // Le pivot du mur : on est forcément dans la matière ou tout contre.
    let dedans = Capsule {
        foot: mur,
        height: 2.4,
        radius: 0.35,
    };
    let push = monde.resolve(&dedans);
    assert!(
        push.length() > 1e-4,
        "planté au pivot du mur et pourtant libre : {push:?}"
    );
    assert!(push.is_finite(), "poussée non finie : {push:?}");
}

/// Le contrepoint, et le vrai risque d'une collision : bloquer là où il
/// n'y a rien. Le spawn est dégagé (c'est pour ça qu'il est là).
#[test]
fn le_spawn_reste_libre() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let rt = monde_pret(&gpu);
    let spawn = glam::Vec3::from(engine::raytracer::CHARACTER_SPAWN);
    let monde = rt.collision_around(spawn, 24.0);
    let debout = Capsule {
        foot: spawn,
        height: 2.4,
        radius: 0.35,
    };
    assert_eq!(
        monde.resolve(&debout),
        glam::Vec3::ZERO,
        "le spawn devrait être dégagé ({} triangles autour)",
        monde.triangle_count()
    );
}

/// Diagnostic : la CARTE de ce qui bloque autour du mur historique, et
/// le prix de la collecte.
///
/// Une carte plutôt qu'un transect : un mur est une ligne, un transect la
/// rate ou la touche selon l'angle, et on conclut faux dans les deux cas.
/// `cargo test -p engine --release --test collision -- --ignored dump_collision --nocapture`
#[test]
#[ignore]
fn dump_collision() {
    let gpu = pollster::block_on(GpuContext::new(false)).expect("connexion GPU");
    let rt = monde_pret(&gpu);
    let centre = glam::Vec3::new(3.0, -1.0, -6.5);

    let t0 = std::time::Instant::now();
    let monde = rt.collision_around(centre, 24.0);
    let collecte = t0.elapsed();
    eprintln!(
        "=== autour du mur historique (3, −6,5) : {} triangles, collectés en {:.1} ms ===",
        monde.triangle_count(),
        collecte.as_secs_f64() * 1000.0
    );

    // Une carte de 41 × 21 cases de 50 cm : « # » = la capsule y est
    // repoussée, « . » = elle passe.
    let (pas, demi_x, demi_z) = (0.5f32, 20i32, 10i32);
    let t1 = std::time::Instant::now();
    let mut bloques = 0usize;
    let mut lignes = Vec::new();
    for iz in -demi_z..=demi_z {
        let mut ligne = String::new();
        for ix in -demi_x..=demi_x {
            let p = centre + glam::Vec3::new(ix as f32 * pas, 0.0, iz as f32 * pas);
            let push = monde.resolve(&Capsule {
                foot: p,
                height: 2.4,
                radius: 0.35,
            });
            let bloque = push.length() > 1e-4;
            bloques += bloque as usize;
            ligne.push(if bloque { '#' } else { '.' });
        }
        lignes.push(ligne);
    }
    let cases = (2 * demi_x + 1) as usize * (2 * demi_z + 1) as usize;
    for (i, l) in lignes.iter().enumerate() {
        eprintln!("  {:+5.1} {l}", (i as i32 - demi_z) as f32 * pas);
    }
    eprintln!(
        "  {bloques} / {cases} cases bloquées ; {:.1} µs par test de capsule",
        t1.elapsed().as_secs_f64() * 1e6 / cases as f64
    );
    assert!(
        bloques > 0,
        "le mur ne bloque nulle part dans un carré de 20 × 10 m autour de lui"
    );
}
