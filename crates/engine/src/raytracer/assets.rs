//! Le CHARGEMENT des assets : modèles skinnés et leurs clips, cartes du
//! mur de briques, ruine industrielle et ses niveaux fabriqués, herbe,
//! ciel, table d'énergie GGX — et le tableau de textures commun.
//!
//! Tout est optionnel : un asset absent se signale et laisse un trou,
//! jamais un plantage (les modèles sont trop lourds pour git).

use super::scene::{BrickMaps, Triangle, TREE_LODS};

/// Ce que le chargement livre à `RayTracer::new` : les maillages encore
/// côté CPU, et les ressources GPU déjà montées (textures, ciel, LUT).
pub(crate) struct Assets {
    pub(crate) models: Vec<crate::skinned::SkinnedModel>,
    pub(crate) character_clips: Option<[usize; 4]>,
    pub(crate) brick: BrickMaps,
    pub(crate) brick_height: crate::displace::HeightMap,
    /// Les cartes du SOL (prairie) — le même trio couleur/relief/rugosité.
    pub(crate) ground: BrickMaps,
    /// Sa carte de DÉPLACEMENT (CPU) : cuite dans le terrain fin.
    pub(crate) ground_disp: crate::displace::HeightMap,
    /// Le second matériau du sol, la TERRE — mélangée par pixel.
    pub(crate) dirt: BrickMaps,
    /// La hiérarchie d'amas du bâtiment (Nanite) : un BLAS par amas,
    /// la coupe se choisit par œil à chaque frame. Vide si l'asset
    /// manque.
    pub(crate) building_dag: crate::mesh::ClusterDag,
    /// La soupe BRUTE du bâtiment, en espace local — la géométrie de
    /// COLLISION, prise avant que le DAG ne la découpe. Elle vient d'ici
    /// et pas du DAG parce qu'une collision ne doit dépendre d'aucun
    /// niveau de détail : le rendu en choisit un par distance et par
    /// frame, on traverserait un mur selon l'endroit d'où on le regarde.
    pub(crate) building_mesh: Vec<Triangle>,
    pub(crate) flora: Vec<Vec<Triangle>>,
    /// Les indices de flore admis en PRAIRIE (les brins, pas les
    /// nappes denses qui s'auto-ombrent en noir).
    pub(crate) prairie_variants: Vec<u32>,
    pub(crate) tree_lods: Vec<Vec<Triangle>>,
    /// La scène invitée (RAYON_SCENE), déjà en espace scène.
    pub(crate) scene: Vec<Triangle>,
    /// Ses LAMPES (KHR_lights_punctual → petits panneaux), en espace
    /// scène elles aussi — la pose les transformera à l'assemblage.
    pub(crate) scene_lights: Vec<crate::raytracer::QuadLight>,
    pub(crate) base_color_view: wgpu::TextureView,
    pub(crate) data_view: wgpu::TextureView,
    pub(crate) base_sampler: wgpu::Sampler,
    pub(crate) energy_lut_view: wgpu::TextureView,
    pub(crate) sky_view: wgpu::TextureView,
    pub(crate) sky_textured: bool,
}

pub(crate) fn load(device: &wgpu::Device, queue: &wgpu::Queue) -> Assets {
    // Les modèles de l'utilisateur, trop lourds pour git : chargés
    // depuis le disque s'ils sont là, ignorés (en le disant) sinon.
    // Espace LOCAL (pieds à l'origine) : ce sont les instances du
    // TLAS qui posent chaque personnage dans la pièce.
    let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../assets/");
    let load = |file: &str, height: f32, albedo: [f32; 3]| {
        match std::fs::read(format!("{root}{file}")) {
            Ok(bytes) => match crate::skinned::SkinnedModel::from_glb(
                &bytes,
                height,
                albedo,
                glam::Vec3::ZERO,
                0.0, // les exports Mixamo regardent déjà +Z
            ) {
                Ok(model) => Some(model),
                Err(err) => {
                    log::warn!("{file} illisible : {err:#}");
                    None
                }
            },
            Err(_) => {
                log::warn!("assets/{file} absent — scène sans lui");
                None
            }
        }
    };
    let mut models = Vec::new();
    let mut character_clips = None;
    if let Some(mut m) = load("Alien.glb", 2.4, [0.55, 0.80, 0.50]) {
        // Les clips du PERSONNAGE : téléchargés pour le rig de
        // l'alien (mixamorig1), un fichier par mouvement, recalés
        // par le nom des os. La playlist repos → marche → course
        // reste le défaut DÉTERMINISTE (tests, captures) ; le
        // contrôleur du viewer la remplace au premier drive_character.
        let mut clips = Vec::new();
        for file in ["idle.glb", "walking.glb", "running.glb", "falling_idle.glb"] {
            match std::fs::read(format!("{root}character/{file}")) {
                Ok(bytes) => match m.add_clip_from_glb(&bytes) {
                    Ok(id) => clips.push(id),
                    Err(err) => log::warn!("character/{file} : {err:#}"),
                },
                Err(_) => log::warn!("assets/character/{file} absent"),
            }
        }
        if let [idle, walk, run, fall] = clips[..] {
            m.set_playlist(vec![(idle, 5.0), (walk, 4.0), (run, 3.0)], 0.4);
            // Repos, marche et course partagent leur PHASE : sans ça,
            // fondre une foulée de 1,1 s dans une de 0,7 s mélange deux
            // cycles décorrélés et les pieds patinent. La chute n'a pas de
            // foulée, elle reste dehors. (Sans effet sur la playlist
            // ci-dessus, qui reste pure fonction du temps ; le contrôleur
            // repose le même groupe avec son arbre de locomotion.)
            m.set_sync_group(&[idle, walk, run]);
            character_clips = Some([idle, walk, run, fall]);
        }
        models.push(m);
    }
    // Le tableau de textures de la scène : TOUTES les images de tous
    // les modèles (base color ET émissives), redimensionnées à une
    // taille commune (contrainte d'un texture array — et 4096² ×
    // RGBA8 = 64 Mo la couche, 2048² en coûte 16). Chaque matériau
    // apprend ses couches, que ses triangles annonceront au shader.
    // En mode SCÈNE (le Bistro : ~140 couches à lui seul), tout le
    // tableau descend à 1024² — 170 couches de 2048² ne tiennent pas
    // en VRAM à côté de la géométrie.
    let scene_path = std::env::var("RAYON_SCENE").ok().filter(|v| !v.is_empty());
    // Le BANC de displacement ne charge que deux matériaux (la brique
    // des murs, le contreplaqué des barrières) : il garde les 2048²,
    // c'est justement la finesse qu'on vient regarder.
    let texture_dim: u32 = if scene_path.as_deref().is_some_and(|p| p != "displace") {
        1024
    } else {
        2048
    };
    let mut layers: Vec<Vec<u8>> = Vec::new();
    for m in models.iter_mut() {
        let mut image_layer: Vec<f32> = Vec::with_capacity(m.images.len());
        for (w, h, data) in &m.images {
            let img = image::RgbaImage::from_raw(*w, *h, data.clone())
                .expect("image décodée incohérente");
            let resized = if (*w, *h) == (texture_dim, texture_dim) {
                img
            } else {
                image::imageops::resize(
                    &img,
                    texture_dim,
                    texture_dim,
                    image::imageops::FilterType::Triangle,
                )
            };
            layers.push(resized.into_raw());
            image_layer.push(layers.len() as f32); // couche + 1
        }
        m.material_layers = m
            .materials
            .iter()
            .map(|mat| {
                (
                    mat.base_image.map_or(0.0, |i| image_layer[i]),
                    mat.emissive_image.map_or(0.0, |i| image_layer[i]),
                    mat.normal_image.map_or(0.0, |i| image_layer[i]),
                    mat.rough_image.map_or(0.0, |i| image_layer[i]),
                )
            })
            .collect();
    }

    // Les cartes du mur de briques : couleur, RELIEF (normal map) et
    // rugosité. Les deux dernières ne sont PAS des couleurs mais des
    // données — d'où la seconde vue linéaire du tableau, plus bas.
    let mut load_map = |file: &str| -> f32 {
        let path = format!("{root}bricks_wall/bricks_wall_07_{file}_2k.png");
        match image::open(&path) {
            Ok(img) => {
                let rgba = img.to_rgba8();
                let (w, h) = rgba.dimensions();
                let resized = if (w, h) == (texture_dim, texture_dim) {
                    rgba
                } else {
                    image::imageops::resize(
                        &rgba,
                        texture_dim,
                        texture_dim,
                        image::imageops::FilterType::Triangle,
                    )
                };
                layers.push(resized.into_raw());
                layers.len() as f32
            }
            Err(_) => {
                log::warn!("carte {file} du mur de briques absente — mur uni");
                0.0
            }
        }
    };
    // normal_gl : convention OpenGL (Y vers le haut), celle du shader.
    let brick = BrickMaps {
        base: load_map("baseColor"),
        normal: load_map("normal_gl"),
        roughness: load_map("roughness"),
    };
    // La géométrie du mur porte déjà les briques (displacement) : sa
    // carte de relief ne doit garder que le grain plus fin que la
    // maille, sinon le relief compte double. L'atténuation est CUITE
    // dans la couche (interpolation vers la normale plate) — le
    // shader, lui, applique toutes les cartes à pleine force, celle
    // qu'attendent les normal maps des personnages.
    if brick.normal > 0.0 {
        const BRICK_NORMAL_STRENGTH: f32 = 0.4;
        let layer = &mut layers[brick.normal as usize - 1];
        for px in layer.chunks_exact_mut(4) {
            px[0] = (128.0 + (px[0] as f32 - 128.0) * BRICK_NORMAL_STRENGTH) as u8;
            px[1] = (128.0 + (px[1] as f32 - 128.0) * BRICK_NORMAL_STRENGTH) as u8;
            px[2] = (255.0 + (px[2] as f32 - 255.0) * BRICK_NORMAL_STRENGTH) as u8;
        }
    }
    // La carte de HAUTEURS, elle, reste côté CPU : c'est nous qui
    // plaçons les sommets du mur, le GPU n'en voit que le résultat.
    let brick_height = match image::open(format!(
        "{root}bricks_wall/bricks_wall_07_height_2k.png"
    )) {
        Ok(img) => crate::displace::HeightMap::from_image(&img),
        Err(_) => {
            log::warn!("carte de hauteurs absente — mur du fond plat");
            crate::displace::HeightMap::flat()
        }
    };

    // La RUINE INDUSTRIELLE (Megascans, assets/buildings) : un
    // maillage glTF statique + ses cartes Base/Normal/ORM. Les
    // textures rejoignent le tableau commun ; l'ORM ne livre que sa
    // rugosité (canal G) répliquée en niveaux de gris — le format
    // que le shader lit déjà pour le mur de briques.
    let building = {
        let dir = format!("{root}buildings/industrial_brickruin");
        let mut tex = |file: &str, gray_from_g: bool| -> f32 {
            match image::open(format!("{dir}/Textures/{file}")) {
                Ok(img) => {
                    let mut rgba = img.to_rgba8();
                    if gray_from_g {
                        for px in rgba.pixels_mut() {
                            let g = px.0[1];
                            px.0 = [g, g, g, 255];
                        }
                    }
                    let resized = image::imageops::resize(
                        &rgba,
                        texture_dim,
                        texture_dim,
                        image::imageops::FilterType::Triangle,
                    );
                    layers.push(resized.into_raw());
                    layers.len() as f32
                }
                Err(_) => {
                    log::warn!("buildings : {file} absente");
                    0.0
                }
            }
        };
        let base = tex("T_vdcjcfx_2k_B.png", false);
        let normal = tex("T_vdcjcfx_2k_N.png", false);
        let rough = tex("T_vdcjcfx_2k_ORM.png", true);
        match crate::mesh::load_gltf_static(
            &format!("{dir}/SM_vdcjcfx_tier_2.gltf"),
            base,
            normal,
            rough,
        ) {
            Ok(tris) => {
                log::info!("ruine industrielle : {} triangles", tris.len());
                tris
            }
            Err(err) => {
                log::warn!("ruine industrielle non chargée : {err:#}");
                Vec::new()
            }
        }
    };

    // L'HERBE (Megascans, assets/nature) : 8 variantes de bouquets,
    // niveau de détail LOD2 (~800 triangles le bouquet — le budget
    // qui laisse vivre l'oracle brute force). La couleur B-O porte
    // l'OPACITÉ des brins en alpha ; la rugosité vient du canal G
    // de l'ORT.
    let flora = {
        let dir = format!("{root}nature/grass");
        let mut tex = |file: &str, gray_from_g: bool| -> f32 {
            match image::open(format!("{dir}/Textures/{file}")) {
                Ok(img) => {
                    let mut rgba = img.to_rgba8();
                    if gray_from_g {
                        for px in rgba.pixels_mut() {
                            let g = px.0[1];
                            px.0 = [g, g, g, 255];
                        }
                    }
                    let resized = image::imageops::resize(
                        &rgba,
                        texture_dim,
                        texture_dim,
                        image::imageops::FilterType::Triangle,
                    );
                    layers.push(resized.into_raw());
                    layers.len() as f32
                }
                Err(_) => {
                    log::warn!("nature : {file} absente");
                    0.0
                }
            }
        };
        let base = tex("T_vlkhcbxia_4K_B-O.png", false);
        let normal = tex("T_vlkhcbxia_4K_N.png", false);
        let rough = tex("T_vlkhcbxia_4K_ORT.png", true);
        match crate::mesh::load_gltf_variants(
            &format!("{dir}/vlkhcbxia_tier_1.gltf"),
            "_LOD2",
            base,
            normal,
            rough,
        ) {
            Ok(mut vars) => {
                // Le pack est en CENTIMÈTRES et en Z-UP (export
                // Houdini/UE) : posé tel quel, l'herbe de six mètres
                // puis l'herbe COUCHÉE qui traverse le damier — vus
                // sur captures. Redressement (x, y, z) → (x, −z, y),
                // échelle ×0,01, et la base se recale à y = 0 APRÈS
                // la rotation (le recalage du chargeur portait sur le
                // mauvais axe).
                for var in &mut vars {
                    let mut min_y = f32::INFINITY;
                    for t in var.iter_mut() {
                        for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                            *v = [v[0] * 0.01, -v[2] * 0.01, v[1] * 0.01];
                            min_y = min_y.min(v[1]);
                        }
                        for n in [&mut t.n0, &mut t.n1, &mut t.n2] {
                            *n = [n[0], -n[2], n[1]];
                        }
                    }
                    for t in var.iter_mut() {
                        for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                            v[1] -= min_y;
                        }
                    }
                }
                log::info!(
                    "herbe : {} variantes, {} triangles au total",
                    vars.len(),
                    vars.iter().map(|v| v.len()).sum::<usize>()
                );
                vars
            }
            Err(err) => {
                log::warn!("herbe non chargée : {err:#}");
                Vec::new()
            }
        }
    };
    // Les variantes admises en PRAIRIE : celles dont les UV restent
    // dans la moitié gauche de l'atlas — les brins. Les îlots de
    // droite (u > 0,75) sont les NAPPES DENSES du pack : leurs cartons
    // opaques aux rayons d'ombre se croisent et s'ombrent mutuellement
    // en NOIR (sonde probe_herbe_variantes — variantes 1 et 2 chez
    // nous). Le jardin de démo les garde (références des tests).
    let prairie_variants: Vec<u32> = flora
        .iter()
        .enumerate()
        .filter(|(_, tris)| {
            tris.iter()
                .flat_map(|t| [t.uv0[0], t.uv1[0], t.uv2[0]])
                .all(|u| u <= 0.75)
        })
        .map(|(i, _)| i as u32)
        .collect();

    // Le SOL (Megascans wild_grass, assets/textures) : la prairie cesse
    // d'être une couleur plate — couleur, relief et rugosité, en UV
    // planaires monde posés par terrain_patch. Trois cartes utiles du
    // pack ; AO, Cavity, Gloss, Specular, Bump et Displacement ne
    // servent pas à un path tracer (l'occlusion se calcule en vrai).
    let ground = {
        let dir = format!("{root}textures/wild_grass_sfknaeoa_4k");
        let mut tex = |file: &str| -> f32 {
            match image::open(format!("{dir}/{file}")) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    let resized = if rgba.dimensions() == (texture_dim, texture_dim) {
                        rgba
                    } else {
                        image::imageops::resize(
                            &rgba,
                            texture_dim,
                            texture_dim,
                            image::imageops::FilterType::Triangle,
                        )
                    };
                    layers.push(resized.into_raw());
                    layers.len() as f32
                }
                Err(_) => {
                    log::warn!("sol : {file} absente — prairie unie");
                    0.0
                }
            }
        };
        BrickMaps {
            base: tex("Wild_Grass_sfknaeoa_4K_BaseColor.jpg"),
            normal: tex("Wild_Grass_sfknaeoa_4K_Normal.jpg"),
            roughness: tex("Wild_Grass_sfknaeoa_4K_Roughness.jpg"),
        }
    };
    // La carte de DÉPLACEMENT du sol, côté CPU : le niveau fin du
    // terrain (25 cm) cuit ce relief dans ses sommets — le vrai relief
    // sous les pieds, celui que la normal map ne peut que mimer.
    // Réduite à 512² : elle se lit des milliers de fois par chunk.
    let ground_disp = match image::open(format!(
        "{root}textures/wild_grass_sfknaeoa_4k/Wild_Grass_sfknaeoa_4K_Displacement.jpg"
    )) {
        Ok(img) => crate::displace::HeightMap::from_image(
            &image::DynamicImage::ImageLuma16(image::imageops::resize(
                &img.to_luma16(),
                512,
                512,
                image::imageops::FilterType::Triangle,
            )),
        ),
        Err(_) => {
            log::warn!("sol : Displacement absente — terrain fin sans micro-relief");
            crate::displace::HeightMap::flat()
        }
    };

    // La TERRE (Megascans dirt_ground) : le second matériau du sol —
    // le shader mélange herbe et terre PAR PIXEL, au masque de bruit
    // (ground_mask), avec des bords fondus. Même trio de cartes utiles.
    let dirt = {
        let dir = format!("{root}textures/dirt_ground_xdhhefr_4k");
        let mut tex = |file: &str| -> f32 {
            match image::open(format!("{dir}/{file}")) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    let resized = if rgba.dimensions() == (texture_dim, texture_dim) {
                        rgba
                    } else {
                        image::imageops::resize(
                            &rgba,
                            texture_dim,
                            texture_dim,
                            image::imageops::FilterType::Triangle,
                        )
                    };
                    layers.push(resized.into_raw());
                    layers.len() as f32
                }
                Err(_) => {
                    log::warn!("terre : {file} absente — sol tout herbe");
                    0.0
                }
            }
        };
        BrickMaps {
            base: tex("Dirt_Ground_xdhhefr_4K_BaseColor.jpg"),
            normal: tex("Dirt_Ground_xdhhefr_4K_Normal.jpg"),
            roughness: tex("Dirt_Ground_xdhhefr_4K_Roughness.jpg"),
        }
    };

    // L'ARBRE (HighPoly Tree Pack, assets/nature/tree) : un seul modèle,
    // converti du FBX en GLB (FBX2glTF --binary — le buffer embarqué en
    // data-URI d'un .gltf ne se lit pas, appris à la dure), TRONC plein
    // + FEUILLAGE découpé — deux matériaux, chargés par primitive. Le
    // maillage est en Z-up : redressé (x, y, z) → (x, z, −y), base
    // recalée à y = 0.
    let tree_lods = {
        let dir = format!("{root}nature/tree");
        let mut tex = |file: &str| -> f32 {
            match image::open(format!("{dir}/Textures/{file}")) {
                Ok(img) => {
                    let rgba = img.to_rgba8();
                    let resized = if rgba.dimensions() == (texture_dim, texture_dim) {
                        rgba
                    } else {
                        image::imageops::resize(
                            &rgba,
                            texture_dim,
                            texture_dim,
                            image::imageops::FilterType::Triangle,
                        )
                    };
                    layers.push(resized.into_raw());
                    layers.len() as f32
                }
                Err(_) => {
                    log::warn!("arbre : {file} absente");
                    0.0
                }
            }
        };
        let leaf = tex("T_HP_Tree_Leaf.PNG");
        let trunk = tex("T_HP_Tree_Trunk.PNG");
        let trunk_n = tex("T_HP_Tree_Trunk_normal.PNG");
        match crate::mesh::load_gltf_by_material(&format!("{dir}/Model/SM_HP_Tree.glb"), |mat| {
            if mat.is_some_and(|m| m.contains("Leaf")) {
                // 2.0 = feuillage : découpe alpha pour les rayons qui
                // regardent, opaque pour les rayons d'ombre (le
                // compromis sans OMM, comme l'herbe).
                (leaf, 0.0, 0.0, 2.0)
            } else {
                (trunk, trunk_n, 0.0, 0.0)
            }
        }) {
            Ok(mut tris) => {
                let mut min_y = f32::INFINITY;
                for t in &mut tris {
                    for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                        *v = [v[0], v[2], -v[1]];
                        min_y = min_y.min(v[1]);
                    }
                    for n in [&mut t.n0, &mut t.n1, &mut t.n2] {
                        *n = [n[0], n[2], -n[1]];
                    }
                }
                for t in &mut tris {
                    for v in [&mut t.v0, &mut t.v1, &mut t.v2] {
                        v[1] -= min_y;
                    }
                }
                // Les trois NIVEAUX. La décimation par grille rognait
                // les feuilles (UV inchangés sur des sommets déplacés)
                // et tuait les brindilles (triangles fins effondrés) :
                // couronnes de feuilles COUPÉES qui FLOTTAIENT — vu à
                // l'écran. Le feuillage s'éclaircit désormais par
                // ÎLOTS ENTIERS (une feuille disparaît ou reste, jamais
                // déformée) ; seul le BOIS du niveau lointain passe par
                // la grille, caché sous sa couronne.
                let (leaves, wood): (Vec<_>, Vec<_>) =
                    tris.iter().copied().partition(|t| t.alpha_mask > 1.5);
                let mut l1 = wood.clone();
                l1.extend(crate::mesh::thin_foliage(&leaves, 2, 3));
                let mut l2 = crate::mesh::decimate_grid(&wood, 0.5);
                l2.extend(crate::mesh::thin_foliage(&leaves, 1, 3));
                crate::mesh::cluster_reorder(&mut tris);
                crate::mesh::cluster_reorder(&mut l1);
                crate::mesh::cluster_reorder(&mut l2);
                log::info!(
                    "arbre en niveaux : {} / {} / {} triangles",
                    tris.len(),
                    l1.len(),
                    l2.len()
                );
                vec![tris, l1, l2]
            }
            Err(err) => {
                log::warn!("arbre non chargé : {err:#}");
                Vec::new()
            }
        }
    };

    // LE PACK D'ARBRES v1 (Sketchfab, assets/nature/tree_pack_v1_gltf) :
    // dix arbres de 7 à 17 m, feuillage en VRAIES feuilles 3D (pas de
    // cartons alpha). Le pack livre ses arbres MÉLANGÉS dans des
    // tranches par matériau ; mesh::split_tree_pack les rend un par un,
    // pied posé à l'origine (voir sa doc et dump_tree_pack). S'il est
    // là, il REMPLACE l'arbre unique — dix espèces valent mieux qu'une.
    let tree_lods = {
        let path = format!("{root}nature/tree_pack_v1_gltf/scene.gltf");
        if !std::path::Path::new(&path).exists() {
            tree_lods
        } else {
            let mut add = |img: image::RgbaImage| -> f32 {
                let resized = if img.dimensions() == (texture_dim, texture_dim) {
                    img
                } else {
                    image::imageops::resize(
                        &img,
                        texture_dim,
                        texture_dim,
                        image::imageops::FilterType::Triangle,
                    )
                };
                layers.push(resized.into_raw());
                layers.len() as f32
            };
            match crate::mesh::load_gltf_scene(&path, &mut add) {
                Ok((tris, _)) => {
                    let trees = crate::mesh::split_tree_pack(&tris, 300);
                    let mut out = Vec::with_capacity(trees.len() * TREE_LODS);
                    let mut totals = [0usize; TREE_LODS];
                    for (mut tree, wood) in trees {
                        // Les feuilles se déclarent FEUILLAGE (2.0) : le
                        // shader leur donne alors la translucidité à
                        // contre-jour et les garde opaques aux rayons
                        // d'ombre. Sans ça, ces feuilles-ci — de vrais
                        // petits volumes, pas des cartons troués — font
                        // des dessous de couronne NOIRS (vu à l'écran).
                        // Leurs textures n'ont pas de canal alpha : la
                        // découpe ne perce rien, elle ne coûte rien.
                        for t in &mut tree[wood..] {
                            t.alpha_mask = 2.0;
                        }
                        // Les niveaux : le BOIS reste intact (il porte
                        // la silhouette), les FEUILLES s'éclaircissent
                        // par îlots entiers — une feuille disparaît ou
                        // reste, jamais rognée.
                        let (wood_tris, leaves) = tree.split_at(wood);
                        let mut lods = vec![tree.clone()];
                        for (num, den) in [(1u32, 2u32), (1, 4)] {
                            let mut l = wood_tris.to_vec();
                            l.extend(crate::mesh::thin_foliage(leaves, num, den));
                            lods.push(l);
                        }
                        for (i, mut l) in lods.into_iter().enumerate() {
                            crate::mesh::cluster_reorder(&mut l);
                            totals[i] += l.len();
                            out.push(l);
                        }
                    }
                    log::info!(
                        "pack d'arbres : {} espèces × {TREE_LODS} niveaux, \
                         {} / {} / {} triangles au total",
                        out.len() / TREE_LODS,
                        totals[0],
                        totals[1],
                        totals[2]
                    );
                    out
                }
                Err(err) => {
                    log::warn!("pack d'arbres non chargé : {err:#}");
                    tree_lods
                }
            }
        }
    };

    // Le BÂTIMENT vit dans sa HIÉRARCHIE D'AMAS (Nanite v2/v3) : le
    // DAG hors ligne (groupes de ~4 amas → QEM de moitié, frontières
    // verrouillées → re-découpe, niveau après niveau), et c'est TOUT —
    // plus de niveaux précuits. Chaque amas aura son BLAS ; la coupe se
    // choisit PAR ŒIL à chaque frame (mesh::cluster_selected) : un mur
    // fin du côté du joueur, grossier de l'autre, en même temps.
    let building_dag: crate::mesh::ClusterDag = if building.is_empty() {
        crate::mesh::ClusterDag { clusters: Vec::new() }
    } else {
        let dag = crate::mesh::cluster_dag_cached(
            &building,
            128,
            &format!("{root}../target/dag-cache/ruine.dag"),
        );
        let leaves = dag
            .clusters
            .iter()
            .filter(|c| c.info.own_error == 0.0)
            .map(|c| c.tris.len())
            .sum::<usize>();
        let total = dag.clusters.iter().map(|c| c.tris.len()).sum::<usize>();
        log::info!(
            "ruine industrielle : DAG de {} amas, {} triangles cumulés ({} aux feuilles, erreurs ≤ {:.3} m)",
            dag.clusters.len(),
            total,
            leaves,
            dag.clusters
                .iter()
                .map(|c| c.info.own_error)
                .fold(0.0f32, f32::max)
        );
        dag
    };


    // LA SCÈNE INVITÉE (le Bistro, ou tout .gltf) : RAYON_SCENE=bistro
    // ou un chemin. Matériaux et images résolus par
    // mesh::load_gltf_scene ; le raytracer la pose dans la clairière
    // des plaines — résidence pleine seulement, jamais dans les tests.
    let (scene, scene_lights) = match &scene_path {
        None => (Vec::new(), Vec::new()),
        // LE BANC DE DISPLACEMENT : pas un fichier, un CUBE fabriqué —
        // six quads passés au module `displace`, qui cuit le relief de
        // la carte de hauteur dans les sommets. C'est notre algorithme
        // actuel, mis à nu : une table d'expérience où l'objet mesuré
        // est seul à l'écran (voir docs/displacement.md).
        Some(p) if p == "displace" => (displacement_bench(root, &mut layers, texture_dim), Vec::new()),
        Some(p) => {
            let path = if p == "bistro" || p == "1" {
                format!("{root}bistro/bistro.gltf")
            } else {
                p.clone()
            };
            let mut add = |img: image::RgbaImage| -> f32 {
                let resized = if img.dimensions() == (texture_dim, texture_dim) {
                    img
                } else {
                    image::imageops::resize(
                        &img,
                        texture_dim,
                        texture_dim,
                        image::imageops::FilterType::Triangle,
                    )
                };
                layers.push(resized.into_raw());
                layers.len() as f32
            };
            match crate::mesh::load_gltf_scene(&path, &mut add) {
                Ok((mut tris, lights)) => {
                    crate::mesh::cluster_reorder(&mut tris);
                    log::info!(
                        "scène {path} : {} triangles, {} lampes, {} couches au total",
                        tris.len(),
                        lights.len(),
                        layers.len()
                    );
                    (tris, lights)
                }
                Err(err) => {
                    log::warn!("scène non chargée : {err:#}");
                    (Vec::new(), Vec::new())
                }
            }
        }
    };

    // Le tableau de textures : une couche par image, toutes à la même
    // taille. Sans modèle : une couche blanche 1×1 (le layout exige
    // que quelque chose soit lié).
    let (layer_dim, layer_count) = if layers.is_empty() {
        (1u32, 1u32)
    } else {
        (texture_dim, layers.len() as u32)
    };
    // Les MIPMAPS : 6 niveaux (1024 → 32) moyennés 2×2 au chargement.
    // Sans eux, chaque texel lointain lisait un point incohérent de la
    // carte pleine résolution — le speckle scintillant du sol et des
    // murs, et un cache texture qui s'effondrait (×13 mesuré, d'où le
    // fondu de distance du sol — les mips sont le vrai remède).
    let mip_levels = if layers.is_empty() { 1 } else { 6u32.min(layer_dim.ilog2()) };
    let texture_array = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("textures personnages"),
        size: wgpu::Extent3d {
            width: layer_dim,
            height: layer_dim,
            depth_or_array_layers: layer_count,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        // Stockage LINÉAIRE, avec une seconde vue sRGB : les mêmes
        // octets se lisent des deux façons. Une couleur est encodée
        // sRGB (le GPU la décode en linéaire, gratuitement) ; une
        // normal map ou une carte de rugosité sont des DONNÉES —
        // les passer par le décodeur gamma tordrait le relief.
        format: wgpu::TextureFormat::Rgba8Unorm,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[wgpu::TextureFormat::Rgba8UnormSrgb],
    });
    if layers.is_empty() {
        queue.write_texture(
            texture_array.as_image_copy(),
            &[255u8; 4],
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4),
                rows_per_image: None,
            },
            wgpu::Extent3d {
                width: 1,
                height: 1,
                depth_or_array_layers: 1,
            },
        );
    }
    for (i, data) in layers.iter().enumerate() {
        // Niveau 0 puis la chaîne : chaque niveau est la moyenne 2×2
        // du précédent. (Les couleurs sont encodées sRGB — la moyenne
        // en octets est légèrement sombre, l'approximation classique.)
        //
        // L'ALPHA des découpes doit garder sa COUVERTURE à chaque
        // niveau : moyenné brut, il converge vers ~0,4-0,5 partout —
        // et le test « a ≥ 0,5 » rendait les cartons d'herbe OPAQUES
        // en entier dès le mip 3 (les piliers gris du contre-jour, les
        // « trous » noirs de la capture d'Anthony, 2026-08-23 soir).
        // Remède classique : à chaque niveau, remettre l'alpha à
        // l'échelle pour que la même FRACTION de texels passe la
        // coupure qu'au niveau 0. Les cartes opaques (couverture 1)
        // ne sont pas touchées.
        let coverage = |px: &[u8], thresh: f32| -> f64 {
            let n = (px.len() / 4).max(1);
            px.chunks_exact(4).filter(|p| p[3] as f32 >= thresh).count() as f64 / n as f64
        };
        let cov0 = coverage(data, 128.0);
        let preserve_coverage = cov0 > 0.001 && cov0 < 0.999;
        let mut level_data = data.clone();
        let mut upload;
        let mut dim = layer_dim;
        for level in 0..mip_levels {
            // La copie ENVOYÉE : alpha remis à l'échelle. La chaîne de
            // calcul (level_data) reste brute — l'échelle ne doit pas
            // se composer de niveau en niveau.
            upload = level_data.clone();
            if level > 0 && preserve_coverage {
                let (mut lo, mut hi) = (0.25f32, 8.0f32);
                for _ in 0..24 {
                    let mid = 0.5 * (lo + hi);
                    // a·k ≥ 127,5 ⇔ a ≥ 127,5/k : la couverture croît
                    // avec k, la dichotomie s'y appuie.
                    if coverage(&level_data, 127.5 / mid) < cov0 {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                let k = 0.5 * (lo + hi);
                for p in upload.chunks_exact_mut(4) {
                    p[3] = (p[3] as f32 * k).min(255.0) as u8;
                }
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &texture_array,
                    mip_level: level,
                    origin: wgpu::Origin3d {
                        x: 0,
                        y: 0,
                        z: i as u32,
                    },
                    aspect: wgpu::TextureAspect::All,
                },
                &upload,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(4 * dim),
                    rows_per_image: Some(dim),
                },
                wgpu::Extent3d {
                    width: dim,
                    height: dim,
                    depth_or_array_layers: 1,
                },
            );
            if level + 1 == mip_levels {
                break;
            }
            let half = dim / 2;
            let mut next = vec![0u8; (half * half * 4) as usize];
            for y in 0..half as usize {
                for x in 0..half as usize {
                    let px = |dy: usize, dx: usize| {
                        &level_data[((2 * y + dy) * dim as usize + 2 * x + dx) * 4..][..4]
                    };
                    let quad = [px(0, 0), px(0, 1), px(1, 0), px(1, 1)];
                    // Le RGB se moyenne PONDÉRÉ PAR L'ALPHA : sous les
                    // texels transparents d'un feuillage découpé, le RGB
                    // est noir — la moyenne brute le saignait dans les
                    // brins, et les touffes d'herbe viraient en taches
                    // noires au loin (les « trous » de la capture
                    // d'Anthony, 2026-08-23 soir). Les cartes opaques
                    // (sol, normales, rugosité : alpha 255 partout)
                    // retombent exactement sur la moyenne brute.
                    let wa: u32 = quad.iter().map(|p| p[3] as u32).sum();
                    let out = &mut next[(y * half as usize + x) * 4..][..4];
                    for c in 0..3 {
                        let plain: u32 = quad.iter().map(|p| p[c] as u32).sum();
                        out[c] = if wa > 0 {
                            let weighted: u32 =
                                quad.iter().map(|p| p[c] as u32 * p[3] as u32).sum();
                            ((weighted + wa / 2) / wa) as u8
                        } else {
                            ((plain + 2) / 4) as u8
                        };
                    }
                    out[3] = ((wa + 2) / 4) as u8;
                }
            }
            level_data = next;
            dim = half;
        }
    }
    drop(layers);
    // Deux lectures des mêmes octets : sRGB pour les couleurs,
    // linéaire pour les cartes de données (relief, rugosité).
    let base_color_view = texture_array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        format: Some(wgpu::TextureFormat::Rgba8UnormSrgb),
        ..Default::default()
    });
    let data_view = texture_array.create_view(&wgpu::TextureViewDescriptor {
        dimension: Some(wgpu::TextureViewDimension::D2Array),
        format: Some(wgpu::TextureFormat::Rgba8Unorm),
        ..Default::default()
    });
    let base_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
        label: Some("sampler base color"),
        address_mode_u: wgpu::AddressMode::Repeat,
        address_mode_v: wgpu::AddressMode::Repeat,
        mag_filter: wgpu::FilterMode::Linear,
        min_filter: wgpu::FilterMode::Linear,
        // Trilinéaire : textureSampleLevel fond entre deux mips.
        mipmap_filter: wgpu::FilterMode::Linear,
        ..Default::default()
    });

    // La table de Kulla-Conty : l'albédo directionnel du lobe GGX,
    // précalculé par Monte-Carlo au démarrage (~10 ms). Le shader la
    // lit pour réinjecter l'énergie que le mono-rebond perd — sans
    // elle, les surfaces rugueuses (et surtout les métaux rugueux)
    // sortent jusqu'à 40 % trop sombres.
    let lut = crate::ggx::energy_lut(2048);
    let lut_size = crate::ggx::LUT_SIZE as u32;
    let energy_lut_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("albédo directionnel GGX"),
        size: wgpu::Extent3d {
            width: lut_size,
            height: lut_size,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::R32Float,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        energy_lut_texture.as_image_copy(),
        bytemuck::cast_slice(&lut),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * lut_size),
            rows_per_image: None,
        },
        energy_lut_texture.size(),
    );
    let energy_lut_view = energy_lut_texture.create_view(&Default::default());

    // Le CIEL : une image équirectangulaire (longitude × latitude).
    // Chaque direction de rayon devient une coordonnée sur la sphère —
    // le dégradé codé en dur ne sert plus que de repli si le fichier
    // manque.
    let sky = image::open(format!("{root}skybox/sky_106_2k.png")).ok();
    let sky_textured = sky.is_some();
    if !sky_textured {
        log::warn!("assets/skybox/sky_106_2k.png absent — ciel en dégradé");
    }
    let (sky_w, sky_h, sky_data) = match &sky {
        Some(img) => {
            let rgba = img.to_rgba8();
            let (w, h) = rgba.dimensions();
            (w, h, rgba.into_raw())
        }
        None => (1, 1, vec![128u8, 160, 200, 255]),
    };
    let sky_texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("ciel équirectangulaire"),
        size: wgpu::Extent3d {
            width: sky_w,
            height: sky_h,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        sky_texture.as_image_copy(),
        &sky_data,
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(4 * sky_w),
            rows_per_image: None,
        },
        sky_texture.size(),
    );
    let sky_view = sky_texture.create_view(&Default::default());

    Assets {
        models,
        character_clips,
        brick,
        brick_height,
        ground,
        ground_disp,
        dirt,
        building_dag,
        building_mesh: building,
        flora,
        prairie_variants,
        tree_lods,
        scene,
        scene_lights,
        base_color_view,
        data_view,
        base_sampler,
        energy_lut_view,
        sky_view,
        sky_textured,
    }
}

/// LE BANC DE DISPLACEMENT : un cube de briques, cuit par notre
/// algorithme actuel (`displace::displace` — une grille régulière dont
/// chaque sommet descend de la hauteur lue dans la carte).
///
/// Six faces, chacune un quad orienté vers l'extérieur, creusées vers
/// l'INTÉRIEUR du cube : le relief mord dans la matière au lieu de la
/// gonfler, donc la silhouette du cube reste celle du cube et aucune
/// face ne déborde sur sa voisine. C'est la limite honnête de la
/// tessellation cuite, et c'est justement ce qu'on veut voir.
///
/// Deux curseurs par variable d'environnement, pour régler à l'œil
/// sans recompiler :
///   RAYON_DISPLACE_VPM   sommets par mètre (défaut 128 — 8 mm)
///   RAYON_DISPLACE_AMP   profondeur du creux en mètres (défaut 0,04)
fn displacement_bench(
    root: &str,
    layers: &mut Vec<Vec<u8>>,
    texture_dim: u32,
) -> Vec<Triangle> {
    let brique = load_pack(root, "brick_wall_wgukbfj_8k", "Brick_Wall_wgukbfj_8K", layers, texture_dim);
    let bois = load_pack(root, "plywood_vf1oairg_8k", "Plywood_vf1oairg_8K", layers, texture_dim);
    let env = |name: &str, default: f32| -> f32 {
        std::env::var(name)
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(default)
    };
    // Le VILLAGE en tient plus que le cube d'essai : la finesse
    // descend, sinon les 8,4 M de triangles du custom index du TLAS
    // seraient dépassés bien avant la dixième maison.
    let vpm = env("RAYON_DISPLACE_VPM", 48.0);
    // 5 cm de creux. On était à 20 — cinq fois le relief d'un vrai mur,
    // pour voir l'algorithme travailler. Ça se voyait : des joints
    // devenus canyons, que le tracé ombrait honnêtement, en noir. Le
    // relief crédible d'un mur de briques tient dans 3 à 5 cm ; le reste
    // du détail, c'est la normal map qui le porte.
    // RAYON_DISPLACE_AMP=0.2 rend l'exagération d'avant.
    let amplitude = env("RAYON_DISPLACE_AMP", 0.05);
    // Les BÂTIMENTS : (centre au sol, demi-dimensions). Deux rangées le
    // long d'une rue, des hauteurs qui varient, quelques murets — de
    // quoi juger la charge ET voir comment les blocs se rencontrent.
    // Chacun est ENFONCÉ de 25 cm : un mur posé sur le sol montre sa
    // tranche du dessous et flotte au moindre relief, alors qu'un mur
    // qui mord dans la terre a l'air d'y tenir.
    const SINK: f32 = 0.25;
    let maisons: [(f32, f32, f32, f32, f32); 14] = [
        // (x, z, largeur, profondeur, hauteur)
        (-6.0, -6.0, 4.0, 4.0, 3.4),
        (-6.0, 0.0, 4.0, 3.5, 2.8),
        (-6.5, 6.0, 3.5, 4.5, 4.0),
        (6.0, -6.5, 4.5, 4.0, 3.0),
        (6.0, 0.5, 4.0, 4.0, 3.8),
        (6.5, 6.5, 3.5, 3.5, 2.6),
        (0.0, -11.0, 6.0, 3.0, 4.4),
        (-12.0, -3.0, 3.0, 5.0, 2.4),
        (12.0, 3.0, 3.0, 5.0, 2.4),
        (0.0, 11.0, 5.0, 3.0, 3.2),
        // Les murets de la rue : bas, longs, ils cadrent la place.
        (-2.6, -2.0, 0.6, 3.0, 0.9),
        (2.6, 2.0, 0.6, 3.0, 0.9),
        (-2.6, 3.0, 0.6, 2.0, 1.2),
        (2.6, -3.0, 0.6, 2.0, 1.2),
    ];
    let mut out: Vec<Triangle> = Vec::new();
    for (x, z, w, d, h) in maisons {
        emit_box(
            &mut out,
            &crate::displace::BoxDisplacement {
                center: glam::Vec3::new(x, h * 0.5 - SINK, z),
                half: glam::Vec3::new(w * 0.5, h * 0.5, d * 0.5),
                // Une répétition tous les 2 m : la brique garde sa taille
                // réelle quel que soit le bâtiment.
                tile: 2.0,
                amplitude,
                vertices_per_meter: vpm,
                // La carte passe l'essentiel de sa dynamique sur les
                // briques et garde les joints dans une bande étroite ;
                // resserrer un peu les creuse sans un triangle de plus.
                // Pas trop : à (0,25 – 1), les joints touchaient le fond
                // sur toute leur largeur — un fossé à parois droites, pas
                // un joint.
                range: (0.12, 1.0),
                // Le chanfrein : la direction de déplacement se plie sur
                // cette largeur autour des arêtes.
                bevel: (amplitude * 1.5).max(0.03),
                height: &brique.height,
            },
            &brique,
        );
    }
    let murs = out.len();
    // LES BARRIÈRES, en contreplaqué : deux lisses et un poteau tous les
    // deux mètres, de part et d'autre de la rue. Le bois est presque
    // plat — 4 mm de relief, juste de quoi accrocher la lumière rasante.
    const BOIS_AMP: f32 = 0.004;
    let mut planche = |c: glam::Vec3, half: glam::Vec3| {
        emit_box(
            &mut out,
            &crate::displace::BoxDisplacement {
                center: c,
                half,
                tile: 1.5,
                amplitude: BOIS_AMP,
                vertices_per_meter: vpm,
                range: (0.0, 1.0),
                bevel: 0.01,
                height: &bois.height,
            },
            &bois,
        );
    };
    let mut sections = 0;
    for cote in if env("RAYON_DISPLACE_FENCE", 1.0) > 0.5 {
        [-1.0f32, 1.0].as_slice()
    } else {
        [].as_slice()
    } {
        let cote = *cote;
        let x = 3.4 * cote;
        // De z = −9 à z = +9, un module tous les 2 m.
        for k in 0..9 {
            let z = -9.0 + 2.0 * k as f32 + 1.0;
            // Le poteau, enfoncé lui aussi (une barrière POSÉE flotte).
            planche(
                glam::Vec3::new(x, 0.55 - SINK, z - 1.0),
                glam::Vec3::new(0.06, 0.55, 0.06),
            );
            // Les deux lisses, à hauteur de hanche et de main.
            for y in [0.45f32, 0.92] {
                planche(
                    glam::Vec3::new(x, y, z),
                    glam::Vec3::new(0.018, 0.09, 0.94),
                );
            }
            sections += 1;
        }
    }
    log::info!(
        "banc displacement : village de {} batiments ({murs} triangles) + {sections} sections          de barriere ({} triangles) — {vpm} sommets/m, creux {amplitude} m,          enfonces de {SINK} m ; RAYON_DISPLACE_VPM / _AMP pour regler",
        maisons.len(),
        out.len() - murs
    );
    crate::mesh::cluster_reorder(&mut out);
    out
}

/// Un pack de textures Megascans : les trois couches envoyées au GPU
/// (couleur, normales, rugosité) et la carte de hauteurs, elle, gardée
/// côté CPU — c'est elle qui déplace les sommets.
struct TexturePack {
    base: f32,
    normal: f32,
    rough: f32,
    height: crate::displace::HeightMap,
}

fn load_pack(
    root: &str,
    folder: &str,
    prefix: &str,
    layers: &mut Vec<Vec<u8>>,
    texture_dim: u32,
) -> TexturePack {
    let dir = format!("{root}textures/{folder}");
    let mut tex = |file: &str, gray: bool| -> f32 {
        match image::open(format!("{dir}/{prefix}_{file}.jpg")) {
            Ok(img) => {
                let mut rgba = image::imageops::resize(
                    &img.to_rgba8(),
                    texture_dim,
                    texture_dim,
                    image::imageops::FilterType::Triangle,
                );
                if gray {
                    // Le shader lit la rugosité dans le canal G, comme
                    // pour les autres packs.
                    for px in rgba.pixels_mut() {
                        let g = px.0[1];
                        px.0 = [g, g, g, 255];
                    }
                }
                layers.push(rgba.into_raw());
                layers.len() as f32
            }
            Err(err) => {
                log::warn!("banc displacement : {folder}/{file} illisible ({err})");
                0.0
            }
        }
    };
    let base = tex("BaseColor", false);
    let normal = tex("Normal", false);
    let rough = tex("Roughness", true);
    // La carte de HAUTEUR, réduite à 2048² — au-delà, la lecture coûte
    // cher pour rien : displace_box la ramène de toute façon à ce que la
    // grille de sommets peut porter (voir HeightMap::filtered_for).
    let height = match image::open(format!("{dir}/{prefix}_Displacement.jpg")) {
        Ok(img) => crate::displace::HeightMap::from_image(&image::DynamicImage::ImageLuma16(
            image::imageops::resize(&img.to_luma16(), 2048, 2048, image::imageops::FilterType::Triangle),
        )),
        Err(err) => {
            log::warn!("banc displacement : {folder} sans carte de hauteur ({err})");
            crate::displace::HeightMap::flat()
        }
    };
    TexturePack {
        base,
        normal,
        rough,
        height,
    }
}

/// Cuit une boîte déplacée et verse ses triangles, texturés par le pack.
fn emit_box(
    out: &mut Vec<Triangle>,
    cmd: &crate::displace::BoxDisplacement,
    pack: &TexturePack,
) {
    let s = crate::displace::displace_box(cmd);
    for t in s.indices.chunks_exact(3) {
        let (i0, i1, i2) = (t[0] as usize, t[1] as usize, t[2] as usize);
        let mut tri = Triangle::flat(
            s.positions[i0],
            s.positions[i1],
            s.positions[i2],
            [1.0; 3],
            0.04,
        )
        .with_roughness(0.9);
        tri.n0 = s.normals[i0].to_array();
        tri.n1 = s.normals[i1].to_array();
        tri.n2 = s.normals[i2].to_array();
        tri.uv0 = s.uvs[i0];
        tri.uv1 = s.uvs[i1];
        tri.uv2 = s.uvs[i2];
        tri.textured = pack.base;
        tri.normal_tex = pack.normal;
        tri.rough_tex = pack.rough;
        out.push(tri);
    }
}
