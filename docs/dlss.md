# DLSS dans rayon — état des lieux et plan

## Ce qu'on a installé

`third_party/dlss/` (via `scripts/setup-dlss.ps1`) contient le **SDK NGX**
officiel de NVIDIA, public sur GitHub. Il n'y a rien d'autre à « installer » :
c'est un SDK à compiler avec le moteur, pas un logiciel.

Ce qui nous servira :

- `include/nvsdk_ngx_vk.h` + `nvsdk_ngx_helpers_vk.h` — l'API C côté **Vulkan**
  (c'est notre chemin, wgpu tournant sur Vulkan sous Windows) ;
- `lib/Windows_x86_64/x64/nvsdk_ngx_s.lib` — la lib statique à lier (MSVC) ;
- `lib/Windows_x86_64/rel/nvngx_dlss.dll` — le runtime à copier près de
  l'exécutable (chargé par NGX au démarrage).

## Ce que la RTX 3060 sait faire

| Fonction | Support | DLL |
|---|---|---|
| **Super Resolution** (upscaling, « le » DLSS) | ✅ | `nvngx_dlss.dll` |
| **Ray Reconstruction** (débruitage RT par IA — très intéressant pour notre raytracer) | ✅ | `nvngx_dlssd.dll` |
| Frame Generation (images interpolées) | ❌ série 40+ uniquement | `nvngx_dlssg.dll` |

## Le vrai morceau : le pont wgpu ↔ NGX

DLSS ne se branche pas « sur wgpu » : l'API NGX veut des objets **Vulkan bruts**
(`VkInstance`, `VkDevice`, `VkCommandBuffer`, `VkImageView`…). Deux contraintes
structurantes :

1. **À la création du device** : NGX exige des extensions Vulkan précises
   (listées par `NVSDK_NGX_VULKAN_RequiredExtensions`). Il faudra donc créer
   l'instance et le device Vulkan **nous-mêmes** (crate `ash`), puis les
   donner à wgpu via son interop `wgpu-hal` (`from_raw`). wgpu continue de
   tout piloter ; NGX partage juste le même device.
2. **À chaque frame** : rendre en basse résolution → donner à DLSS la couleur,
   la profondeur et les **motion vectors** (le déplacement de chaque pixel
   depuis la frame précédente) → il sort l'image haute résolution. Les motion
   vectors n'existent pas encore dans notre moteur : ils arrivent naturellement
   avec la caméra et les matrices (étape 2 du plan).

## Plan d'intégration (dans l'ordre)

1. ✅ FFI Rust minimal vers NGX (`crates/ngx`, écrit à la main, sans bindgen) :
   `cargo run -p ngx --bin ngx-check` crée un device Vulkan avec les
   extensions NGX, initialise NGX et interroge les capacités. Vérifié le
   2026-08-19 : Super Resolution ✅, Ray Reconstruction ✅ (pilote 591.86).
2. ✅ Interop wgpu-hal (`engine/src/gpu.rs`, voie DLSS) : l'instance et le
   device Vulkan sont créés par nous (ash) avec les extensions NGX, NGX
   s'initialise dessus, puis wgpu adopte le tout (`Instance::from_raw`,
   `device_from_raw`, `create_device_from_hal`). Le viewer et les captures
   tournent sur ce device partagé ; en cas de pépin, repli automatique
   (avec warning) sur la voie wgpu classique. Vérifié le 2026-08-19 :
   rendu identique, DLSS actif sur le device du moteur.
3. ⬜ Rendu en basse résolution + buffer de motion vectors + profondeur.
4. ⬜ Évaluation DLSS par frame, comparaison A/B (captures natif vs upscalé).

Les étapes 3–4 dépendent d'une vraie scène en mouvement (caméra, matrices —
fait) et de buffers supplémentaires (motion vectors — à venir).

### Pièges déjà rencontrés (pour ne pas les repayer)

- La lib statique `nvsdk_ngx_d.lib` a besoin d'`advapi32` et `user32` en plus
  (registre Windows + logs) : liés dans `crates/ngx/build.rs`.
- Ne jamais donner à NGX un chemin issu de `canonicalize()` : le préfixe
  `\\?\` de Windows le fait échouer en silence — les capacités remontent
  alors toutes à « non disponible ».
- Les logs NGX (précieux) s'écrivent dans le dossier passé à l'init :
  chez nous `target/ngx-logs/`.

## Licence

Le SDK est sous licence NVIDIA (`third_party/dlss/LICENSE.txt`) : usage et
redistribution du runtime avec l'application autorisés, pas de reverse
engineering des DLL. Rien de bloquant pour nous.

## Versions (décembre 2026)

wgpu 30, `dlss_wgpu` 6 (la crate officielle, plus de copie dans le dépôt) et le SDK
DLSS 310.9.1, que `scripts/setup-dlss.ps1` installe à cette version précise. Les trois
vont ensemble : voir le tableau de versions de `dlss_wgpu` avant d'en bouger un.

Ce qui a changé à la montée depuis wgpu 26 :

- DLSS rend ses commandes dans un buffer à part, à soumettre juste après le nôtre :
  `RayTracer::render` encode et soumet donc la frame lui-même ;
- la Ray Reconstruction refuse l'exposition automatique ; elle prend la couleur
  telle quelle (qualité mesurée équivalente sur le miroir et le verre) ;
- wgpu injecte de nouvelles vérifications dans les shaders, dont un suivi des ray
  queries qui coûtait 4,7 ms de noyau : le choix est dans `raytracer/pipelines.rs` ;
- `bindgen` et `gpu-allocator` ne compilent qu'avec `syn` 2 et `windows` 0.62 :
  `Cargo.lock` les y épingle à la main. Un `cargo update` peut défaire ça.
