# rayon — instructions pour Claude

Moteur de rendu en Rust sur wgpu : path tracing matériel, DLSS, un
personnage animé qu'on dirige dans un paysage. Commentaires et commits en
français.

## Faire tourner le projet sur une nouvelle machine (Windows)

Le but : `cargo run -p viewer` ouvre la fenêtre. Fais les étapes dans
l'ordre, et vérifie chacune avant la suivante.

1. **Carte graphique.** Il faut du raytracing matériel : NVIDIA RTX
   (série 20 ou plus récente) ou AMD RX 6000 ou plus récente, avec un pilote
   à jour. Sans ça le viewer ne démarre pas : dis-le à l'utilisateur avant
   d'installer quoi que ce soit. DLSS (touche D) n'existe que sur NVIDIA.
   Le projet n'a été essayé que sur une RTX.
2. **Outils.** Installe ce qui manque :
   - Rust stable (`rustup`, cible `x86_64-pc-windows-msvc`) ;
   - Visual Studio Build Tools avec la charge « Développement Desktop en
     C++ » (le linker MSVC et le Windows SDK) ;
   - le SDK Vulkan (`winget install KhronosGroup.VulkanSDK`). Son
     installeur pose la variable `VULKAN_SDK` : rouvre le terminal ensuite ;
   - LLVM (`winget install LLVM.LLVM`) : bindgen s'en sert pour lire les
     en-têtes de DLSS.
3. **SDK DLSS.** `powershell -File scripts/setup-dlss.ps1` le clone dans
   `third_party/dlss` (ignoré par git). Il est nécessaire au build même sans
   carte NVIDIA.
4. **Chemins de bindgen.** `.cargo/config.toml` contient
   `BINDGEN_EXTRA_CLANG_ARGS` avec les chemins de la machine d'origine
   (`E:\Windows Kits\…`, une version précise de MSVC et de clang).
   **Ne modifie pas ce fichier** : il est partagé. Si le build de
   `dlss_wgpu` ou `ngx` échoue sur un en-tête introuvable (`stddef.h`,
   `wchar.h`…), pose plutôt une variable d'environnement **utilisateur**
   `BINDGEN_EXTRA_CLANG_ARGS` avec les chemins de cette machine — une
   variable déjà posée l'emporte sur `[env]` de `.cargo/config.toml`. Les
   cinq dossiers à donner en `-isystem "…"` :
   - `<LLVM>\lib\clang\<version>\include`
   - `<Windows Kits>\10\Include\<version>\ucrt`, `\um` et `\shared`
   - `<Visual Studio>\VC\Tools\MSVC\<version>\include`
   Trouve-les sur le disque, ne les devine pas. Rouvre le terminal après.
5. **Lancer.** `cargo run -p viewer`. Le premier build prend plusieurs
   minutes, et le premier lancement aussi : il calcule des caches dans
   `target/dag-cache/`.

Si une étape échoue autrement, lis l'erreur et corrige la machine (outil
manquant, variable absente) plutôt que le code du dépôt. Ne commite aucun
changement fait seulement pour faire marcher une machine.

## Utiliser le viewer

- ZQSD (ou WASD) pour marcher, Maj pour courir, Espace pour sauter.
- Clic droit maintenu pour tourner la caméra, molette pour la distance.
- D : DLSS (NVIDIA). Échap : quitter.
- F2 : profil DLSS (Ultra Performance → Performance → Balanced → Quality →
  DLAA). Plus le profil est fin, plus l'image coûte.
- `cargo run -p viewer -- --bench 2560x1417 --no-validation` : le banc de
  mesure (options en tête de `crates/viewer/src/bench.rs`).
- Sans option, le viewer ouvre **Gap** : le relief réel de la cuvette de Gap
  (`assets/gap/`, 24 × 24 km), centré sur la ville, de nuit, avec une place
  de fête autour du point d'apparition. La carte est explorable en entier :
  le sol détaillé et l'horizon (±12 km) suivent le joueur
  (`raytracer/horizon.rs`), la forêt suit le masque de la carte
  (`raytracer/forest.rs`).
- `cargo run -p viewer -- --terrain` : le terrain procédural d'avant.
- `cargo run -p viewer -- --demo` : l'ancien monde de démo (celui des tests).
- `cargo run -p viewer -- --screenshot captures/x.png` : une image sans
  fenêtre.

## Repères dans le code

- `crates/engine` : le moteur (raytracer, monde, personnage, collisions).
- `crates/viewer` : la fenêtre, le contrôle du personnage, la caméra.
- `crates/flora` : le générateur d'arbres (repris de pz2), réglages et
  images dans `assets/flora`.
- `assets/character` : le personnage et ses animations (voir son README).
- Tests : `cargo test`. Les images de référence sont dans
  `crates/engine/tests/refs` ; on les régénère seulement quand un
  changement d'image est voulu
  (`cargo test -p engine --test golden -- --ignored bless_references`).
