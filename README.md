# rayon

Un moteur de rendu 3D écrit à la main en Rust, sur [wgpu](https://wgpu.rs).
Objectif : comprendre et construire toute la chaîne — rastérisation d'abord,
raytracing ensuite — sans boîte noire.

## Structure

- `crates/engine` — le moteur (bibliothèque) : connexion GPU, rendu.
  Ne dépend ni d'une fenêtre ni du clavier : réutilisable par un éditeur,
  des tests, des captures automatiques.
- `crates/viewer` — l'application : ouvre une fenêtre et affiche le rendu.

## Lancer

```sh
# La fenêtre interactive (raytracing, ms/image dans le titre, Échap : quitter)
cargo run -p viewer

# Rendre une image hors écran et l'enregistrer (aucune fenêtre)
# Sans chemin : captures/capture.png. `--raster` : l'ancien rendu rastérisé.
cargo run -p viewer -- --screenshot [chemin.png] [--raster]

# Les tests, dont les images de référence (voir crates/engine/tests/golden.rs)
cargo test
# Régénérer les références après un changement d'image VOULU :
cargo test -p engine --test golden -- --ignored bless_references

# Voir les logs (GPU choisi, backend…)
$env:RUST_LOG="info"; cargo run -p viewer
```

## DLSS

Le SDK NGX de NVIDIA vit dans `third_party/dlss` (non versionné) :
`scripts/setup-dlss.ps1` l'installe. Voir `docs/dlss.md` pour le plan
d'intégration.

## Étapes

1. ✅ Fenêtre + GPU + premier triangle (rastérisation, shader WGSL)
2. ✅ La 3D : caméra, matrices, profondeur, un cube qui tourne
3. ✅ Raytracer v0 en compute shader : sphères, ombres portées, reflets,
   brute force — l'oracle permanent contre lequel tout s'optimisera
4. ✅ Triangles dans le raytracer (Möller–Trumbore) + tests de référence
   (golden tests) + mesure ms/image dans le titre du viewer
5. ✅ BVH maison (+ refit), personnage glTF animé par squelette (skinning)
6. ✅ Path tracing : lumière globale, ombres douces, accumulation (Espace),
   four blanc automatique, roulette russe
7. ✅ DLSS : Super Resolution et Ray Reconstruction (touche D), motion
   vectors réels du maillage animé
8. ✅ Scène intérieure : pièce Cornell, 2 lampes émissives, échantillonnage
   direct des sources (NEE)
9. ⬜ Vrais matériaux (rugosité, Fresnel en couches), textures
10. ⬜ Caméra libre (motion vectors caméra), instances/TLAS, cœurs RT

Côté DLSS : le SDK est vendorisé et `cargo run -p ngx --bin ngx-check`
vérifie que la machine répond (voir `docs/dlss.md`).
