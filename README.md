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
# La fenêtre interactive — R : raster <-> raytracing, Échap : quitter
cargo run -p viewer

# Rendre une image hors écran et l'enregistrer (aucune fenêtre)
# Sans chemin : captures/capture.png. `--rt` : version raytracée.
cargo run -p viewer -- --screenshot [chemin.png] [--rt]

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
   brute force — la référence que les optimisations devront battre
4. ⬜ Des triangles dans le raytracer, puis une vraie scène (glTF)
5. ⬜ BVH maison, puis comparaison avec les cœurs RT (ray queries wgpu)
6. ⬜ Path tracing (lumière globale), accumulation temporelle
7. ⬜ Débruitage : DLSS Ray Reconstruction sur nos rayons

Côté DLSS : le SDK est vendorisé et `cargo run -p ngx --bin ngx-check`
vérifie que la machine répond (voir `docs/dlss.md`).
