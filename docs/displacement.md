# Le displacement massif : ce que fait Crimson Desert, ce que nous pouvons faire

Investigation du 2026-08-24. Le but à terme : une scène au relief très
détaillé — des murs, des pavés, de la roche qui ont une VRAIE épaisseur
sous l'œil — sans payer la géométrie que ça représenterait.

## 1. Ce que fait Crimson Desert (et ce qu'on n'en sait pas)

Pearl Abyss a montré son moteur maison **BlackSpace** à huis clos à la
GDC 2025 : path tracing complet (y compris dans les milieux
participants — brouillard, fumée), monde ouvert sans couture, océan
FFT. **Aucune publication technique** n'est sortie : tout ce qui suit
est de la reconstruction par la communauté à partir du jeu, pas une
source de première main. À prendre comme des indices, pas comme des
faits.

Deux techniques distinctes se mélangent souvent dans les discussions,
et il vaut mieux les séparer :

**Le POM à silhouette (« SilPOM », Silhouette-clipping Parallax
Occlusion Mapping).** Du POM classique — un ray-march dans la
heightmap, en espace tangent, à partir du point d'impact — avec trois
ajouts :
- *découpe de silhouette* : là où le décalage de parallaxe sort des
  limites du motif, le pixel est jeté (opacité 0). C'est ce qui donne
  des bords de mur qui suivent le relief au lieu d'un plan net — la
  faiblesse historique du POM ;
- *auto-ombrage* : un second march le long de la direction de la
  lumière (ramenée en espace tangent APRÈS la transformation, pas
  avant — l'erreur classique inverse les ombres quand les UV tournent) ;
- *dithering du nombre de pas + TAA* : au lieu de 64-128 pas partout,
  le nombre varie par pixel et l'accumulation temporelle recolle
  l'image. C'est là que se trouve l'essentiel du gain.

**Le « screen space displacement ».** Une passe qui décale les pixels
en espace écran d'après le G-buffer, le long des normales
géométriques. Des développeurs l'identifient dans le jeu par ses
**artefacts au bord de l'écran** (l'information à déplacer n'existe pas
hors champ) — c'est d'ailleurs un reproche récurrent des joueurs. On
garde l'early-Z et on peut rendre les personnages après le
déplacement ; on paie en robustesse.

Les deux sont des techniques de **rastérisation**. Elles supposent un
G-buffer et un shader de fragment. Nous n'avons ni l'un ni l'autre.

## 2. Pourquoi ça ne se transpose pas tel quel — et pourquoi tant mieux

Chez nous, chaque pixel est un chemin de rayons : primaire, ombre,
rebonds. Un relief qui n'existe que « dans le shader de surface du
rayon primaire » serait invisible aux rayons d'ombre et à la lumière
indirecte — le mur aurait du relief mais projetterait l'ombre d'un plan
lisse, et sa GI serait celle d'un plan lisse. C'est exactement la
limite que le raster accepte et que nous n'avons pas envie d'accepter.

Le revers est notre avantage : **nous écrivons toute la traversée**.
Si le relief est intersecté pendant le tracé, il est vrai pour TOUS les
rayons, gratuitement et sans cas particulier — auto-ombrage compris,
sans le second march de SilPOM.

Le problème devient alors un problème d'intersection : *comment un
rayon sait-il qu'il doit entrer dans un volume de relief, et comment y
avance-t-il vite ?*

## 3. L'état de l'art côté ray tracing

- **TFDM — Tessellation-Free Displacement Mapping for Ray Tracing**
  (Thonat, Beaune, Sun, Carr, Boubekeur — SIGGRAPH Asia 2021). La
  référence. Chaque triangle porte un **prisme** (sa coque, extrudée le
  long des normales) ; à l'intérieur, la heightmap sert de **BVH
  implicite** sous la forme d'un **min-max mipmap** (chaque niveau
  garde le min et le max d'un bloc — de quoi savoir si une région du
  relief peut être touchée). La traversée borne les nœuds par
  arithmétique affine. Résultat : pas de tessellation, mémoire d'une
  texture au lieu d'une soupe de micro-triangles, et le motif peut être
  répété sans coût.
  <https://perso.telecom-paristech.fr/boubek/papers/TFDM/>
- **RMIP — Displacement ray tracing via inversion and oblong bounding**
  (SIGGRAPH Asia 2023) : bornes non alignées aux axes, plus serrées que
  TFDM sur les reliefs obliques.
- **Nonlinear Ray Tracing for Displacement and Shell Mapping**
  (SIGGRAPH Asia 2023) : les rayons sont courbés dans l'espace de la
  coque plutôt que la coque redressée.
- **Projective Displacement Mapping for Ray Traced Editable Surfaces**
  (Hoetzlein, CGF 2025) : échantillonnage direct + BVH matériel,
  normales déplacées lissées, prismes serrés, intersection de patchs
  bilinéaires. Le plus proche d'une implémentation « de production »
  éditable.
- **Displaced Micro-Meshes** (NVIDIA) et *Ray Tracing Animated
  Displaced Micro-Meshes* (2024) : la voie matérielle — **hors de
  portée pour nous, la 3060 est une Ampere, les DMM demandent Ada.**
- **Robust Cone Step Mapping** (2024) : accélère le marching en
  bornant chaque texel par une parabole de révolution plutôt qu'un
  cône. Utile quel que soit le cadre.

## 4. Ce que notre pile permet, mesuré (pas supposé)

- `naga` 26 **sait** compiler `rayQueryGenerateIntersection` en WGSL
  (chemin SPIR-V ; seul Metal ne l'a pas) — le shader saurait donc
  confirmer une intersection procédurale.
- `wgpu` 26, en revanche, **ne sait pas construire un BLAS d'AABB** :
  `BlasGeometries` n'a qu'une variante, `TriangleGeometries`. Le type
  `AccelerationStructureType::AABBs` existe côté `wgpu-types` mais
  aucune API ne le remplit.
- Le support des AABB a été ajouté à wgpu depuis (PR #9290,
  `BlasAabbGeometry`), donc dans une version **plus récente que la
  nôtre**. Or notre version est verrouillée par `dlss_wgpu`,
  vendorisé et patché pour la 26 : monter de version est un chantier à
  part entière, à ne pas mélanger avec celui-ci.

**Conclusion : la voie TFDM « pure » (AABB + intersection procédurale)
nous est fermée aujourd'hui.** Ce n'est pas grave — il y a mieux à
faire d'abord.

## 5. Les trois voies, et celle que je propose

**A. La coque en vrais triangles (faisable tout de suite).** Pour
chaque face à relief, on cuit son **prisme** en triangles ordinaires
(deux triangles par face latérale + le capot supérieur, soit ~8 au lieu
d'un). Le BLAS ne contient que ça. À l'impact sur une face de coque, le
shader **ray-marche la heightmap dans le prisme** (min-max mipmap pour
sauter le vide) et rend le vrai point, la vraie normale — ou déclare le
rayon « passé à travers » s'il ressort sans rien toucher, exactement
comme notre alpha-test de feuillage sait déjà le faire (`masked_out`).
C'est TFDM avec une coque explicite au lieu d'AABB procéduraux.
*Coût* : ×8 triangles sur les surfaces concernées (contre ×1000 pour
une tessellation équivalente), plus le marching par impact.
*Risques* : les coutures entre prismes voisins, le comportement en
incidence rasante, et le coût des rayons d'ombre (qui marcheront eux
aussi — c'est le prix de la cohérence).

**B. Tessellation cuite + notre Nanite.** On sait déjà cuire du
displacement (le terrain L0 le fait) et notre DAG d'amas sait choisir
la densité par l'œil. C'est la voie sûre, sans shader nouveau — mais
c'est celle dont TFDM montre qu'elle sature la mémoire dès qu'on répète
le motif, et notre DAG a déjà atteint le plafond d'index du TLAS sur le
Bistro.

**C. Attendre les AABB dans wgpu**, monter de version, faire du TFDM
propre. À garder en ligne de mire, pas à faire maintenant.

**Ma proposition : A, sur un banc d'essai isolé avant toute
généralisation.** Une dalle et un mur, une heightmap connue, et deux
instruments : une image de référence par tessellation brutale (l'ORACLE
— le relief exact, cuit en millions de triangles hors ligne) et un
chrono. On ne branche le reste du monde que quand l'image de la coque
et celle de l'oracle se superposent.

## 6. Ce qu'il faut mesurer avant d'écrire le shader

1. Combien de pas de marching pour un mur plein écran à 1 m ? (le
   dithering + notre accumulation temporelle nous laissent une marge
   que le raster n'a pas — à quantifier).
2. Le coût des rayons d'ombre qui traversent une coque : c'est le vrai
   risque de la voie A, pas le rayon primaire.
3. La taille du min-max mipmap pour nos heightmaps (nos textures sont
   en 2048², six niveaux de mip déjà en place).
