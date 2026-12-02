# Végétation procédurale — ce qu'on a lu, et ce qu'on en a gardé

Compilé le 10 septembre 2026 pour la caisse `pz2-flora`. Les sources
marquées **[lu]** ont été lues dans le texte d'origine ; **[secondaire]**
veut dire un résumé, un dépôt ou un billet qu'on n'a pas pu recouper
entièrement ; **[à vérifier]** signale ce qu'on n'a pas pu confirmer.

La dernière partie dit ce que `pz2-flora` fait de tout ça, et ce qu'elle
laisse pour plus tard.

## 1. Les familles d'algorithmes

### 1.1 Weber et Penn, 1995 — *Creation and Rendering of Realistic Trees* [lu]

PDF : <https://courses.cs.duke.edu/cps124/fall02/resources/p119-weber.pdf>
(ACM : <https://dl.acm.org/doi/10.1145/218380.218427>). C'est la base
d'Arbaro, du *Sapling* de Blender et de `friggog/tree-gen`
(<https://github.com/friggog/tree-gen>).

**Le modèle.** Deux primitives : la *tige* — un tube presque conique, axe
z local, découpé en `nCurveRes` segments — et la *feuille*. Des niveaux 0 à
3 : tronc, branches, rameaux, et les feuilles sur le dernier. Deux sortes de
descendance : les *clones* (les fourches, même niveau) et les *enfants*
(niveau suivant). Tous les angles en degrés ; `nX ± nXV` veut dire une valeur
et une variation uniforme autour ; les valeurs négatives sont des drapeaux
de mode. **Le repère d'une tige** : pour une branche horizontale, son y
pointe vers le ciel et son x est parallèle au sol. C'est ce qui fait marcher
la règle d'orientation des feuilles (§3).

**Les formules** (`offset_child` = distance de l'enfant le long de la
porteuse, depuis son pied) :

- `scale_tree = Scale ± ScaleV` ; `length_trunk = (0Length ± 0LengthV) · scale_tree` ;
  `length_base = BaseSize · scale_tree` (la partie sans branche).
- `length_child,max = nLength ± nLengthV`. Niveau 1 :
  `length_child = length_trunk · length_child,max · ShapeRatio(Shape, (length_trunk − offset_child)/(length_trunk − length_base))`.
  Niveau ≥ 2 : `length_child = length_child,max · (length_parent − 0,6 · offset_child)`.
- Nombre d'enfants. Niveau 1 : `stems = nBranches · (0,2 + 0,8 · (length_child/length_parent) / length_child,max)` ;
  plus profond : `stems = nBranches · (1 − 0,5 · offset_child/length_parent)`.
- `ShapeRatio(shape, r)` : 0 cône `0,2 + 0,8r` ; 1 boule `0,2 + 0,8 sin(πr)` ;
  2 demi-boule `0,2 + 0,8 sin(πr/2)` ; 3 cylindre `1` ; 4 cylindre effilé
  `0,5 + 0,5r` ; 5 flamme `r/0,7` si r ≤ 0,7 sinon `(1 − r)/0,3` ; 6 cône
  renversé `1 − 0,8r` ; 7 flamme douce `0,5 + 0,5 · flamme` ; 8 l'enveloppe
  d'élagage. (Sapling met `0,05 + 0,95r` pour le cône : divergence.)
- Rayon : `radius_trunk = length_trunk · Ratio · 0Scale` ;
  `radius_child = radius_parent · (length_child/length_parent)^RatioPower`,
  borné par le rayon de la porteuse au point d'attache.
- Amincissement le long de Z ∈ [0,1] : `unit_taper = nTaper` (0 ≤ nTaper < 1),
  `2 − nTaper` (1..2), `0` (2..3) ; `taper_Z = radius_stem · (1 − unit_taper · Z)`.
  nTaper 1 = cône, 2 = bout arrondi, 3 = sphères périodiques (cactus).
  Évasement : `y = max(0, 1 − 8Z)`, `flare_Z = Flare · (100^y − 1)/100 + 1`.
  Lobes : `lobe_Z = 1 + LobeDepth · sin(Lobes · angle)`.
- Courbure : chaque segment tourne autour de son x de `nCurve/nCurveRes`
  (ou `nCurve/(nCurveRes/2)` sur la première moitié et
  `nCurveBack/(nCurveRes/2)` sur la seconde, pour un S), plus un hasard
  `± nCurveV/nCurveRes` ; nCurveV négatif = hélice.
- Fourches : `nSegSplits` clones par segment (les fractions se répartissent
  par diffusion d'erreur à la Floyd-Steinberg, pas au hasard brut) ;
  `nBaseSplits` sur le premier segment du tronc.
  `angle_split = max(0, (nSplitAngle ± nSplitAngleV) − declination)`, où la
  déclinaison est l'angle de la tige avec la verticale. Les clones sont
  écartés en tournant **autour de la verticale** de
  `±[20 + 0,75 · (30 + |declination − 90|) · rand(0..1)²]`, puis les segments
  restants se recourbent pour compenser.
- Angle d'écart : `nDownAngle ± nDownAngleV` autour du x de la porteuse.
  nDownAngleV négatif :
  `nDownAngle ± [nDownAngleV · (1 − 2 · ShapeRatio(0, (length_parent − offset_child)/(length_parent − length_base)))]`
  — plus penché près du pied, redressé près de la cime.
- Rotation : les enfants sont posés en hélice, chacun tourné autour du z de
  la porteuse de `nRotate ± nRotateV` par rapport au précédent. Négatif :
  alternance des côtés à `180 + nRotate ± nRotateV`. L'article : « n'importe
  quel nombre autour de 140° » marche (fractions de Schimper-Braun : 180,
  120, 144, 135…).
- AttractionUp (§4.8) : `declination = acos(transform_zz)`,
  `orientation = acos(transform_yz)`,
  `curve_up = AttractionUp · declination · cos(orientation) / nCurveRes`,
  ajouté à la courbure de chaque segment (rameaux et plus profond).
  Négatif = pleureur.
- Élagage (§4.6) : un point est dedans si
  `r/scale_tree < PruneWidth · ShapeRatio(8, ratio)`,
  `ratio = (scale_tree − z)/(scale_tree · (1 − BaseSize))`. L'exposant exact
  de l'enveloppe se lit mal dans le texte extrait : **[à vérifier]** contre
  Arbaro avant de l'implémenter. Demande une passe de sonde par tige.
- Feuilles : `leaves_per_branch = Leaves · ShapeRatio(4, offset_child/length_parent) · quality` ;
  longueur `LeafScale/√quality`, largeur `LeafScale · LeafScaleX/√quality` ;
  les feuilles prennent le nDownAngle/nRotate de leur niveau ; Leaves négatif
  = éventail de palmier.
- Le vent (§4.7) est un angle de balancement par segment
  `a0 = 4 · length_stem · (1 − Z)/radius_Z`, calculé sur processeur — sans
  intérêt pour un jeu sur GPU.

Coût à l'époque : le peuplier de l'article fait ≈ 1 440 + 960 + 17 736
triangles de tige et 53 248 de feuilles (table 2) — très au-dessus d'un
budget de jeu ; la réponse de l'article est la dégradation avec la distance
(maillages → lignes → points).

Pour : intuitif, spécification minuscule, déterministe par graine, réglage
niveau par niveau, parfait pour un éditeur. Contre : une soixantaine de
paramètres quand on expose tout ; les branches peuvent se traverser ; les
couronnes irrégulières d'arbres âgés sont dures à obtenir.

### 1.2 Colonisation d'espace — Runions, Lane, Prusinkiewicz, 2007 [lu]

PDF : <https://algorithmicbotany.org/papers/colonization.egwnp2007.large.pdf>

- On sème N points d'attraction (des centaines à des milliers) dans une
  enveloppe de couronne ; on part d'un nœud racine. À chaque itération,
  chaque point d'attraction `s` à moins du rayon d'influence `d_i` de son
  nœud le plus proche `v` rejoint `S(v)`. Pour `S(v)` non vide :
  `v' = v + D · n̂`, `n̂ = normalize(Σ (s − v)/|s − v|)`. Biais optionnel
  `ñ = normalize(n̂ + g)` (gravité, tropisme). Tout point qui a un nœud à
  moins de la distance de mort `d_k` est retiré. On s'arrête quand il ne
  reste plus de point, ou plus aucun à portée.
- Valeurs de l'article : `d_k` = 2D dense, 20D clairsemé ; `d_i` = ∞
  (lisse) ou 8D (arbres) / 17D (arbustes) → plus petit, plus noueux. Moins
  de N → branches irrégulières. Densité près de la surface de l'enveloppe →
  couronne ouverte, brindilles sur la coque ; points ajoutés au fil du temps
  avec un espacement qui diminue → hiérarchie de tailles (arbre mûr).
- Post-traitement : décimer les nœuds ; déplacer chaque nœud à mi-chemin de
  son voisin basal (réduit les angles) ; subdivision ; cylindres généralisés
  avec un **repère par transport parallèle** ; feuilles rangées autour des
  branches dans ce repère puis « ramenées à une orientation à peu près
  horizontale en espace monde ».
- Épaisseur par le modèle des tuyaux : `r^n = r1^n + r2^n`, n entre 2 et 3
  (Macdonald 1983), les pointes partagent r0, calcul des pointes vers le
  pied. La règle de Léonard est n = 2 (ABOP : `wr = 1/√2 ≈ 0,707` pour deux
  enfants égaux).
- Coût en 2007 : de secondes à minutes sur un processeur à 3 GHz ; il faut
  une grille ou un Voronoï. Pour : pas d'auto-intersection, s'adapte aux
  obstacles et aux voisins, look d'arbre mûr. Contre : moins de contrôle
  direct, plus lent, pas de « niveaux » naturels (à déduire par ordre de
  Strahler ou par rayon).

### 1.3 L-systèmes — Prusinkiewicz et Lindenmayer, *The Algorithmic Beauty of Plants* [lu]

PDF libre : <https://algorithmicbotany.org/papers/abop/abop.pdf>
(chapitres : <https://algorithmicbotany.org/papers/abop/abop-ch1.pdf>,
<https://algorithmicbotany.org/papers/abop/abop-ch2.pdf>).

L'état de la tortue = une position et un repère orthonormé (H cap, L
gauche, U haut), H × L = U. Symboles : `F` avancer en traçant, `f` avancer,
`+ −` lacet autour de U, `& ^` tangage autour de L, `\ /` roulis autour de
H, `|` demi-tour, `[ ]` empiler / dépiler (parenthésé), `!` largeur, `$`
rouler pour que L soit horizontal : `L = (V × H)/|V × H|`, `U = H × L` (V =
la verticale) — le « plan de branche le plus proche de l'horizontale » de
Honda. Modules paramétriques `A(l, w)`. Tropisme : après chaque segment,
tourner H vers T de `α = e |H × T|`. Bon comme *langage de description* ;
pour un jeu on obtient la même chose plus vite en écrivant la récursion
directement.

### 1.4 Honda 1971 ; Aono et Kunii 1984 [lu via ABOP ch. 2]

Honda (J. Theor. Biol. 31:331–338,
<https://www.sciencedirect.com/science/article/abs/pii/0022519371901913>) :
segments droits, une bifurcation par nœud, longueurs filles `l · r1`,
`l · r2`, angles fixes a1, a2, plan de branche le plus proche de
l'horizontale, angle de divergence sur le tronc (137,5°). Table d'ABOP :
monopodial r1 0,9, r2 0,6–0,9, a0 45, a2 45 ; sympodial (Aono-Kunii, IEEE
CG&A 4(5), <https://dl.acm.org/doi/abs/10.1109/MCG.1984.276141>) r1 0,9, r2
0,7, a1 5–35, a2 35–65. Aono-Kunii ajoutent des vecteurs d'attraction et
d'inhibition (vent, phototropisme, gravité) et une variation statistique des
angles. Pour : quatre à six nombres. Contre : l'autosimilarité fractale
fait synthétique (c'est la critique principale de Weber-Penn).

### 1.5 Arbres auto-organisés — Palubicki et al., 2009 [lu]

PDF : <https://algorithmicbotany.org/papers/selforg.sig2009.small.pdf>

Des bourgeons en compétition pour l'espace et la lumière, une ressource
qui circule et décide de leur sort. Variante par colonisation : sphère
d'occupation ρ ≈ 2 entre-nœuds, cône de perception θ ≈ 90°, r = 4–6
entre-nœuds. Propagation d'ombre : grille de voxels (≈ 200³, cellule ≈ un
entre-nœud), un bourgeon ajoute `Δs = a · b^(−q)` à une pyramide de voxels
sous lui (q = 0..q_max, q_max 4–8) ; exposition `Q = max(C − s + a, 0)` ;
direction de pousse = −∇s. Borchert-Honda étendu : `v_base = α · Q_base` ;
à chaque fourche `v_m = v · λQ_m/(λQ_m + (1 − λ)Q_l)`, `v_l = v − v_m` ;
λ > 0,5 excurrent (conifère), < 0,5 décurrent ; `n = floor(v)` métamères de
longueur `v/n`. La direction mêle défaut, tropisme (ξ) et lumière (η) — la
pondération exacte n'a pas été relevée **[à vérifier]**. Diamètre
`d^n = d1^n + d2^n`. Élagage quand le rapport lumière/taille tombe. Le plus
réaliste, mais c'est une boucle de simulation — trop pour l'exécution, bon
pour un mode d'éditeur hors ligne plus tard.

### 1.6 Les outils côté jeu [secondaire]

- **Ez-Tree** (MIT, JS/Three.js, <https://github.com/dgreenheck/ez-tree> ;
  billet <https://tympanus.net/codrops/2025/01/27/fractals-to-forests-creating-realistic-3d-trees-with-three-js/>) :
  tableaux par niveau `levels, angle, children, length, radius, sections,
  segments, start, taper, twist, gnarliness`, une `force {direction,
  strength}` (quaternion `rotateTowards(qForce, strength/radius)`), une
  nodosité mise à l'échelle par `max(1, 1/√radius)`, des feuilles `type,
  billboard Single|Double, angle (~45°), count, start, size, sizeVariance,
  alphaTest`. Le jeu de paramètres le plus simple qui vaille d'être copié.
- **Blender Sapling** (`add_curve_sapling/utils.py`,
  <https://projects.blender.org/blender/blender-addons>) et **tree-gen** —
  des ports de Weber-Penn, en Python lisible.
- **Tree It** (Evolved Software, gratuit, basse résolution, FBX/OBJ,
  réduction de niveaux de détail,
  <https://www.evolved-software.com/treeit/treeit>).
- **SpeedTree** : hiérarchie de générateurs, normales sphériques des
  feuilles (« Parent Puffiness / Anchor Global »,
  <https://forum.speedtree.com/forum/speedtree-modeler/using-the-speedtree-modeler/4868-transfer-normals>).
- **Unreal** : le cadre PCG ; UE 5.7 aurait un éditeur de végétation
  procédurale expérimental et le feuillage Nanite (résumé de recherche,
  **[à vérifier]**) ; les outils d'arbres de Houdini Labs non confirmés.
- Conférences : Horizon Zero Dawn « Between Tech and Art » GDC 2018
  (<https://www.gdcvault.com/play/1025530/>, payant), Ghost of Tsushima GDC
  2021 « Procedural Grass » (<https://gdcvault.com/play/1027033/>) et
  « Blowing from the West » sur le vent (<https://gdcvault.com/play/1027124/>,
  vidéo <https://www.youtube.com/watch?v=d61_o4CGQd8>). Une conférence
  Naughty Dog dédiée au vent du feuillage : pas trouvée **[à vérifier]**.

## 2. Du squelette à la géométrie

- **Repères.** Le repère de Frenet est indéfini aux points d'inflexion et se
  retourne ; il faut un repère à rotation minimale. Wang, Jüttler, Zheng,
  Liu 2008 (ACM TOG 27(1), <https://dl.acm.org/doi/10.1145/1330511.1330513>,
  PDF <https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/Computation-of-rotation-minimizing-frames.pdf>),
  **double réflexion** [lu], ordre quatre contre ordre deux pour la
  projection de Klok ou la rotation de Bloomenthal, sans dégénérescence
  quand les points sont presque alignés :

  ```
  v1 = x[i+1] − x[i] ; c1 = v1·v1
  rL = r[i] − (2/c1)(v1·r[i]) v1 ; tL = t[i] − (2/c1)(v1·t[i]) v1
  v2 = t[i+1] − tL ; c2 = v2·v2
  r[i+1] = rL − (2/c2)(v2·rL) v2 ; s[i+1] = t[i+1] × r[i+1]
  ```

  Dégénéré seulement si x[i+1] = x[i] ou v2 = 0 (on recopie alors le
  repère). Ez-Tree accumule des angles d'Euler par section à la place — ça
  marche mais peut vriller ; Weber-Penn notent qu'un clone ne doit pas
  rouler autour de z, sans quoi le maillage sort en sablier.
- **Anneaux.** Pour chaque nœud, `k` sommets `p + r(cos θ · r̂ + sin θ · ŝ)` ;
  k selon le rayon (tronc 8–12, brindilles 3–4 ; sous un seuil, une ligne ou
  rien). Anneaux consécutifs reliés par 2k triangles ; même k le long d'une
  branche. Rayon par le modèle des tuyaux ou `ratioPower` ; le premier
  anneau borné au rayon de la porteuse à cet endroit.
- **Attache d'un enfant.** Faire partir l'enfant un peu à l'intérieur de la
  porteuse (−0,5 · r_parent le long de sa direction) pour cacher le premier
  anneau ; un « col » d'un ou deux segments dont le rayon tend vers celui de
  la porteuse fait un congé à bon marché. Pas de CSG.
- **Coordonnées d'image.** u = θ/2π (sommet de couture dupliqué), v =
  longueur d'arc cumulée / (2π · r_base) pour que les texels d'écorce restent
  à peu près carrés ; échelle par niveau pour les brindilles.
- **Normales.** Normale d'anneau = direction radiale mêlée à la pente de
  l'amincissement ; lissée entre anneaux.
- **Feuilles en cartes** : un rectangle, deux rectangles croisés (le
  « Double » d'Ez-Tree), ou des bouquets cuits dans un atlas ; test alpha.

## 3. Les feuilles et leur orientation

**Repère local recommandé** (celui de Sapling et d'Ez-Tree) : origine au
point d'attache du pétiole ; sommets `(−w/2, 0), (w/2, 0), (w/2, L),
(−w/2, L)` qui s'étendent le long de **+Y_feuille = pétiole → pointe** ;
**+Z_feuille = normale de la face** ; X_feuille en travers. Ez-Tree :
`[−W/2, L, 0], [−W/2, 0, 0], [W/2, 0, 0], [W/2, L, 0]`, pivot en Y = 0 [lu
dans la source] ; le rectangle de Sapling `(±0,5, 0, 0), (±0,5, 0, 1)`
s'étend en +Z avec la normale ±Y, pied à l'origine lui aussi.

**Placement.** Pour chaque feuille sur une brindille au paramètre t : axe
de pointe = direction de la brindille tournée de *downAngle* (autour du x
local de la brindille), puis de l'angle de phyllotaxie autour de l'axe de la
brindille (relatif à la feuille précédente). Phyllotaxie : spirale ou
alterne à 137,5° (l'angle d'or ; fractions de Fibonacci 1/2, 1/3, 2/5, 3/8 →
180, 120, 144, 135°), opposée à 180° avec les paires successives tournées de
90° (décussée), verticillée à 3+ par nœud à 360/n
(<https://royalsocietypublishing.org/rsif/article/16/151/20180850/>). Chez
Weber-Penn les feuilles sont des tiges de niveau 3, donc l'axe de pointe est
le « z de tige » et la normale de la face est le **y** de la tige, qui pour
une porteuse horizontale pointe vers le ciel — c'est pourquoi le défaut
regarde déjà en haut. Feuilles terminales : une ou un bouquet au bout, dans
l'axe de la brindille.

**Le couchage de Weber-Penn (§4.9) [lu]** : les feuilles « regardent vers
le haut et vers le dehors ». Avec la position p et la normale n de la
feuille dans le repère de l'arbre : `θ_pos = atan2(p.y, p.x)`,
`θ_bend = θ_pos − atan2(n.y, n.x)`, `rotateZ(bend · θ_bend)` (tourner la
face vers l'extérieur de l'axe du tronc) ; puis
`φ_bend = atan2(√(n.x² + n.y²), n.z)`, `rotateZ(−orientation) ;
rotateX(bend · φ_bend) ; rotateZ(orientation)` (incliner la face vers la
verticale). `bend` ∈ [0, 1]. tree-gen n'implémente que la première rotation
(la seconde est en commentaire) [lu]. Runions et al. ramènent simplement les
feuilles « à une orientation à peu près horizontale » en espace monde.
Équivalent pratique : `n' = normalize(lerp(n, haut, leafBend))`, puis
ré-orthogonaliser l'axe de pointe contre n' (garder la direction de la
pointe, corriger le roulis).

**Normale d'éclairage** : ne pas éclairer avec la normale de la face ;
prendre `normalize(lerp(faceNormal, normalize(p − centreCouronne), k ≈ 0,5–1))`
(« normales sphériques », le *Parent Puffiness* de SpeedTree [secondaire] ;
The Astronauts : « on a déformé l'information géométrique pour faire croire
au moteur d'éclairage que ces triangles plats ne sont pas plats »,
<https://www.theastronauts.com/2014/02/approached-3d-foliage-vanishing-ethan-carter/>).
Dessiner des deux côtés (pas d'élimination des faces arrière), retourner la
normale d'éclairage vers l'œil dans le fragment, ou dupliquer les rectangles
légèrement décalés (conseil de polycount, [secondaire]).

**Pièges** : pivot au centre du rectangle → la feuille transperce la
brindille et tourne autour du mauvais point ; axe de pointe le long de
−brindille → les feuilles poignardent le tronc (le « y pointe vers la
porteuse » de Weber-Penn rend l'erreur facile quand on échange y et z) ;
élimination des faces arrière → la moitié des feuilles disparaît, surtout
d'une caméra de dessus ; UV en miroir quand le second rectangle croisé est
fait en niant X ; feuilles posées à t < start sur du bois nu ; oubli du
downAngle → toutes les feuilles parallèles à la brindille ; image peinte
avec la tige en haut alors que le pied de la géométrie est en bas (aligner
l'atlas : la tige à v = 1 chez nous).

## 4. Rendu temps réel [le chapitre Crysis lu ; les budgets secondaires]

- **Vent** — GPU Gems 3 ch. 16 (Sousa,
  <https://developer.nvidia.com/gpugems/gpugems3/part-iii-rendering/chapter-16-vegetation-procedural-animation-and-shading-crysis>) :
  pliage principal `fBF = pos.z · bendScale ; fBF += 1 ; fBF *= fBF ;
  fBF = fBF · fBF − fBF ; newPos.xy += wind.xy · fBF ;
  pos = normalize(newPos) · origLength` (conserve la longueur) ; pliage de
  détail par les couleurs de sommet : R raideur du bord, G phase par feuille,
  B raideur de la feuille, A occlusion cuite ;
  `SmoothTriangleWave(x) = SmoothCurve(abs(frac(x + 0,5) · 2 − 1))`,
  `SmoothCurve = x · x · (3 − 2x)`. Ombrage : deux faces, translucidité ≈
  `(−N·L) · (E·L) · épaisseur`, ambiante hémisphérique depuis N.z.
- **Instanciation** : un maillage par variante d'espèce (5–10 graines), un
  tampon d'instances avec position, rotation, échelle, phase ; écorce et
  feuilles en deux tirages (opaque contre test alpha), le tirage des feuilles
  sans élimination.
- **Niveaux de détail** : 3–4 ; LOD0 complet, LOD1 sans les brindilles de
  niveau 3 et moitié moins de feuilles (les restantes agrandies pour garder
  la couverture — l'astuce `quality` de Weber-Penn), LOD2 tronc + branches
  principales + bouquets en rectangles croisés, LOD3 rectangles croisés ou
  imposteur octaédrique. Budgets rapportés : 50–800 triangles au loin,
  800–3 000 à mi-distance, plus pour un arbre héros
  (<https://www.simplygon.com/posts/b9c254b6-9ee1-47d3-b6aa-9418743e1f2a>,
  [secondaire]). Pour une caméra de dessus, 1 500–4 000 triangles au LOD0
  avec 150–400 rectangles de feuilles est une cible raisonnable.
- Alpha-to-coverage ou test alpha (Ez-Tree expose `alphaTest`) ; une
  pré-passe de profondeur aide contre le sur-dessin ; occlusion de couronne
  cuite en couleur de sommet.

## 5. Ce que `pz2-flora` en fait

**Gardé, et écrit dans `src/`** :

- Le modèle de Weber-Penn, à quatre niveaux, avec par niveau : nombre,
  longueur ± , angle ± (variation négative = pente pied/cime), rotation ±,
  courbure ±, segments, amincissement, fourches, ouverture ± . Global :
  silhouette (les huit `ShapeRatio`), hauteur ±, pied nu, fentes au pied,
  rayon, puissance, évasement, attirance vers le ciel. Voir `params.rs`.
- Les formules de longueur, de nombre d'enfants, de rayon, d'amincissement,
  d'évasement, d'angle d'écart à variation négative, d'attirance vers le
  ciel (pondérée par le sinus de l'inclinaison, ce qui est le
  `cos(orientation)` de l'article pour un repère qui regarde le ciel), et le
  compte des feuilles par `ShapeRatio(4)`. Voir `skeleton.rs`.
- Les fourches : dette par diffusion d'erreur, ouverture moins la
  déclinaison, écart des brins **autour de la verticale** avec la formule de
  l'article. Le rayon des brins suit le modèle des tuyaux (exposant 2,5)
  plutôt que l'article, qui ne l'amincit pas.
- Les tubes par repère à rotation minimale (double réflexion), un sommet de
  couture par anneau, `v` en longueur d'arc sur la circonférence du pied,
  bouchon à la pointe. Voir `mesh.rs`.
- Les feuilles : pivot au pied, pointe le long de `dir`, face = la
  direction la plus haute perpendiculaire à la pointe (le y de Weber-Penn),
  couchage par interpolation de rotation vers la verticale, roulis
  aléatoire borné, une feuille terminale dans l'axe. La normale d'éclairage
  est tirée vers la boule de la couronne (`leaf_shade`), renvoyée du côté de
  la face si elle était derrière, jamais vers le sol. L'image se lit la tige
  en bas (v = 1 au pied).
- Le nuanceur des modèles du jeu dessine déjà sans éliminer les faces
  arrière, fait frémir ce qui a un `cutout` non nul, et estompe par trame :
  le feuillage y passe tel quel.
- Les images de feuilles, détourées de leur fond magenta — voir `art.rs`. Le
  chêne, le bouleau et l'arbuste portent une feuille ; le sapin porte un
  **rameau d'aiguilles**, c'est-à-dire le bouquet cuit dont parle le §2 : un
  rectangle y vaut trente aiguilles, et c'est ce qui rend un conifère moins
  cher qu'un feuillu. Le détourage lit la couleur du fond sur le cadre de
  l'image et taille celle-ci sur ce qu'elle dessine, faute de quoi la feuille
  est posée quelques pour cent au-dessus de sa brindille et flotte.
- Un carrelage d'écorce sur le bois, posé par les coordonnées du §2 : une fois
  le tour de la tige, et la longueur d'arc en montant, donc des texels carrés.
  Le raccord du carrelage est mesuré par un test contre le grain de l'image.

**Laissé pour plus tard** :

- Les rectangles croisés, et plusieurs feuilles dans une même planche pour
  que deux voisines ne soient pas la même image.
- Une écorce à l'échelle du bois. Le carrelage fait une fois le tour de la
  tige quel que soit son rayon, donc le grain est agrandi sur une brindille
  de quatre centimètres. Ça ne se voit qu'en s'approchant beaucoup, et le
  remède — un carrelage à l'échelle du monde, répété autant de fois qu'il faut
  — demande un raccord parfait, que l'image n'a pas.
- Les écorces des autres espèces. Le bouleau n'en a pas : la sienne est lisse
  et blanche, celle du chêne le ferait brun.
- Les niveaux de détail et l'instanciation par graines : le jeu en aura
  besoin dès qu'on plantera une rue. Les quatre modèles font 8 000 à 40 000
  triangles, ce qui est un arbre héros, pas un arbre de fond.
- La colonisation d'espace, comme second générateur sur le même squelette ;
  l'élagage ; les lobes ; la courbure en S ; la rotation alternée
  (`nRotate` négatif).
- Les couleurs de sommet pour le vent de Crysis : le vent actuel est celui
  du nuanceur des modèles, par hauteur et par place.
