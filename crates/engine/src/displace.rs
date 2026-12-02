//! Displacement mapping : du relief en VRAIE géométrie.
//!
//! Une normal map ment sur l'ORIENTATION d'une surface qui reste plate.
//! C'est très efficace de loin, et ça se voit dès qu'on s'approche : les
//! briques ne se décalent pas quand on bouge (pas de parallaxe), elles ne
//! se font pas d'ombre entre elles, et le bord du mur reste une ligne
//! parfaitement droite.
//!
//! Ici on ne ment pas : on fabrique les triangles. Une grille fine, et
//! chaque sommet poussé selon une carte de hauteurs. Le relief devient
//! alors une propriété de la matière — les ombres, la parallaxe et la
//! silhouette suivent toutes seules, sans une ligne de code de plus.
//!
//! Deux décisions valent la peine d'être expliquées :
//!
//! - **On creuse, on ne gonfle pas.** La hauteur maximale de la carte
//!   correspond à la surface d'origine, et tout le reste s'enfonce.
//!   Gonfler ferait déborder les briques dans la pièce, et surtout
//!   ouvrirait des fentes dans les angles, là où deux murs se rejoignent.
//!   En creusant, le volume de la pièce reste exactement le même.
//!
//! - **Les normales viennent de la géométrie**, pas de la carte : on
//!   accumule les normales des faces sur leurs sommets. Une normale qui
//!   ne correspond pas à la surface réelle, c'est de l'énergie qui
//!   apparaît ou disparaît — précisément ce que notre test du four blanc
//!   traque. La normal map garde ensuite le détail plus fin que la
//!   maille, à force réduite.
//!
//! Tout est fonction pure des entrées : testable sans carte graphique.

use glam::Vec3;

/// Une carte de hauteurs en niveaux de gris, échantillonnable en continu.
/// 0 = le plus creux, 1 = la surface d'origine.
#[derive(Clone)]
pub struct HeightMap {
    width: u32,
    height: u32,
    /// Ligne par ligne, du haut vers le bas (convention des images).
    data: Vec<f32>,
}

impl HeightMap {
    /// À partir de valeurs déjà normalisées dans [0, 1].
    pub fn new(width: u32, height: u32, data: Vec<f32>) -> Option<Self> {
        if width == 0 || height == 0 || data.len() != (width * height) as usize {
            return None;
        }
        Some(Self {
            width,
            height,
            data,
        })
    }

    /// Depuis une image décodée. La luminance est lue en 16 bits quand
    /// la source en a : sur 3 cm de relief, 256 niveaux donnent des
    /// marches de 0,1 mm — visibles en lumière rasante.
    pub fn from_image(img: &image::DynamicImage) -> Self {
        let luma = img.to_luma16();
        let (width, height) = luma.dimensions();
        let data = luma
            .pixels()
            .map(|p| p.0[0] as f32 / u16::MAX as f32)
            .collect();
        Self {
            width,
            height,
            data,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height_px(&self) -> u32 {
        self.height
    }

    /// La carte RAMENÉE à ce que la grille peut porter.
    ///
    /// C'est le pendant exact des mipmaps de textures, côté géométrie.
    /// Une carte 2048² lue par une grille à 48 sommets/m sur une
    /// répétition de 2 m, c'est un sommet tous les 21 texels : les
    /// joints de mortier (une bande de 15 texels) tombent ENTRE deux
    /// sommets. Selon l'endroit où le sommet atterrit, il plonge de
    /// toute l'amplitude ou ne bouge pas — d'où des creux isolés au
    /// milieu des briques, des joints dentelés et des ombres qui
    /// cognent. Ce n'est pas du relief, c'est du CRÉNELAGE.
    ///
    /// La grille porte `tile × sommets/m` échantillons par répétition,
    /// donc au mieux la moitié autant de cycles (Nyquist) ; une carte
    /// de N texels en porte N/2. On divise donc par deux jusqu'à
    /// descendre à cette taille — moyenne 2×2, la carte se raccorde à
    /// elle-même, aucun bord à traiter. Le détail perdu n'est pas
    /// perdu pour l'image : c'est exactement celui que la normal map
    /// porte, et elle, elle est filtrée par le GPU.
    pub fn filtered_for(&self, tile: f32, vertices_per_meter: f32) -> HeightMap {
        let target = (tile * vertices_per_meter).max(1.0);
        let (mut w, mut h) = (self.width, self.height);
        let mut data = self.data.clone();
        while w % 2 == 0 && h % 2 == 0 && (w / 2) as f32 >= target {
            let (nw, nh) = (w / 2, h / 2);
            let mut next = vec![0.0f32; (nw * nh) as usize];
            for y in 0..nh {
                for x in 0..nw {
                    let (sx, sy) = ((x * 2) as usize, (y * 2) as usize);
                    let row = |r: usize| r * w as usize;
                    next[(y * nw + x) as usize] = 0.25
                        * (data[row(sy) + sx]
                            + data[row(sy) + sx + 1]
                            + data[row(sy + 1) + sx]
                            + data[row(sy + 1) + sx + 1]);
                }
            }
            data = next;
            w = nw;
            h = nh;
        }
        HeightMap {
            width: w,
            height: h,
            data,
        }
    }

    /// Une carte plate (pas de relief) — utile aux tests et au repli
    /// quand le fichier manque.
    pub fn flat() -> Self {
        Self {
            width: 1,
            height: 1,
            data: vec![1.0],
        }
    }

    fn texel(&self, x: i64, y: i64) -> f32 {
        // Répétition : la carte est faite pour se raccorder à elle-même.
        let x = x.rem_euclid(self.width as i64) as usize;
        let y = y.rem_euclid(self.height as i64) as usize;
        self.data[y * self.width as usize + x]
    }

    /// Hauteur en (u, v), interpolée entre les quatre texels voisins.
    /// Sans cette interpolation, la grille suivrait des marches d'escalier
    /// au lieu de la surface.
    pub fn sample(&self, u: f32, v: f32) -> f32 {
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let (x0, y0) = (fx.floor(), fy.floor());
        let (tx, ty) = (fx - x0, fy - y0);
        let (x0, y0) = (x0 as i64, y0 as i64);
        let top = self.texel(x0, y0) * (1.0 - tx) + self.texel(x0 + 1, y0) * tx;
        let bottom = self.texel(x0, y0 + 1) * (1.0 - tx) + self.texel(x0 + 1, y0 + 1) * tx;
        top * (1.0 - ty) + bottom * ty
    }
}

/// La commande : quel quad déplacer, avec quelle carte et quelle finesse.
pub struct Displacement<'a> {
    /// Un coin du quad, et ses deux arêtes (leur longueur donne sa taille).
    pub corner: Vec3,
    pub edge_u: Vec3,
    pub edge_v: Vec3,
    /// Taille en mètres d'une répétition de la carte.
    pub tile: f32,
    /// Profondeur du creux, en mètres.
    pub amplitude: f32,
    /// Finesse de la grille, en sommets par mètre. C'est LE curseur :
    /// il achète de la netteté avec de la mémoire et du temps de
    /// construction du BVH.
    pub vertices_per_meter: f32,
    /// Plage de hauteurs à étirer sur toute l'amplitude, sous la forme
    /// (bas, haut). `(0.0, 1.0)` prend la carte telle quelle.
    ///
    /// C'est le curseur GRATUIT, et souvent le plus utile. Une carte de
    /// briques passe l'essentiel de sa dynamique à décrire de légères
    /// différences de niveau entre briques ; les joints, eux, n'occupent
    /// qu'une fine bande sombre. Resserrer la plage sur cette bande
    /// creuse franchement les joints sans un triangle de plus.
    pub range: (f32, f32),
    /// Largeur, en mètres, de la BANDE DE COUTURE au bord du quad : le
    /// relief y revient progressivement à la surface d'origine, et le
    /// bord lui-même n'est pas déplacé du tout.
    ///
    /// C'est ce qui referme les fentes entre deux quads voisins qui ne
    /// partagent pas la même normale — les faces d'un cube, par
    /// exemple : chacune se creuse le long de SA normale, si bien que
    /// leurs bords s'écartent et laissent voir l'intérieur (une fente
    /// noire de l'épaisseur de l'amplitude, vue à l'écran sur l'arête
    /// supérieure du banc). Avec la bande, les deux bords retombent
    /// EXACTEMENT sur l'arête géométrique commune : la couture est
    /// étanche par construction, pas par epsilon.
    ///
    /// 0 = pas de couture (une surface isolée, ou déjà bordée par un
    /// voisin de même normale).
    pub edge_fade: f32,
    pub height: &'a HeightMap,
}

/// LE DISPLACEMENT D'UNE BOÎTE, cousu par construction.
///
/// Déplacer chaque face séparément le long de SA normale écarte les
/// bords des faces voisines : l'arête bâille de toute l'amplitude.
/// Coudre les bords (voir [`Displacement::edge_fade`]) referme le trou
/// mais pose un cadre plat qui, en vue rasante, DEVIENT la silhouette
/// — on perd exactement ce qu'on venait chercher.
///
/// La méthode standard (tessellation, Nanite Displacement, micro-meshes)
/// tient en deux règles, appliquées ici :
///
/// 1. **On déplace le long de la normale PARTAGÉE**, pas de celle de la
///    face : au voisinage d'une arête, la direction se fond vers la
///    moyenne des deux faces (un chanfrein). Les deux côtés bougent
///    alors ENSEMBLE, et la couture tient sans bande plate.
/// 2. **La hauteur ne dépend pas des UV d'une face** mais de la
///    POSITION : lecture TRIPLANAIRE, pondérée par la normale. Le même
///    point de l'arête lit donc la même hauteur des deux côtés.
///
/// Les positions de base sont arrondies au centième de millimètre
/// avant tout calcul : deux faces qui atteignent un point d'arête par
/// des chemins flottants différents obtiennent quand même le MÊME
/// point, donc le même déplacement. L'étanchéité ne repose pas sur un
/// epsilon de comparaison, mais sur une entrée identique.
#[derive(Clone, Copy)]
pub struct BoxDisplacement<'a> {
    pub center: Vec3,
    /// Demi-dimensions de la boîte.
    pub half: Vec3,
    /// Taille en mètres d'une répétition de la carte.
    pub tile: f32,
    /// Profondeur du creux, en mètres.
    pub amplitude: f32,
    pub vertices_per_meter: f32,
    pub range: (f32, f32),
    /// Largeur du CHANFREIN, en mètres : la bande, autour des arêtes,
    /// où la direction de déplacement passe de la normale d'une face à
    /// la moyenne des deux. Ce n'est pas une couture (le relief y vit
    /// pleinement), c'est un raccord de DIRECTION.
    pub bevel: f32,
    pub height: &'a HeightMap,
}

impl BoxDisplacement<'_> {
    /// La normale PARTAGÉE en un point de la boîte : celle de la face
    /// en plein milieu, la moyenne des deux sur une arête, et le
    /// passage continu de l'une à l'autre dans le chanfrein.
    pub fn shared_normal(&self, p: Vec3) -> Vec3 {
        let b = self.bevel.max(1e-6);
        let mut n = Vec3::ZERO;
        for i in 0..3 {
            let d = p[i].abs() - (self.half[i] - b);
            if d > 0.0 {
                let t = (d / b).clamp(0.0, 1.0);
                // smoothstep : la direction ne casse pas à l'entrée du
                // chanfrein, donc la surface non plus.
                n[i] = p[i].signum() * t * t * (3.0 - 2.0 * t);
            }
        }
        n.normalize_or(Vec3::Y)
    }

    /// La hauteur en un point, lue en TRIPLANAIRE : trois projections
    /// planes mélangées au carré de la normale. Fonction de la seule
    /// position — c'est ce qui rend les arêtes cohérentes.
    pub fn height_at(&self, p: Vec3, n: Vec3) -> f32 {
        let w = Vec3::new(n.x * n.x, n.y * n.y, n.z * n.z);
        let sum = (w.x + w.y + w.z).max(1e-6);
        let t = self.tile.max(1e-6);
        let sample = |u: f32, v: f32| self.height.sample(u / t, v / t);
        let h = (w.x * sample(p.z, p.y) + w.y * sample(p.x, p.z) + w.z * sample(p.x, p.y))
            / sum;
        remap(h, self.range)
    }
}

/// Fabrique la boîte déplacée (voir [`BoxDisplacement`]).
pub fn displace_box(cmd: &BoxDisplacement) -> DisplacedSurface {
    // La carte d'abord RAMENÉE à la finesse de la grille (voir
    // [`HeightMap::filtered_for`]) : sans ça, la grille échantillonne au
    // hasard une carte bien plus fine qu'elle, et le relief crénèle.
    let filtered = cmd.height.filtered_for(cmd.tile, cmd.vertices_per_meter);
    let cmd = &BoxDisplacement {
        height: &filtered,
        ..*cmd
    };
    // Le centième de millimètre : sous la précision de tout ce qu'on
    // rend, et bien au-dessus du bruit flottant des deux chemins.
    let snap = |v: Vec3| -> Vec3 {
        Vec3::new(
            (v.x * 1e5).round() / 1e5,
            (v.y * 1e5).round() / 1e5,
            (v.z * 1e5).round() / 1e5,
        )
    };
    let mut positions: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    // Les six faces : l'axe de la normale, son signe, et les deux axes
    // tangents pris dans l'ordre qui fait sortir u × v (sinon le relief
    // se creuse à l'envers — le dessus du banc a montré ce qu'un
    // produit vectoriel retourné donne : les joints en relief et les
    // briques en creux).
    const FACES: [(usize, f32, usize, usize); 6] = [
        (0, 1.0, 2, 1),  // +X : u = −Z, v = +Y
        (0, -1.0, 2, 1), // −X
        (1, 1.0, 2, 0),  // +Y : u = +Z, v = +X
        (1, -1.0, 2, 0), // −Y
        (2, 1.0, 0, 1),  // +Z : u = +X, v = +Y
        (2, -1.0, 0, 1), // −Z
    ];
    for (axis, sign, ua, va) in FACES {
        let span_u = cmd.half[ua] * 2.0;
        let span_v = cmd.half[va] * 2.0;
        let cols = ((span_u * cmd.vertices_per_meter).round() as u32).max(1);
        let rows = ((span_v * cmd.vertices_per_meter).round() as u32).max(1);
        let (nu, nv) = (cols + 1, rows + 1);
        let base = positions.len() as u32;
        for j in 0..nv {
            for i in 0..nu {
                let fu = i as f32 / cols as f32;
                let fv = j as f32 / rows as f32;
                let mut p = Vec3::ZERO;
                p[axis] = sign * cmd.half[axis];
                // Le sens de u suit le signe de la face : sans ça, une
                // face sur deux serait retournée (triangles à l'envers).
                p[ua] = (fu * 2.0 - 1.0) * cmd.half[ua] * sign;
                p[va] = (fv * 2.0 - 1.0) * cmd.half[va];
                let p = snap(p);
                let n = cmd.shared_normal(p);
                let h = cmd.height_at(p, n);
                positions.push(cmd.center + p + n * ((h - 1.0) * cmd.amplitude));
                // Les UV restent PLANAIRES par face : le motif se coupe
                // donc à l'arête, comme au coin d'un vrai mur. C'est la
                // géométrie qu'on vient de rendre continue, pas le
                // dessin — le faire traverser demanderait un shading
                // triplanaire, côté shader.
                uvs.push([p[ua] / cmd.tile, p[va] / cmd.tile]);
            }
        }
        for j in 0..rows {
            for i in 0..cols {
                let a = base + j * nu + i;
                let (b, c, d) = (a + 1, a + nu + 1, a + nu);
                indices.extend_from_slice(&[a, b, c, a, c, d]);
            }
        }
    }
    let normals = accumulate_normals(&positions, &indices, Vec3::Y);
    DisplacedSurface {
        positions,
        normals,
        uvs,
        indices,
    }
}

/// Une surface déplacée : des sommets et les triangles qui les relient.
pub struct DisplacedSurface {
    pub positions: Vec<Vec3>,
    pub normals: Vec<Vec3>,
    pub uvs: Vec<[f32; 2]>,
    /// Trois indices par triangle.
    pub indices: Vec<u32>,
}

impl DisplacedSurface {
    pub fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }
}

/// Étire la plage (bas, haut) sur [0, 1] et coupe ce qui déborde.
fn remap(h: f32, (lo, hi): (f32, f32)) -> f32 {
    if (hi - lo).abs() < 1e-6 {
        return h;
    }
    ((h - lo) / (hi - lo)).clamp(0.0, 1.0)
}

/// La surface paramétrée : (fu, fv) dans [0,1]² → un point du monde.
/// Partagée par les deux triangulations, pour qu'elles décrivent
/// EXACTEMENT la même surface — c'est ce qui rend leur comparaison
/// honnête.
struct Surface<'a> {
    cmd: &'a Displacement<'a>,
    span_u: f32,
    span_v: f32,
    plane_normal: Vec3,
}

impl<'a> Surface<'a> {
    fn new(cmd: &'a Displacement<'a>) -> Self {
        Self {
            cmd,
            span_u: cmd.edge_u.length(),
            span_v: cmd.edge_v.length(),
            // La normale du plan, vers l'intérieur de la pièce : c'est
            // la direction dans laquelle on creuse (à l'envers).
            plane_normal: cmd.edge_u.cross(cmd.edge_v).normalize_or_zero(),
        }
    }

    fn uv(&self, fu: f32, fv: f32) -> [f32; 2] {
        // Les UV sont en unités MONDE divisées par la taille de tuile :
        // le motif garde sa taille réelle quel que soit le mur.
        [
            fu * self.span_u / self.cmd.tile,
            fv * self.span_v / self.cmd.tile,
        ]
    }

    /// Hauteur normalisée en (fu, fv) : 1 = la surface d'origine.
    fn height(&self, fu: f32, fv: f32) -> f32 {
        let uv = self.uv(fu, fv);
        let h = remap(self.cmd.height.sample(uv[0], uv[1]), self.cmd.range);
        // La BANDE DE COUTURE : le relief se retire au bord du quad,
        // jusqu'à 1 (surface d'origine) sur le bord même — voir
        // `Displacement::edge_fade`.
        let band = self.cmd.edge_fade;
        if band <= 0.0 {
            return h;
        }
        // La distance au bord LE PLUS PROCHE, en mètres.
        let du = (fu * self.span_u).min((1.0 - fu) * self.span_u);
        let dv = (fv * self.span_v).min((1.0 - fv) * self.span_v);
        let d = du.min(dv);
        // smoothstep : la pente est nulle des deux côtés, donc la
        // normale ne casse pas à l'entrée de la bande.
        let t = (d / band).clamp(0.0, 1.0);
        let w = t * t * (3.0 - 2.0 * t);
        1.0 + (h - 1.0) * w
    }

    fn position(&self, fu: f32, fv: f32, h: f32) -> Vec3 {
        let base = self.cmd.corner + self.cmd.edge_u * fu + self.cmd.edge_v * fv;
        // h = 1 : la surface d'origine. h = 0 : creusé à fond.
        base + self.plane_normal * ((h - 1.0) * self.cmd.amplitude)
    }
}

/// Les normales, depuis la géométrie elle-même : chaque face verse sa
/// normale à ses trois sommets. Le produit vectoriel n'est PAS normalisé
/// avant l'accumulation — sa longueur vaut le double de l'aire du
/// triangle, ce qui pondère naturellement les grandes faces.
fn accumulate_normals(positions: &[Vec3], indices: &[u32], fallback: Vec3) -> Vec<Vec3> {
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let face = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
        normals[i0] += face;
        normals[i1] += face;
        normals[i2] += face;
    }
    for n in normals.iter_mut() {
        // Un carreau parfaitement plat peut donner un vecteur nul :
        // on retombe alors sur la normale du plan.
        *n = n.normalize_or(fallback);
    }
    normals
}

/// Fabrique la géométrie déplacée.
pub fn displace(cmd: &Displacement) -> DisplacedSurface {
    let span_u = cmd.edge_u.length();
    let span_v = cmd.edge_v.length();
    // Au moins un carreau, même sur une surface minuscule.
    let cols = ((span_u * cmd.vertices_per_meter).round() as u32).max(1);
    let rows = ((span_v * cmd.vertices_per_meter).round() as u32).max(1);
    // Une grille de n carreaux a n+1 sommets par côté.
    let (nu, nv) = (cols + 1, rows + 1);
    let s = Surface::new(cmd);

    let mut positions = Vec::with_capacity((nu * nv) as usize);
    let mut uvs = Vec::with_capacity((nu * nv) as usize);
    for j in 0..nv {
        let fv = j as f32 / rows as f32;
        for i in 0..nu {
            let fu = i as f32 / cols as f32;
            uvs.push(s.uv(fu, fv));
            positions.push(s.position(fu, fv, s.height(fu, fv)));
        }
    }

    let mut indices = Vec::with_capacity((cols * rows * 6) as usize);
    for j in 0..rows {
        for i in 0..cols {
            let a = j * nu + i;
            let (b, c, d) = (a + 1, a + nu + 1, a + nu);
            indices.extend_from_slice(&[a, b, c, a, c, d]);
        }
    }

    let normals = accumulate_normals(&positions, &indices, s.plane_normal);
    DisplacedSurface {
        positions,
        normals,
        uvs,
        indices,
    }
}

// ------------------------------------------------ version adaptative --

/// Réglages de la subdivision adaptative.
pub struct Adaptive {
    /// Écart maximal toléré, en mètres, entre la surface triangulée et
    /// la carte de hauteurs. C'est le VRAI curseur de qualité : on ne
    /// demande plus « autant de triangles », mais « au plus tant
    /// d'erreur » — et la subdivision les place là où il en faut.
    pub max_error: f32,
    /// Taille d'un carreau de départ, en mètres, avant toute
    /// subdivision. Il en faut assez pour que la structure grossière du
    /// motif soit vue ; en dessous, l'estimation d'erreur peut conclure
    /// à tort qu'un carreau est plat.
    pub base_cell: f32,
    /// Profondeur maximale. Chaque niveau divise la taille par deux :
    /// avec `base_cell` = 0,4 m et 5 niveaux, le carreau le plus fin
    /// fait 1,25 cm.
    pub max_level: u32,
}

/// Une cellule du quadtree : sa profondeur et sa position à ce niveau.
type Cell = (u32, u32, u32);

/// Le quadtree, adapté au contenu puis équilibré.
struct QuadTree {
    /// Tous les nœuds, feuilles ET internes : `true` = feuille.
    nodes: std::collections::HashMap<Cell, bool>,
    base_cols: u32,
    base_rows: u32,
}

impl QuadTree {
    /// Le nœud (level, i, j) existe-t-il et a-t-il des enfants ?
    fn has_children(&self, cell: Cell) -> bool {
        matches!(self.nodes.get(&cell), Some(false))
    }

    /// Le voisin d'une cellule dans une direction, AU MÊME NIVEAU.
    /// `None` si on sort de la surface.
    fn neighbour(&self, (level, i, j): Cell, dir: usize) -> Option<Cell> {
        let (cols, rows) = (self.base_cols << level, self.base_rows << level);
        let (di, dj): (i64, i64) = match dir {
            0 => (0, -1), // bas (v-)
            1 => (1, 0),  // droite (u+)
            2 => (0, 1),  // haut (v+)
            _ => (-1, 0), // gauche (u-)
        };
        let (ni, nj) = (i as i64 + di, j as i64 + dj);
        if ni < 0 || nj < 0 || ni >= cols as i64 || nj >= rows as i64 {
            return None;
        }
        Some((level, ni as u32, nj as u32))
    }

    fn leaves(&self) -> Vec<Cell> {
        let mut v: Vec<Cell> = self
            .nodes
            .iter()
            .filter(|(_, leaf)| **leaf)
            .map(|(c, _)| *c)
            .collect();
        // Ordre déterministe : les tests et les images de référence en
        // dépendent, et une HashMap ne promet rien.
        v.sort_unstable();
        v
    }
}

/// Fabrique la géométrie déplacée, en plaçant les triangles là où le
/// relief l'exige — et seulement là.
///
/// Le piège de l'adaptatif, ce sont les **T-jonctions** : deux carreaux
/// voisins de finesse différente ne partagent pas les mêmes sommets sur
/// leur arête commune, et la surface s'ouvre. En path tracing, une telle
/// fissure ne fait pas scintiller un pixel : elle laisse passer un rayon
/// à travers le mur. Deux garde-fous, dans cet ordre :
///
/// 1. la règle **2:1** — deux carreaux adjacents ne diffèrent jamais de
///    plus d'un niveau, obtenue en subdivisant jusqu'à stabilité ;
/// 2. la **couture** — un carreau dont le voisin est plus fin insère le
///    sommet milieu de l'arête partagée dans son propre contour, puis se
///    triangule en éventail. Les deux côtés utilisent alors exactement
///    les mêmes sommets.
///
/// L'étanchéité qui en résulte n'est pas une impression : c'est une
/// propriété combinatoire, vérifiée par un test (chaque arête interne
/// appartient à exactement deux triangles).
pub fn displace_adaptive(cmd: &Displacement, adaptive: &Adaptive) -> DisplacedSurface {
    let s = Surface::new(cmd);
    let base_cols = ((s.span_u / adaptive.base_cell).round() as u32).max(1);
    let base_rows = ((s.span_v / adaptive.base_cell).round() as u32).max(1);
    let max_level = adaptive.max_level;

    // Coordonnées entières sur la grille la plus fine : deux carreaux de
    // niveaux différents qui se touchent tombent ainsi sur des sommets
    // rigoureusement identiques, sans le moindre arrondi.
    let unit = 1u32 << max_level;
    let (grid_w, grid_h) = (base_cols * unit, base_rows * unit);
    let to_fu = |x: u32| x as f32 / grid_w as f32;
    let to_fv = |y: u32| y as f32 / grid_h as f32;

    // --- 1. Subdiviser là où la surface triangulée s'écarterait trop --
    let mut nodes: std::collections::HashMap<Cell, bool> = Default::default();
    let mut stack: Vec<Cell> = Vec::new();
    for j in 0..base_rows {
        for i in 0..base_cols {
            stack.push((0, i, j));
        }
    }
    while let Some(cell @ (level, i, j)) = stack.pop() {
        let step = unit >> level;
        let (x0, y0) = (i * step, j * step);
        let (x1_cell, y1_cell) = (x0 + step, y0 + step);
        // Erreur : l'écart maximal, sur un échantillonnage du carreau,
        // entre la vraie hauteur et le plan bilinéaire de ses 4 coins —
        // c'est-à-dire exactement ce que la triangulation en fera.
        let corners = [
            s.height(to_fu(x0), to_fv(y0)),
            s.height(to_fu(x1_cell), to_fv(y0)),
            s.height(to_fu(x0), to_fv(y1_cell)),
            s.height(to_fu(x1_cell), to_fv(y1_cell)),
        ];
        // Le nombre d'échantillons SUIT la taille du carreau en texels :
        // un pas d'échantillonnage plus large qu'un détail de la carte
        // le manque purement et simplement, et le carreau est déclaré
        // plat à tort. C'est le même piège que la grille qui enjambait
        // les joints — ici il se cache dans l'estimateur.
        let texels = (to_fu(x1_cell) - to_fu(x0)) * s.span_u / cmd.tile
            * cmd.height.width() as f32;
        let samples = (texels.ceil() as u32).clamp(4, 24);
        let mut error = 0.0f32;
        for sj in 0..=samples {
            let t = sj as f32 / samples as f32;
            for si in 0..=samples {
                let u = si as f32 / samples as f32;
                // Ce que la TRIANGULATION donnera, pas une interpolation
                // bilinéaire : les deux diffèrent nettement sur une
                // surface en selle, et c'est la triangulation qu'on
                // rendra. L'éventail part du coin (0,0), donc la
                // diagonale du carreau est u = t.
                let (c00, c10, c01, c11) = (corners[0], corners[1], corners[2], corners[3]);
                let interp = if t < u {
                    // triangle (0,0) → (1,0) → (1,1)
                    c00 + (c10 - c00) * (u - t) + (c11 - c00) * t
                } else {
                    // triangle (0,0) → (1,1) → (0,1)
                    c00 + (c11 - c00) * u + (c01 - c00) * (t - u)
                };
                let real = s.height(
                    to_fu(x0) + (to_fu(x1_cell) - to_fu(x0)) * u,
                    to_fv(y0) + (to_fv(y1_cell) - to_fv(y0)) * t,
                );
                error = error.max((real - interp).abs() * cmd.amplitude);
            }
        }
        if level < max_level && error > adaptive.max_error {
            nodes.insert(cell, false);
            for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                stack.push((level + 1, i * 2 + di, j * 2 + dj));
            }
        } else {
            nodes.insert(cell, true);
        }
    }

    // --- 2. Équilibrer : la règle 2:1 ---------------------------------
    // Une feuille dont un voisin est subdivisé DEUX fois plus finement
    // qu'elle verrait apparaître deux sommets pendants sur son arête,
    // que la couture (un seul point milieu) ne saurait pas absorber.
    let mut tree = QuadTree {
        nodes,
        base_cols,
        base_rows,
    };
    loop {
        let mut to_split = Vec::new();
        for cell @ (level, _, _) in tree.leaves() {
            if level >= max_level {
                continue;
            }
            for dir in 0..4 {
                // Le voisin au même niveau a-t-il des petits-enfants ?
                if let Some(n) = tree.neighbour(cell, dir) {
                    if tree.has_children(n) {
                        let (nl, ni, nj) = n;
                        let grandchildren = [
                            (nl + 1, ni * 2, nj * 2),
                            (nl + 1, ni * 2 + 1, nj * 2),
                            (nl + 1, ni * 2, nj * 2 + 1),
                            (nl + 1, ni * 2 + 1, nj * 2 + 1),
                        ];
                        if grandchildren.iter().any(|c| tree.has_children(*c)) {
                            to_split.push(cell);
                            break;
                        }
                    }
                }
            }
        }
        if to_split.is_empty() {
            break;
        }
        for cell @ (level, i, j) in to_split {
            tree.nodes.insert(cell, false);
            for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                tree.nodes.insert((level + 1, i * 2 + di, j * 2 + dj), true);
            }
        }
    }

    // --- 3. Trianguler, avec couture ----------------------------------
    let mut vertex_ids: std::collections::HashMap<(u32, u32), u32> = Default::default();
    let mut positions: Vec<Vec3> = Vec::new();
    let mut uvs: Vec<[f32; 2]> = Vec::new();
    let mut vertex_at = |x: u32, y: u32, positions: &mut Vec<Vec3>, uvs: &mut Vec<[f32; 2]>| {
        *vertex_ids.entry((x, y)).or_insert_with(|| {
            let (fu, fv) = (to_fu(x), to_fv(y));
            uvs.push(s.uv(fu, fv));
            positions.push(s.position(fu, fv, s.height(fu, fv)));
            (positions.len() - 1) as u32
        })
    };

    let mut indices: Vec<u32> = Vec::new();
    for cell @ (level, i, j) in tree.leaves() {
        let step = unit >> level;
        let (x0, y0) = (i * step, j * step);
        let (x1, y1) = (x0 + step, y0 + step);
        // Le contour, dans le sens direct. Un côté dont le voisin est
        // plus fin reçoit son point milieu : c'est LA couture.
        let corners = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)];
        let mids = [
            (x0 + step / 2, y0),
            (x1, y0 + step / 2),
            (x0 + step / 2, y1),
            (x0, y0 + step / 2),
        ];
        // dir : 0 = bas, 1 = droite, 2 = haut, 3 = gauche.
        let mut ring: Vec<u32> = Vec::with_capacity(8);
        for (k, corner) in corners.iter().enumerate() {
            ring.push(vertex_at(corner.0, corner.1, &mut positions, &mut uvs));
            // L'arête qui SUIT ce coin va vers le coin k+1 ; sa
            // direction est 0 (bas), 1 (droite), 2 (haut), 3 (gauche).
            let dir = k;
            let finer = tree
                .neighbour(cell, dir)
                .map(|n| tree.has_children(n))
                .unwrap_or(false);
            if finer {
                let m = mids[dir];
                ring.push(vertex_at(m.0, m.1, &mut positions, &mut uvs));
            }
        }
        // Deux triangulations selon le cas, pour ne jamais produire de
        // triangle DÉGÉNÉRÉ : un éventail depuis un coin ferait passer
        // par le coin, son point milieu et le coin suivant — trois
        // points alignés dès que le carreau est plat, donc un triangle
        // d'aire nulle. Une boîte englobante vide dans le BLAS, et une
        // normale indéfinie dans l'accumulation.
        if ring.len() == 4 {
            // Carreau ordinaire : la diagonale, deux demi-carrés.
            indices.extend_from_slice(&[ring[0], ring[1], ring[2]]);
            indices.extend_from_slice(&[ring[0], ring[2], ring[3]]);
        } else {
            // Carreau cousu : éventail depuis le CENTRE, qui donne des
            // triangles trapus. Ce sommet-là n'appartient qu'à ce
            // carreau, il ne met donc pas l'étanchéité en jeu.
            let (cx, cy) = (x0 + step / 2, y0 + step / 2);
            let centre = vertex_at(cx, cy, &mut positions, &mut uvs);
            for k in 0..ring.len() {
                indices.extend_from_slice(&[centre, ring[k], ring[(k + 1) % ring.len()]]);
            }
        }
    }

    let normals = accumulate_normals(&positions, &indices, s.plane_normal);
    DisplacedSurface {
        positions,
        normals,
        uvs,
        indices,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat_cmd(height: &HeightMap) -> Displacement<'_> {
        Displacement {
            corner: Vec3::new(-1.0, 0.0, 0.0),
            edge_u: Vec3::new(2.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 2.0, 0.0),
            tile: 1.0,
            amplitude: 0.1,
            vertices_per_meter: 4.0,
            range: (0.0, 1.0),
            edge_fade: 0.0,
            height,
        }
    }

    #[test]
    fn grille_de_la_bonne_taille() {
        let h = HeightMap::flat();
        let s = displace(&flat_cmd(&h));
        // 2 m à 4 sommets/m = 8 carreaux, donc 9 sommets par côté.
        assert_eq!(s.positions.len(), 9 * 9);
        assert_eq!(s.triangle_count(), 8 * 8 * 2);
        assert_eq!(s.normals.len(), s.positions.len());
        assert_eq!(s.uvs.len(), s.positions.len());
    }

    /// Une carte plate ne doit RIEN déplacer : le quad reste le quad.
    /// C'est le test qui attrape une inversion de signe ou un décalage
    /// d'un demi-texel dans l'échantillonnage.
    #[test]
    fn carte_plate_laisse_le_quad_intact() {
        let h = HeightMap::flat();
        let s = displace(&flat_cmd(&h));
        for p in &s.positions {
            assert!(
                p.z.abs() < 1e-6,
                "une carte plate a pourtant déplacé un sommet en z = {}",
                p.z
            );
        }
        for n in &s.normals {
            assert!((n.length() - 1.0).abs() < 1e-5, "normale non unitaire");
            assert!(
                (n.z - 1.0).abs() < 1e-5,
                "sur un quad plat la normale doit être celle du plan, pas {n:?}"
            );
        }
    }

    /// Le relief CREUSE : aucun sommet ne doit dépasser la surface
    /// d'origine, sous peine de percer le mur d'à côté dans un angle.
    #[test]
    fn le_relief_ne_deborde_jamais() {
        let h = HeightMap::new(4, 4, (0..16).map(|i| i as f32 / 15.0).collect()).unwrap();
        let cmd = flat_cmd(&h);
        let s = displace(&cmd);
        for p in &s.positions {
            assert!(
                p.z <= 1e-6,
                "un sommet dépasse du plan (z = {}) — le mur va percer",
                p.z
            );
            assert!(
                p.z >= -cmd.amplitude - 1e-6,
                "un sommet creuse plus loin que l'amplitude demandée (z = {})",
                p.z
            );
        }
    }

    /// Une pente régulière doit produire une normale inclinée du bon côté.
    /// Le signe d'une normale est exactement le genre d'erreur qui donne
    /// une image « presque juste » — et un éclairage faux.
    #[test]
    fn la_normale_suit_la_pente() {
        // Hauteur croissante selon x : la surface remonte vers +x, donc
        // sa normale bascule vers −x.
        let data: Vec<f32> = (0..64)
            .map(|i| (i % 8) as f32 / 7.0)
            .collect();
        let h = HeightMap::new(8, 8, data).unwrap();
        let s = displace(&Displacement {
            vertices_per_meter: 8.0,
            ..flat_cmd(&h)
        });
        // Un sommet au milieu, loin des bords où la carte se répète.
        let mid = s.positions.len() / 2 + 4;
        let n = s.normals[mid];
        assert!(
            n.x < -0.01,
            "la normale devrait pencher vers −x sur une pente montante, mais x = {}",
            n.x
        );
        assert!(n.z > 0.0, "la normale doit rester tournée vers la pièce");
    }

    /// Resserrer la plage doit CREUSER davantage : tout ce qui est sous
    /// le bas de la plage tombe au fond, tout ce qui est au-dessus du
    /// haut remonte à la surface.
    #[test]
    fn la_plage_accentue_le_relief() {
        // Deux niveaux : 0,4 (un « joint ») et 0,9 (une « brique »).
        let h = HeightMap::new(2, 1, vec![0.4, 0.9]).unwrap();
        let profondeur = |range| {
            let s = displace(&Displacement {
                tile: 1.0,
                vertices_per_meter: 16.0,
                range,
                ..flat_cmd(&h)
            });
            let min = s.positions.iter().map(|p| p.z).fold(f32::MAX, f32::min);
            let max = s.positions.iter().map(|p| p.z).fold(f32::MIN, f32::max);
            max - min
        };
        let brute = profondeur((0.0, 1.0));
        let accentuee = profondeur((0.4, 0.9));
        assert!(
            accentuee > brute * 1.5,
            "la plage resserrée devrait creuser bien plus : {accentuee} contre {brute}"
        );
        // Et elle ne doit toujours pas déborder de l'amplitude.
        assert!(accentuee <= 0.1 + 1e-6);
    }

    // ------------------------------------------- subdivision adaptative --

    /// Une carte de relief anisotrope : des bandes creusées (les
    /// « joints ») séparant de larges zones plates (les « briques »).
    /// C'est exactement le cas où l'adaptatif doit gagner.
    fn briques(n: u32) -> HeightMap {
        let data = (0..n * n)
            .map(|k| {
                let (x, y) = (k % n, k / n);
                let joint = x % (n / 4) < 2 || y % (n / 4) < 2;
                if joint {
                    0.0
                } else {
                    1.0
                }
            })
            .collect();
        HeightMap::new(n, n, data).unwrap()
    }

    /// Une carte LISSE (deux sinusoïdes). Contrairement aux briques, elle
    /// est continue — donc l'erreur d'une triangulation peut y devenir
    /// aussi petite qu'on veut en subdivisant. Une carte en marches, elle,
    /// garde une erreur irréductible à la hauteur de la marche : aucune
    /// subdivision finie ne rattrape une discontinuité.
    fn vagues(n: u32) -> HeightMap {
        let data = (0..n * n)
            .map(|k| {
                let (x, y) = ((k % n) as f32 / n as f32, (k / n) as f32 / n as f32);
                let t = (x * std::f32::consts::TAU).sin() * (y * std::f32::consts::TAU).cos();
                0.5 + 0.5 * t
            })
            .collect();
        HeightMap::new(n, n, data).unwrap()
    }

    fn adaptive_cmd(height: &HeightMap) -> Displacement<'_> {
        Displacement {
            corner: Vec3::ZERO,
            edge_u: Vec3::new(3.0, 0.0, 0.0),
            edge_v: Vec3::new(0.0, 2.0, 0.0),
            tile: 1.5,
            amplitude: 0.06,
            vertices_per_meter: 40.0,
            range: (0.0, 1.0),
            edge_fade: 0.0,
            height,
        }
    }

    /// Compte, pour chaque arête non orientée, le nombre de triangles
    /// qui la portent.
    fn edge_counts(s: &DisplacedSurface) -> std::collections::HashMap<(u32, u32), u32> {
        let mut counts = std::collections::HashMap::new();
        for tri in s.indices.chunks_exact(3) {
            for k in 0..3 {
                let (a, b) = (tri[k], tri[(k + 1) % 3]);
                *counts.entry((a.min(b), a.max(b))).or_insert(0) += 1;
            }
        }
        counts
    }

    /// LE test du maillage adaptatif : l'étanchéité. Une T-jonction
    /// laisse une arête portée par un seul triangle au milieu de la
    /// surface — donc une fissure par où un rayon traverse le mur.
    /// C'est une propriété combinatoire : elle se prouve, elle ne
    /// s'observe pas « à l'œil sur une capture ».
    #[test]
    fn le_maillage_adaptatif_est_etanche() {
        let h = briques(64);
        let s = displace_adaptive(
            &adaptive_cmd(&h),
            &Adaptive {
                max_error: 0.002,
                base_cell: 0.5,
                max_level: 4,
            },
        );
        // Les arêtes du bord de la surface : un seul triangle, c'est
        // normal. Toutes les autres doivent en avoir exactement deux.
        let bord = |i: u32| {
            let p = s.positions[i as usize];
            p.x <= 1e-6 || p.x >= 3.0 - 1e-6 || p.y <= 1e-6 || p.y >= 2.0 - 1e-6
        };
        let mut fissures = 0;
        for ((a, b), n) in edge_counts(&s) {
            if n == 2 {
                continue;
            }
            if n == 1 && bord(a) && bord(b) {
                continue; // arête de bordure, légitime
            }
            fissures += 1;
        }
        assert_eq!(
            fissures, 0,
            "{fissures} arêtes mal partagées : le maillage fuit (T-jonctions)"
        );
    }

    /// L'adaptatif doit TENIR sa promesse : nulle part la surface
    /// triangulée ne doit s'écarter de la carte de plus que l'erreur
    /// demandée. Sans ce test, « moins de triangles » pourrait juste
    /// vouloir dire « moins de relief ».
    ///
    /// Mesuré sur une carte LISSE : sur une carte en marches, l'erreur
    /// est bornée par la hauteur de la marche et aucune subdivision ne
    /// la fait descendre — ce serait tester l'impossible.
    #[test]
    fn l_erreur_reste_sous_le_seuil() {
        let h = vagues(64);
        let cmd = adaptive_cmd(&h);
        let max_error = 0.0015;
        let s = displace_adaptive(
            &cmd,
            &Adaptive {
                max_error,
                base_cell: 0.5,
                max_level: 6,
            },
        );
        // On mesure au centre de chaque triangle : la surface y vaut la
        // moyenne des trois sommets, la carte dit autre chose.
        let surface = Surface::new(&cmd);
        let mut pire = 0.0f32;
        for tri in s.indices.chunks_exact(3) {
            let p: Vec<Vec3> = tri.iter().map(|i| s.positions[*i as usize]).collect();
            let centre = (p[0] + p[1] + p[2]) / 3.0;
            let (fu, fv) = (centre.x / 3.0, centre.y / 2.0);
            let vrai = surface.position(fu, fv, surface.height(fu, fv));
            pire = pire.max((vrai - centre).length());
        }
        assert!(
            pire <= max_error * 2.0,
            "la surface s'écarte de {pire:.5} m pour une erreur demandée de {max_error} m"
        );
    }

    /// Le gain qui justifie tout. La comparaison doit être ÉQUITABLE :
    /// on oppose l'adaptatif à la grille uniforme qui a la même finesse
    /// que son niveau le plus profond — c'est-à-dire celle qui décrit le
    /// relief avec la même précision là où il y en a. Comparer à une
    /// grille plus grossière ne prouverait rien : elle serait moins
    /// chère parce que moins bonne.
    #[test]
    fn l_adaptatif_pose_moins_de_triangles() {
        let h = briques(64);
        let adaptive = Adaptive {
            max_error: 0.002,
            base_cell: 0.5,
            max_level: 5,
        };
        // Finesse du niveau le plus profond, en sommets par mètre.
        let finesse = (1u32 << adaptive.max_level) as f32 / adaptive.base_cell;
        let uniforme = displace(&Displacement {
            vertices_per_meter: finesse,
            ..adaptive_cmd(&h)
        })
        .triangle_count();
        let adaptatif = displace_adaptive(&adaptive_cmd(&h), &adaptive).triangle_count();
        // 1,4× : mesuré à 1,50× sur ce motif à plats FRANCS. Sur une
        // vraie photo de briques (grain de la pierre, faces légèrement
        // bombées), il n'y a presque pas de surface exactement plane et
        // le gain retombe autour de 1,15× — voir WALL_MAX_ERROR. Ce test
        // mesure donc le mécanisme, pas une promesse universelle.
        assert!(
            (adaptatif as f32) * 1.4 < uniforme as f32,
            "l'adaptatif pose {adaptatif} triangles contre {uniforme} en uniforme \
             à finesse égale : pas le gain attendu"
        );
    }

    /// Sur une carte plate, l'adaptatif ne doit rien subdiviser du tout.
    #[test]
    fn carte_plate_ne_subdivise_pas() {
        let h = HeightMap::flat();
        let s = displace_adaptive(
            &adaptive_cmd(&h),
            &Adaptive {
                max_error: 0.001,
                base_cell: 0.5,
                max_level: 5,
            },
        );
        // 6 × 4 carreaux de départ, 2 triangles chacun.
        assert_eq!(s.triangle_count(), 6 * 4 * 2);
    }

    /// L'échantillonnage bilinéaire lit bien AU CENTRE des texels et
    /// interpole entre eux.
    #[test]
    fn echantillonnage_bilineaire() {
        let h = HeightMap::new(2, 1, vec![0.0, 1.0]).unwrap();
        // Centres des deux texels : 0.25 et 0.75.
        assert!((h.sample(0.25, 0.5) - 0.0).abs() < 1e-5);
        assert!((h.sample(0.75, 0.5) - 1.0).abs() < 1e-5);
        // Pile entre les deux : la moyenne.
        assert!((h.sample(0.5, 0.5) - 0.5).abs() < 1e-5);
    }

    /// L'ARÊTE D'UN CUBE NE DOIT PAS BÂILLER. Deux faces qui se
    /// rejoignent à angle droit se creusent chacune le long de SA
    /// normale : sans bande de couture, leurs bords s'écartent de
    /// l'amplitude et laissent une fente ouverte (vue à l'écran sur le
    /// banc, 2026-08-24). Avec la bande, les deux bords retombent sur
    /// l'arête géométrique — au bit près, pas à epsilon près.
    #[test]
    fn deux_faces_perpendiculaires_partagent_leur_arete() {
        // Une carte pleine de creux : le pire cas.
        let h = HeightMap::new(4, 4, vec![
            0.0, 1.0, 0.2, 0.8,
            0.9, 0.1, 1.0, 0.0,
            0.3, 0.7, 0.0, 1.0,
            1.0, 0.0, 0.6, 0.4,
        ])
        .unwrap();
        let make = |corner: Vec3, u: Vec3, v: Vec3, fade: f32| {
            displace(&Displacement {
                corner,
                edge_u: u,
                edge_v: v,
                tile: 1.0,
                amplitude: 0.2,
                vertices_per_meter: 8.0,
                range: (0.0, 1.0),
                edge_fade: fade,
                height: &h,
            })
        };
        // Le dessus (normale +Y) et la face avant (normale +Z) du même
        // cube unité : elles partagent l'arête y = 1, z = 1.
        let arete = |s: &DisplacedSurface, sur: fn(&Vec3) -> bool| -> Vec<Vec3> {
            let mut v: Vec<Vec3> = s.positions.iter().copied().filter(|p| sur(p)).collect();
            v.sort_by(|a, b| a.x.total_cmp(&b.x));
            v
        };
        for (fade, cousu) in [(0.0, false), (0.15, true)] {
            let dessus = make(Vec3::new(0.0, 1.0, 0.0), Vec3::X, Vec3::Z, fade);
            let avant = make(Vec3::new(0.0, 0.0, 1.0), Vec3::X, Vec3::Y, fade);
            // Les sommets du dessus au bord z = 1, ceux de l'avant au
            // bord y = 1 : les mêmes points, si la couture tient.
            let a = arete(&dessus, |p| p.z > 0.999);
            let b = arete(&avant, |p| p.y > 0.999);
            assert_eq!(a.len(), b.len(), "pas le même nombre de sommets sur l'arête");
            assert!(!a.is_empty());
            let ecart = a
                .iter()
                .zip(&b)
                .map(|(p, q)| (*p - *q).length())
                .fold(0.0f32, f32::max);
            if cousu {
                assert!(ecart == 0.0, "l'arête bâille encore de {ecart} m malgré la couture");
            } else {
                assert!(
                    ecart > 0.05,
                    "sans couture, l'arête devrait bâiller (écart {ecart} m) —                      le test ne prouverait rien sinon"
                );
            }
        }
    }

    /// L'ÉTANCHÉITÉ, jugée sur le maillage lui-même : dans une boîte
    /// fermée, CHAQUE arête est partagée par exactement deux triangles.
    /// Une seule arête orpheline, c'est un trou — et c'est le seul
    /// critère qui ne dépende d'aucune tolérance.
    #[test]
    fn la_boite_deplacee_est_close() {
        let h = HeightMap::new(4, 4, vec![
            0.0, 1.0, 0.2, 0.8,
            0.9, 0.1, 1.0, 0.0,
            0.3, 0.7, 0.0, 1.0,
            1.0, 0.0, 0.6, 0.4,
        ])
        .unwrap();
        let cmd = BoxDisplacement {
            center: Vec3::new(3.0, -1.0, 2.0),
            half: Vec3::splat(1.0),
            tile: 1.0,
            amplitude: 0.3,
            vertices_per_meter: 8.0,
            range: (0.0, 1.0),
            bevel: 0.15,
            height: &h,
        };
        let s = displace_box(&cmd);
        // Les arêtes, par POSITION (deux faces voisines ont des sommets
        // distincts dans le tableau, mais au même endroit).
        let key = |p: Vec3| -> [i64; 3] {
            [
                (p.x as f64 * 1e4).round() as i64,
                (p.y as f64 * 1e4).round() as i64,
                (p.z as f64 * 1e4).round() as i64,
            ]
        };
        let mut edges: std::collections::HashMap<([i64; 3], [i64; 3]), u32> =
            std::collections::HashMap::new();
        for tri in s.indices.chunks_exact(3) {
            for (a, b) in [(0, 1), (1, 2), (2, 0)] {
                let (ka, kb) = (
                    key(s.positions[tri[a] as usize]),
                    key(s.positions[tri[b] as usize]),
                );
                let e = if ka <= kb { (ka, kb) } else { (kb, ka) };
                *edges.entry(e).or_insert(0) += 1;
            }
        }
        let ouvertes = edges.values().filter(|&&n| n == 1).count();
        assert_eq!(ouvertes, 0, "{ouvertes} arêtes ouvertes : la boîte fuit");
        // Et le relief existe vraiment — sans quoi une boîte lisse
        // passerait le test précédent les doigts dans le nez. On
        // CREUSE, donc l'encombrement ne bouge pas : ce qu'il faut
        // compter, ce sont les sommets rentrés sous la peau d'origine.
        let creuses = s
            .positions
            .iter()
            .filter(|p| {
                let q = **p - cmd.center;
                (0..3)
                    .map(|i| q[i].abs() / cmd.half[i])
                    .fold(0.0f32, f32::max)
                    < 1.0 - 1e-3
            })
            .count();
        assert!(
            creuses > s.positions.len() / 10,
            "presque rien n'est creusé : {creuses} sommets sur {}",
            s.positions.len()
        );
    }

    /// La normale PARTAGÉE : celle de la face au milieu, la bissectrice
    /// sur l'arête. C'est elle qui fait tenir la couture.
    #[test]
    fn la_normale_partagee_se_plie_sur_l_arete() {
        let h = HeightMap::flat();
        let cmd = BoxDisplacement {
            center: Vec3::ZERO,
            half: Vec3::splat(1.0),
            tile: 1.0,
            amplitude: 0.1,
            vertices_per_meter: 4.0,
            range: (0.0, 1.0),
            bevel: 0.2,
            height: &h,
        };
        // Plein milieu du dessus : la normale de la face.
        let n = cmd.shared_normal(Vec3::new(0.0, 1.0, 0.0));
        assert!((n - Vec3::Y).length() < 1e-5, "milieu de face : {n}");
        // Sur l'arête dessus/avant : la bissectrice des deux.
        let n = cmd.shared_normal(Vec3::new(0.0, 1.0, 1.0));
        let attendu = (Vec3::Y + Vec3::Z).normalize();
        assert!((n - attendu).length() < 1e-5, "arête : {n} au lieu de {attendu}");
    }

    /// Une carte en colonnes noir/blanc alternées : c'est la fréquence la
    /// plus haute qu'une image puisse porter, et AUCUNE grille de sommets
    /// ne peut la représenter. Filtrée à la finesse de la grille, elle
    /// doit devenir plate — pas être ré-échantillonnée au hasard.
    #[test]
    fn le_relief_trop_fin_pour_la_grille_devient_plat() {
        let n = 64u32;
        let data: Vec<f32> = (0..n * n)
            .map(|i| if (i % n) % 2 == 0 { 0.0 } else { 1.0 })
            .collect();
        let carte = HeightMap::new(n, n, data).unwrap();
        // 8 sommets par répétition : la carte doit descendre à 8 texels.
        let filtre = carte.filtered_for(1.0, 8.0);
        assert_eq!(filtre.width(), 8, "la carte n'est pas descendue");
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for y in 0..filtre.height_px() {
            for x in 0..filtre.width() {
                let h = filtre.texel(x as i64, y as i64);
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        assert!(
            hi - lo < 1e-5,
            "le crénelage a survécu au filtrage : {lo} à {hi}"
        );
    }

    /// Le pendant : ce que la grille PEUT porter doit survivre intact.
    /// Une carte coupée en deux moitiés garde tout son contraste.
    #[test]
    fn le_relief_que_la_grille_porte_survit() {
        let n = 64u32;
        let data: Vec<f32> = (0..n * n)
            .map(|i| if (i % n) < n / 2 { 0.0 } else { 1.0 })
            .collect();
        let carte = HeightMap::new(n, n, data).unwrap();
        let filtre = carte.filtered_for(1.0, 8.0);
        let (mut lo, mut hi) = (f32::MAX, f32::MIN);
        for y in 0..filtre.height_px() {
            for x in 0..filtre.width() {
                let h = filtre.texel(x as i64, y as i64);
                lo = lo.min(h);
                hi = hi.max(h);
            }
        }
        assert!(hi - lo > 0.99, "le contraste utile a été mangé : {lo} à {hi}");
    }

    /// Le crénelage vu de l'extérieur : sur une carte trop fine, la
    /// boîte déplacée doit sortir LISSE. Sans filtrage, des sommets
    /// isolés plongeaient de toute l'amplitude entre leurs voisins
    /// restés en surface — les creux noirs au milieu des briques.
    #[test]
    fn la_boite_ne_crenelle_pas_sur_une_carte_trop_fine() {
        let n = 256u32;
        let data: Vec<f32> = (0..n * n)
            .map(|i| if (i % n) % 2 == 0 { 0.0 } else { 1.0 })
            .collect();
        let carte = HeightMap::new(n, n, data).unwrap();
        let cmd = BoxDisplacement {
            center: Vec3::ZERO,
            half: Vec3::splat(1.0),
            tile: 1.0,
            amplitude: 0.2,
            vertices_per_meter: 16.0,
            range: (0.0, 1.0),
            bevel: 0.1,
            height: &carte,
        };
        let s = displace_box(&cmd);
        // Le dessus de la boîte, chanfrein exclu (là, la direction de
        // déplacement s'incline — c'est voulu) : tous les sommets
        // doivent y être à la même hauteur.
        let dessus: Vec<f32> = s
            .positions
            .iter()
            .filter(|p| p.y > 0.5 && p.x.abs() < 0.7 && p.z.abs() < 0.7)
            .map(|p| p.y)
            .collect();
        assert!(dessus.len() > 100, "pas assez de sommets sur le dessus");
        let lo = dessus.iter().cloned().fold(f32::MAX, f32::min);
        let hi = dessus.iter().cloned().fold(f32::MIN, f32::max);
        assert!(
            hi - lo < 1e-3,
            "la face crénèle encore : {} mm d'écart",
            (hi - lo) * 1000.0
        );
    }
}
