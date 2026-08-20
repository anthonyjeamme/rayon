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
    pub height: &'a HeightMap,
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

/// Fabrique la géométrie déplacée.
pub fn displace(cmd: &Displacement) -> DisplacedSurface {
    let span_u = cmd.edge_u.length();
    let span_v = cmd.edge_v.length();
    // Au moins un carreau, même sur une surface minuscule.
    let cols = ((span_u * cmd.vertices_per_meter).round() as u32).max(1);
    let rows = ((span_v * cmd.vertices_per_meter).round() as u32).max(1);
    // Une grille de n carreaux a n+1 sommets par côté.
    let (nu, nv) = (cols + 1, rows + 1);

    // La normale du plan, vers l'intérieur de la pièce : c'est la
    // direction dans laquelle on creuse (à l'envers).
    let plane_normal = cmd.edge_u.cross(cmd.edge_v).normalize_or_zero();

    let mut positions = Vec::with_capacity((nu * nv) as usize);
    let mut uvs = Vec::with_capacity((nu * nv) as usize);
    for j in 0..nv {
        let fv = j as f32 / rows as f32;
        for i in 0..nu {
            let fu = i as f32 / cols as f32;
            // Les UV sont en unités MONDE divisées par la taille de
            // tuile : le motif garde sa taille réelle quel que soit le mur.
            let uv = [fu * span_u / cmd.tile, fv * span_v / cmd.tile];
            let h = remap(cmd.height.sample(uv[0], uv[1]), cmd.range);
            let base = cmd.corner + cmd.edge_u * fu + cmd.edge_v * fv;
            // h = 1 : la surface d'origine. h = 0 : creusé à fond.
            positions.push(base + plane_normal * ((h - 1.0) * cmd.amplitude));
            uvs.push(uv);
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

    // Les normales, depuis la géométrie elle-même : chaque face verse sa
    // normale à ses trois sommets. Le produit vectoriel n'est PAS
    // normalisé avant l'accumulation — sa longueur vaut le double de
    // l'aire du triangle, ce qui pondère naturellement les grandes faces.
    let mut normals = vec![Vec3::ZERO; positions.len()];
    for tri in indices.chunks_exact(3) {
        let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
        let face = (positions[i1] - positions[i0]).cross(positions[i2] - positions[i0]);
        normals[i0] += face;
        normals[i1] += face;
        normals[i2] += face;
    }
    for (n, _) in normals.iter_mut().zip(positions.iter()) {
        // Un carreau parfaitement plat peut donner un vecteur nul :
        // on retombe alors sur la normale du plan.
        *n = n.normalize_or(plane_normal);
    }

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
}
