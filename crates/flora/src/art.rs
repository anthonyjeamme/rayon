//! Les images de feuilles : les détourer de leur fond.
//!
//! Une feuille est un rectangle percé par son image — voir [`crate::mesh`] —
//! et ce qui la perce est le canal d'opacité. Or une image sortie d'un
//! générateur d'images n'en a presque jamais : elle arrive sur un aplat de
//! couleur. On demande donc un **fond magenta** — voir [`KEY`] — parce que
//! c'est une couleur qu'aucune feuille ne porte, et on le retire ici.
//!
//! ## Ce que « retirer le fond » veut dire
//!
//! Trois choses, et les trois comptent.
//!
//! **L'opacité**, d'abord : un pixel devient d'autant plus transparent qu'il
//! est proche du fond. Pas un simple oui ou non — le bord d'une feuille est
//! peint en demi-teintes, et un détourage au couperet y laisse des marches
//! d'escalier.
//!
//! **La couleur**, ensuite, et c'est la même question dedans et dehors. Un
//! pixel du bord porte encore sa part de fond ; un pixel du dehors est le fond
//! tout entier. Le premier fait un liseré rose autour de la feuille, et c'est
//! la première chose qu'on voit sur un feuillage. Le second aussi, plus
//! discrètement : il n'est pas dessiné, mais il est quand même **lu**, parce
//! que l'échantillonneur mêle quatre pixels voisins et qu'un voisin resté
//! magenta reteinte le bord.
//!
//! On ne rattrape donc pas ces couleurs-là, on les **jette** : tout pixel qui
//! n'est pas franchement de la feuille reçoit la couleur de son voisin qui
//! l'est, de proche en proche. Ce qu'on perd est le dégradé peint sur les deux
//! pixels du bord, ce qu'on gagne est qu'il n'y a de magenta nulle part.
//!
//! Est « franchement de la feuille » un pixel opaque **et** qui ne penche pas
//! vers le fond. Penche vers le fond ce dont le vert est plus faible que le
//! rouge et le bleu à la fois : c'est ce qu'être magenta veut dire, et aucune
//! feuille, même rousse, n'est dans ce cas.
//!
//! Rien ici ne lit de fichier : ce module reçoit des pixels et en rend
//! d'autres. Qui ouvre le `.png` est le banc, ou le jeu.

use std::sync::Arc;

use crate::props::Picture;

use crate::skeleton::Rng;

/// Les images qu'un arbre porte, déjà décodées et déjà prêtes.
///
/// Deux, parce qu'un arbre a deux matières — voir [`crate::mesh`]. Ni l'une
/// ni l'autre n'est obligatoire : sans elles, le bois et le feuillage sortent
/// de leur couleur, ce qui reste lisible et ne demande aucun fichier.
///
/// Elles ne sont pas lues ici et ne le sont nulle part dans cette caisse.
/// Qui ouvre les `.png` est le banc, ou le jeu.
#[derive(Clone, Default)]
pub struct Art {
    /// Une feuille sur son fond, détourée par [`cut`]. Le rectangle d'une
    /// feuille la porte, la tige en bas.
    pub leaf: Option<Arc<Picture>>,
    /// Un carrelage d'écorce, recousu par [`tile`] : il n'a pas de fond à
    /// retirer, mais il se répète, donc ses bords doivent se rejoindre.
    pub bark: Option<Arc<Picture>>,
    /// Un carrelage de feuillage pour le fond d'un buisson taillé — voir
    /// [`crate::bush`]. Plein : c'est lui qu'on voit par les trous du
    /// feuillage, il n'a pas le droit d'en avoir.
    ///
    /// Sans fichier nommé, il est **tissé avec la feuille** — voir [`matted`].
    /// C'est ce que font les quatre modèles, et c'est le bon défaut : le fond
    /// se voit juste à côté des feuilles, donc il doit être de leur couleur.
    pub core: Option<Arc<Picture>>,
}

/// Le fond sur lequel on demande les images de feuilles : magenta plein.
///
/// Aucune feuille, aucune écorce, aucune ombre n'a cette couleur-là — c'est
/// tout ce qu'on lui demande. Un fond blanc ou noir serait dans les
/// demi-teintes de l'image, et le détourage mangerait la feuille.
pub const KEY: [u8; 3] = [255, 0, 255];

/// De combien le vert d'un fond vert doit dépasser son rouge et son bleu.
///
/// Le magenta ne va pas à tout : une fleur rose **est** du magenta pâli — son
/// vert est sous son rouge et sous son bleu —, et le détourage l'effacerait.
/// Le cerisier est donc demandé sur un vert pur, qui lui ne va qu'à une
/// branche sans feuilles. Cent : celui qu'on a reçu est à 30, 215, 25, et la
/// feuille la plus vive qu'on ait, celle du bouleau, n'a pas soixante d'écart.
/// Une feuille qui déborde du cadre reste ainsi une feuille qui déborde.
const VIVID: i16 = 100;

/// De combien un pixel peut pencher vers un fond vert et rester du sujet.
///
/// Un pétale blanc est gris neutre, et le bruit d'un générateur d'images le
/// fait pencher d'un côté ou de l'autre de quelques points. Contre le magenta
/// la même question ne se pose pas : rien de ce qu'on y peint n'est blanc.
const WHITE: i16 = 8;

/// La distance au fond en dessous de laquelle un pixel **est** le fond.
///
/// Quarante et non zéro : un générateur d'images ne rend pas un aplat exact.
/// Celui qu'on a rendait 254, 10, 246 là où on avait demandé 255, 0, 255.
const NEAR: f32 = 40.0;

/// Et au-dessus de laquelle il est pleinement la feuille.
///
/// Deux cents, parce qu'une feuille est à deux cent quarante-cinq du magenta :
/// un pixel moitié fond moitié feuille tombe alors à un peu plus d'un demi
/// d'opacité, c'est-à-dire juste du bon côté du seuil que le nuanceur applique
/// — voir `Part::cutout`.
const FAR: f32 = 200.0;

/// La distance du sujet au fond pour laquelle [`NEAR`] et [`FAR`] sont écrits :
/// celle d'une feuille sur un magenta plein.
const SPEC: f32 = 245.0;

/// En dessous de quelle part de [`SPEC`] une image est dite délavée, et ses
/// seuils ramenés à son échelle — voir [`reach`].
///
/// Quatre cinquièmes. Au-dessus, le sujet ressort de toute façon pleinement
/// opaque et il n'y a rien à corriger ; les trois feuillages qu'on a sont à
/// neuf dixièmes.
const LOOSE: f32 = 0.8;

/// À partir de quelle couverture on retire au pixel sa part de fond au lieu de
/// jeter sa couleur.
///
/// Un pixel du bord vaut `a` fois la feuille plus `1 - a` fois le fond : on
/// connaît le fond, on sait mesurer `a` — voir [`reach`] —, donc la couleur de
/// la feuille se retrouve exactement. C'est ce que fait un détoureur, et ça vaut mieux que
/// de recopier le voisin — mais seulement tant que `a` est assez grand : la
/// division par `a` multiplie par autant l'écart du fond à lui-même, et sous
/// un quart elle rend du bruit. En dessous, la couleur reste jetée et
/// l'étalement la remplace.
///
/// **C'est ce qui manquait à l'herbe.** Une feuille d'arbre est large : son
/// milieu est opaque, et le voisin qu'on recopie au bord est le bon. Un brin
/// d'herbe fait un pixel de large et n'a **pas** de milieu opaque — il n'a que
/// des bords, et il n'y avait rien à recopier. Chaque brin fin ressortait
/// bordé de rose, ce qui se voit de loin sur une pelouse entière.
const UNMIX: f32 = 0.25;

/// Sur combien de pixels la couleur de la feuille est étalée dans le vide.
///
/// Cinq : deux pour le bord peint en demi-teintes, trois pour le vide autour.
/// Au-delà on repeint un carré entier qui n'est jamais lu.
const SPREAD: usize = 5;

/// À partir de quelle opacité un pixel est dessiné.
///
/// Cent vingt-huit, c'est-à-dire un demi : le seuil même que le nuanceur
/// applique — voir `Part::cutout`. Ce qui décide du cadre de la feuille doit
/// être ce qui se voit à l'écran, et non ce que l'image porte.
const DRAWN: u8 = 128;

/// Combien de pixels de vide on garde autour de la feuille après la taille.
///
/// Deux, pour que le bord ne soit pas au ras. L'échantillonneur lit au-delà
/// du bord de l'image, et celui du décor **répète** : une feuille taillée au
/// ras irait chercher son autre côté.
const MARGIN: u32 = 2;

/// Sur quelle part de son côté un carrelage se fond dans lui-même, quand il
/// faut le recoudre — voir [`tile`].
///
/// Un douzième : assez large pour effacer un raccord franc, assez étroit pour
/// que la bande adoucie ne se lise pas elle-même comme une bande.
const BAND: usize = 12;

/// De combien le raccord d'un carrelage a le droit de dépasser son grain.
///
/// Un et demi. En dessous, les deux bords se ressemblent autant que deux
/// colonnes voisines du milieu, et il n'y a rien à recoudre : y toucher
/// n'ajouterait qu'une bande floue. Au-dessus, un trait apparaît à chaque
/// répétition, et sur un tronc il y en a une par mètre.
const JOINED: f32 = 1.5;

/// Cette image-là, détourée de son fond magenta.
///
/// Le fond est **lu sur l'image** et non supposé — voir [`background`]. Un
/// générateur d'images ne rend pas l'aplat qu'on lui demande : celui de la
/// feuille de chêne est sorti à 254, 10, 246, celui du rameau d'aiguilles à
/// 248, 50, 247. Détourer contre le magenta parfait laissait un voile rose
/// que seul le seuil du nuanceur rattrapait, et il ne l'aurait pas rattrapé
/// éternellement.
pub fn cut(picture: &Picture) -> Picture {
    cut_against(picture, background(picture))
}

/// La couleur du fond de cette image : la médiane de son cadre d'un pixel.
///
/// La médiane et non la moyenne : une pointe de feuille qui touche le bord
/// tire une moyenne et ne bouge pas une médiane.
///
/// Le résultat n'est gardé que s'il **penche vers le magenta**, c'est-à-dire
/// si son vert est sous son rouge et sous son bleu, ou s'il est d'un vert pur
/// — voir [`VIVID`]. Sinon on rend [`KEY`] : une image dont le cadre est vert
/// feuille n'est pas une feuille sur un fond, c'est une feuille qui déborde,
/// et lui retirer sa propre couleur l'effacerait.
pub fn background(picture: &Picture) -> [u8; 3] {
    let (w, h) = (picture.width as usize, picture.height as usize);
    // Une image qui ne porte pas les pixels qu'elle annonce : on ne va pas
    // tomber pour ça, on rend le fond qu'on avait demandé.
    if w < 2 || h < 2 || picture.rgba.len() < w * h * 4 {
        return KEY;
    }
    let mut edge: [Vec<u8>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut take = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        for c in 0..3 {
            edge[c].push(picture.rgba[i + c]);
        }
    };
    for x in 0..w {
        take(x, 0);
        take(x, h - 1);
    }
    for y in 1..h - 1 {
        take(0, y);
        take(w - 1, y);
    }
    let mut found = [0u8; 3];
    for c in 0..3 {
        edge[c].sort_unstable();
        found[c] = edge[c][edge[c].len() / 2];
    }
    match i16::from(found[1]) < i16::from(found[0].min(found[2])) || green(found) {
        true => found,
        false => KEY,
    }
}

/// Si ce fond-là est un vert pur plutôt qu'un magenta — voir [`VIVID`].
fn green(key: [u8; 3]) -> bool {
    i16::from(key[1]) - i16::from(key[0].max(key[2])) >= VIVID
}

/// De combien ce pixel penche vers le fond : au-dessus de zéro, il penche.
///
/// Contre le magenta, c'est de combien son vert est sous son rouge et son
/// bleu ; contre le vert, de combien il est au-dessus, moins [`WHITE`].
fn lean(p: &[u8], green_key: bool) -> i16 {
    let (r, g, b) = (i16::from(p[0]), i16::from(p[1]), i16::from(p[2]));
    match green_key {
        false => r.min(b) - g,
        true => g - r.max(b) - WHITE,
    }
}

/// De combien ce pixel-là s'écarte du fond.
fn away(p: &[u8], key: [f32; 3]) -> f32 {
    let c = [p[0] as f32, p[1] as f32, p[2] as f32];
    ((c[0] - key[0]).powi(2) + (c[1] - key[1]).powi(2) + (c[2] - key[2]).powi(2)).sqrt()
}

/// Les deux seuils du détourage, pour cette image-ci.
///
/// [`NEAR`] et [`FAR`] sont écrits pour un fond magenta plein, dont une
/// feuille est à [`SPEC`]. Les trois images d'arbre y sont — leur feuillage
/// est entre deux cent quinze et deux cent trente de leur fond —, et les
/// seuils écrits leur vont.
///
/// Une image rendue sur un magenta **délavé**, non : celui de la touffe
/// d'herbe est sorti à 189, 98, 158, et son herbe n'est qu'à cent vingt de là.
/// Les seuils d'origine y laissaient la touffe entière aux trois quarts de son
/// opacité — c'est-à-dire une herbe qu'on voit à travers, et non une herbe
/// détourée.
///
/// Alors on mesure ce que **cette image-ci** met entre son fond et son sujet,
/// et on ne ramène les seuils que si elle est franchement en dessous de ce
/// qu'ils supposent — [`LOOSE`]. Une image conforme garde exactement les
/// seuils d'avant, au bit près, et ce qui change ne change que pour celles qui
/// ne le sont pas.
///
/// Le sujet est ce qui ne penche pas vers le fond — le même test que plus bas,
/// à une marge près. Sans sujet du tout, il n'y a rien à mesurer et on garde
/// les seuils écrits.
///
/// Rend aussi **la distance mesurée elle-même**, qui est ce qu'un pixel
/// pleinement couvert met entre lui et le fond. C'est avec elle qu'on démêle
/// un pixel du bord — voir [`UNMIX`].
fn reach(rgba: &[u8], key: [f32; 3], green_key: bool) -> (f32, f32, f32) {
    let mut subject: Vec<f32> = rgba
        .chunks_exact(4)
        .filter(|p| lean(p, green_key) < -20)
        .map(|p| away(p, key))
        .collect();
    if subject.len() * 200 < rgba.len() / 4 {
        return (NEAR, FAR, SPEC);
    }
    subject.sort_unstable_by(f32::total_cmp);
    // Jamais zéro : c'est un diviseur, et une image dont le sujet est de la
    // couleur du fond n'a pas à rendre des couleurs infinies.
    let full = subject[subject.len() / 2].max(1.0);
    let scale = full / SPEC;
    match scale < LOOSE {
        true => (NEAR * scale, FAR * scale, full),
        false => (NEAR, FAR, full),
    }
}

/// La même, contre un autre fond.
///
/// **Une image qui porte déjà de la transparence n'est pas détourée** : son
/// auteur a fait le travail, et refaire le nôtre par-dessus rendrait opaque
/// tout ce qui n'est pas exactement de la couleur du fond. Elle passe quand
/// même par l'étalement, qui ne lui fait que du bien.
pub fn cut_against(picture: &Picture, key: [u8; 3]) -> Picture {
    let mut rgba = picture.rgba.clone();
    let keyed = !rgba.chunks_exact(4).any(|p| p[3] < 250);
    let green_key = green(key);
    if keyed {
        let k = [key[0] as f32, key[1] as f32, key[2] as f32];
        let (near, far, full) = reach(&rgba, k, green_key);
        for p in rgba.chunks_exact_mut(4) {
            let away = away(p, k);
            // Le pixel du bord est un mélange : tant de la feuille, le reste
            // du fond. On lui **retire** sa part de fond plutôt que de la
            // jeter — voir [`UNMIX`]. Ce qu'on retire se mesure sur la part
            // du pixel que la feuille couvre, et cette part-là est sa distance
            // au fond rapportée à celle de la feuille entière : un pixel à
            // mi-chemin est un pixel à moitié couvert. L'opacité, elle, est
            // mise en forme par les deux seuils et ne dit pas ça.
            //
            // Pas contre le vert. Ce calcul suppose que tout le sujet est à la
            // même distance du fond, et c'est vrai d'une feuille sur le
            // magenta ; d'un cerisier sur le vert, non : ses pétales blancs en
            // sont à deux cent soixante-dix, son bois sombre à cent quatre-
            // vingts. Le bois passerait pour un bord à demi couvert, et en
            // sortirait violet. Ses bords à lui sont jetés et recopiés, comme
            // avant [`UNMIX`] : il n'a pas de brin d'un pixel.
            let cover = (away / full).clamp(0.0, 1.0);
            if cover >= UNMIX && !green_key {
                for (c, k) in k.iter().enumerate() {
                    let clean = (f32::from(p[c]) - (1.0 - cover) * k) / cover;
                    p[c] = clean.clamp(0.0, 255.0).round() as u8;
                }
            }
            p[3] = (((away - near) / (far - near)).clamp(0.0, 1.0) * 255.0).round() as u8;
        }
    }
    // Qui porte une couleur qu'on peut recopier. Toujours : être opaque. En
    // plus, quand c'est nous qui avons détouré : ne pas pencher vers le
    // fond — voir [`lean`] ; contre le magenta, avoir le vert au-dessus du
    // rouge ou du bleu. Vrai de toutes les feuilles, y compris rousses — une
    // feuille rousse à 200, 60, 50 a encore son vert au-dessus de son bleu.
    //
    // Ce second point n'a pas de sens sur une image déjà détourée : il n'y a
    // plus de magenta à fuir, et il rejetterait un feuillage gris.
    let known: Vec<bool> = rgba
        .chunks_exact(4)
        .map(|p| {
            f32::from(p[3]) >= UNMIX * 255.0
                && (!keyed || lean(p, green_key) < 0)
        })
        .collect();
    spread(&mut rgba, known, picture.width, picture.height);
    trim(Picture { rgba, width: picture.width, height: picture.height })
}

/// L'image réduite à ce qu'elle dessine, plus [`MARGIN`].
///
/// **C'est ce qui empêche les feuilles de flotter.** Le rectangle d'une
/// feuille part de sa brindille — voir [`crate::mesh`] —, donc ce que porte le
/// bas de l'image se retrouve collé au bois. Or un générateur d'images cadre
/// large : celui du chêne a laissé vingt pixels de fond sous le pétiole, celui
/// du rameau trente. Ces pour-cent-là écartent la feuille de sa brindille, et
/// de près on voit le trou.
///
/// La taille corrige les quatre bords à la fois, donc la pointe touche aussi
/// le bout du rectangle. Et elle rend la proportion de l'image égale à celle
/// de son dessin, ce qui est le nombre qu'on pose dans `Tree::leaf_width`.
pub fn trim(picture: Picture) -> Picture {
    let (w, h) = (picture.width, picture.height);
    if w == 0 || h == 0 || picture.rgba.len() < (w * h * 4) as usize {
        return picture;
    }
    let (mut lo, mut hi) = ((w, h), (0u32, 0u32));
    for (i, p) in picture.rgba.chunks_exact(4).enumerate() {
        if p[3] < DRAWN {
            continue;
        }
        let (x, y) = (i as u32 % w, i as u32 / w);
        lo = (lo.0.min(x), lo.1.min(y));
        hi = (hi.0.max(x), hi.1.max(y));
    }
    // Rien de dessiné : il n'y a pas de cadre à trouver, et une image vide
    // vaut mieux qu'une image de zéro pixel de côté.
    if lo.0 > hi.0 {
        return picture;
    }
    let left = lo.0.saturating_sub(MARGIN);
    let top = lo.1.saturating_sub(MARGIN);
    let right = (hi.0 + MARGIN).min(w - 1);
    let bottom = (hi.1 + MARGIN).min(h - 1);
    let (cut_w, cut_h) = (right - left + 1, bottom - top + 1);
    if (cut_w, cut_h) == (w, h) {
        return picture;
    }
    let mut rgba = Vec::with_capacity((cut_w * cut_h * 4) as usize);
    for y in top..=bottom {
        let from = ((y * w + left) * 4) as usize;
        rgba.extend_from_slice(&picture.rgba[from..from + (cut_w * 4) as usize]);
    }
    Picture { rgba, width: cut_w, height: cut_h }
}

/// Ce carrelage-là, recousu là où ses bords ne se rejoignent pas.
///
/// Une écorce est **répétée** : une fois le tour de la tige en largeur, et
/// autant de fois qu'il faut en montant — un tronc de chêne en porte une par
/// mètre. Si le bord droit ne continue pas le bord gauche, un trait court le
/// long du tronc ; si le bas ne continue pas le haut, un trait en fait le tour
/// tous les mètres. Le second se voit le plus, puisqu'il revient.
///
/// Un générateur d'images rate souvent l'un des deux. Celui de l'écorce de
/// chêne a réussi les deux ; celui du bouleau a raté le haut et le bas, d'un
/// facteur cinq.
///
/// **Ce qu'on recoud coûte quelque chose** : un douzième de l'image devient un
/// fondu entre ses deux bords, donc une bande où le grain est doublé. C'est
/// pour ça qu'on ne recoud que ce qui en a besoin — voir [`JOINED`] — et que
/// l'image sort plus petite qu'elle n'est entrée.
pub fn tile(picture: Picture) -> Picture {
    let mut out = picture;
    if seam(&out, Axis::Down) > JOINED {
        out = fold(out, Axis::Down);
    }
    if seam(&out, Axis::Across) > JOINED {
        out = fold(out, Axis::Across);
    }
    out
}

/// Dans quel sens on regarde un raccord : les deux bords haut et bas, ou les
/// deux bords gauche et droit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Axis {
    /// Le haut contre le bas.
    Down,
    /// La gauche contre la droite.
    Across,
}

/// De combien les deux bords de cet axe s'écartent, en part du grain de
/// l'image.
///
/// Un pour un raccord aussi bon que le voisinage de deux rangées du milieu.
/// Cinq pour le bouleau avant qu'on le recouse.
///
/// C'est une mesure et non un jugement : ce qui décide est [`JOINED`], et le
/// banc s'en sert aussi pour dire ce qu'une image vaut.
pub fn seam(picture: &Picture, axis: Axis) -> f32 {
    let (w, h) = (picture.width as usize, picture.height as usize);
    if w < 4 || h < 4 || picture.rgba.len() < w * h * 4 {
        return 0.0;
    }
    let gap = |a: usize, b: usize| -> f32 {
        (0..3).map(|c| picture.rgba[a * 4 + c].abs_diff(picture.rgba[b * 4 + c]) as f32).sum()
    };
    let (edge, grain) = match axis {
        Axis::Down => (
            (0..w).map(|x| gap(x, (h - 1) * w + x)).sum::<f32>() / w as f32,
            (0..w).map(|x| gap((h / 2) * w + x, (h / 2 + 1) * w + x)).sum::<f32>() / w as f32,
        ),
        Axis::Across => (
            (0..h).map(|y| gap(y * w, y * w + w - 1)).sum::<f32>() / h as f32,
            (0..h).map(|y| gap(y * w + w / 2, y * w + w / 2 + 1)).sum::<f32>() / h as f32,
        ),
    };
    // Un grain nul est une image d'un seul aplat : elle se raccorde
    // parfaitement, et diviser par zéro n'apporterait rien.
    match grain > 1e-3 {
        true => edge / grain,
        false => 0.0,
    }
}

/// Replie le dernier douzième de cet axe sur le premier.
///
/// Ce qui sort est périodique par construction : sa dernière rangée est celle
/// qui précédait le repli dans l'image d'origine, et sa première est celle qui
/// la suivait.
fn fold(picture: Picture, axis: Axis) -> Picture {
    let (w, h) = (picture.width as usize, picture.height as usize);
    let side = match axis {
        Axis::Down => h,
        Axis::Across => w,
    };
    let band = side / BAND;
    if band == 0 || side <= band + 2 {
        return picture;
    }
    let (out_w, out_h) = match axis {
        Axis::Down => (w, h - band),
        Axis::Across => (w - band, h),
    };
    let mut rgba = vec![0u8; out_w * out_h * 4];
    for y in 0..out_h {
        for x in 0..out_w {
            // Où l'on est dans la bande de fondu, et ce qui doit s'y mêler :
            // la rangée d'en face, à un tour d'image de là.
            let k = match axis {
                Axis::Down => y,
                Axis::Across => x,
            };
            let here = (y * w + x) * 4;
            let dst = (y * out_w + x) * 4;
            if k >= band {
                rgba[dst..dst + 4].copy_from_slice(&picture.rgba[here..here + 4]);
                continue;
            }
            let far = match axis {
                Axis::Down => ((y + h - band) * w + x) * 4,
                Axis::Across => (y * w + x + w - band) * 4,
            };
            let t = k as f32 / band as f32;
            for c in 0..4 {
                let a = picture.rgba[far + c] as f32;
                let b = picture.rgba[here + c] as f32;
                rgba[dst + c] = (a + (b - a) * t).round().clamp(0.0, 255.0) as u8;
            }
        }
    }
    Picture { rgba, width: out_w as u32, height: out_h as u32 }
}

/// Étale la couleur des pixels opaques dans le vide autour d'eux, sans
/// toucher à leur opacité.
///
/// Ce que ça corrige ne se voit pas sur l'image et se voit à l'écran : là où
/// l'échantillonneur mêle un pixel de feuille à un pixel de vide, il faut que
/// le vide ait déjà la couleur de la feuille.
fn spread(rgba: &mut [u8], known: Vec<bool>, width: u32, height: u32) {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || rgba.len() < w * h * 4 || known.len() < w * h {
        return;
    }
    let mut known = known;
    for _ in 0..SPREAD {
        let settled = known.clone();
        let mut grew = false;
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if settled[i] {
                    continue;
                }
                let (mut sum, mut count) = ([0u32; 3], 0u32);
                for (dx, dy) in [(-1i32, 0i32), (1, 0), (0, -1), (0, 1)] {
                    let (nx, ny) = (x as i32 + dx, y as i32 + dy);
                    if nx < 0 || ny < 0 || nx >= w as i32 || ny >= h as i32 {
                        continue;
                    }
                    let j = ny as usize * w + nx as usize;
                    if !settled[j] {
                        continue;
                    }
                    for c in 0..3 {
                        sum[c] += rgba[j * 4 + c] as u32;
                    }
                    count += 1;
                }
                if count == 0 {
                    continue;
                }
                for c in 0..3 {
                    rgba[i * 4 + c] = (sum[c] / count) as u8;
                }
                known[i] = true;
                grew = true;
            }
        }
        if !grew {
            break;
        }
    }
}

/// Le côté du carrelage tissé par [`matted`], en pixels.
const WOVEN: u32 = 256;

/// Combien de fois chaque point du carrelage est recouvert par une feuille.
///
/// C'est la même idée que la densité d'un buisson — voir `crate::bush` — et
/// le même calcul : à quatre, ce qui reste nu est `exp(-2)`, un huitième. Le
/// fond de l'image le bouche déjà ; les quatre couches ne sont là que pour
/// qu'on ne voie pas où il est.
const LAYERS: f32 = 4.0;

/// De combien la taille d'une feuille varie d'une empreinte à l'autre.
const VARY: f32 = 0.35;

/// Un carrelage de feuillage **tissé avec la feuille elle-même** : la même
/// image, semée à toutes les tailles et dans tous les sens, sur un fond de sa
/// propre couleur moyenne.
///
/// C'est ce qu'on pose au fond d'un buisson taillé — voir `crate::bush`. Tissé
/// et non dessiné ailleurs, pour une raison qui décide de tout : le fond se
/// voit **par les trous du feuillage**, donc à côté des feuilles. Une image
/// venue d'autre part aurait son vert à elle et sa lumière à elle, et chaque
/// trou montrerait une autre plante derrière la première. Ici c'est la même
/// feuille, donc le même vert, forcément.
///
/// Il se répète : les empreintes qui dépassent d'un bord rentrent par l'autre.
/// Et il est **plein** — l'opacité est mise à fond partout —, sans quoi il ne
/// boucherait rien.
pub fn matted(leaf: &Picture, seed: u32) -> Picture {
    let side = WOVEN as usize;
    let mut rgba = vec![0u8; side * side * 4];
    let fill = average(leaf);
    for pixel in rgba.chunks_exact_mut(4) {
        pixel.copy_from_slice(&[fill[0], fill[1], fill[2], 255]);
    }
    if leaf.width == 0 || leaf.height == 0 {
        return Picture { rgba, width: WOVEN, height: WOVEN };
    }

    // La feuille tient sur un tiers du carrelage : plus grande, on reconnaît
    // les empreintes ; plus petite, le fond n'est plus qu'un aplat.
    let tall = WOVEN as f32 / 3.0;
    let wide = tall * leaf.width as f32 / leaf.height as f32;
    let stamps = (LAYERS * (side * side) as f32 / (tall * wide * 0.5)).round() as usize;

    let mut rng = Rng::new(seed);
    for _ in 0..stamps.min(4096) {
        let scale = 1.0 + rng.spread() * VARY;
        let (sin, cos) = (rng.unit() * std::f32::consts::TAU).sin_cos();
        let at = (rng.unit() * WOVEN as f32, rng.unit() * WOVEN as f32);
        // Le carré qui contient l'empreinte tournée, quelle que soit sa
        // rotation : sa diagonale.
        let half = (tall * tall + wide * wide).sqrt() * scale * 0.5;
        let from = (-half).floor() as i32;
        let to = half.ceil() as i32;
        for dy in from..=to {
            for dx in from..=to {
                // Le point de l'image d'origine qui tombe ici : la rotation à
                // l'envers, puis le retour au cadre de la feuille.
                let (x, y) = (dx as f32, dy as f32);
                let u = (x * cos + y * sin) / scale / wide + 0.5;
                let v = (-x * sin + y * cos) / scale / tall + 0.5;
                if !(0.0..1.0).contains(&u) || !(0.0..1.0).contains(&v) {
                    continue;
                }
                let sx = (u * leaf.width as f32) as u32;
                let sy = (v * leaf.height as f32) as u32;
                let src = ((sy * leaf.width + sx) * 4) as usize;
                let alpha = leaf.rgba[src + 3] as u32;
                if alpha == 0 {
                    continue;
                }
                let tx = (at.0 as i32 + dx).rem_euclid(WOVEN as i32) as usize;
                let ty = (at.1 as i32 + dy).rem_euclid(WOVEN as i32) as usize;
                let dst = (ty * side + tx) * 4;
                for k in 0..3 {
                    let over = leaf.rgba[src + k] as u32 * alpha;
                    let under = rgba[dst + k] as u32 * (255 - alpha);
                    rgba[dst + k] = ((over + under) / 255) as u8;
                }
            }
        }
    }
    Picture { rgba, width: WOVEN, height: WOVEN }
}

/// La couleur moyenne des pixels bien opaques d'une image. Gris moyen si elle
/// n'en a aucun.
fn average(picture: &Picture) -> [u8; 3] {
    let mut sum = [0u64; 3];
    let mut count = 0u64;
    for pixel in picture.rgba.chunks_exact(4) {
        if pixel[3] < DRAWN {
            continue;
        }
        for k in 0..3 {
            sum[k] += pixel[k] as u64;
        }
        count += 1;
    }
    match count {
        0 => [128, 128, 128],
        n => std::array::from_fn(|k| (sum[k] / n) as u8),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Une image à la main : un carré de feuille au milieu d'un fond magenta,
    /// avec un bord à demi mêlé.
    fn painted() -> Picture {
        let (w, h) = (8u32, 8u32);
        let leaf = [120u8, 180, 60];
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let c = match (x, y) {
                    (3..=4, 3..=4) => leaf,
                    // Le bord : moitié feuille, moitié fond.
                    (2..=5, 2..=5) => [
                        ((leaf[0] as u16 + KEY[0] as u16) / 2) as u8,
                        ((leaf[1] as u16 + KEY[1] as u16) / 2) as u8,
                        ((leaf[2] as u16 + KEY[2] as u16) / 2) as u8,
                    ],
                    _ => KEY,
                };
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        Picture { rgba, width: w, height: h }
    }

    fn at(p: &Picture, x: u32, y: u32) -> [u8; 4] {
        let i = ((y * p.width + x) * 4) as usize;
        [p.rgba[i], p.rgba[i + 1], p.rgba[i + 2], p.rgba[i + 3]]
    }

    /// Le fond s'en va, la feuille reste, et le bord à demi mêlé tombe du bon
    /// côté du seuil que le nuanceur applique.
    #[test]
    fn le_fond_s_en_va_et_la_feuille_reste() {
        let cut = cut(&painted());
        assert_eq!(at(&cut, 0, 0)[3], 0, "le fond est resté opaque");
        assert_eq!(at(&cut, 4, 4)[3], 255, "la feuille est devenue transparente");
        let edge = at(&cut, 2, 2)[3];
        assert!(edge > 128, "le bord tombe sous le seuil : {edge}");
        assert!(edge < 255, "le bord est plein, il n'y a plus de dégradé");
    }

    /// Un fond magenta **délavé** détoure quand même : c'est le cas de
    /// l'image de touffe d'herbe, sortie sur un rose à 189, 98, 158, dont
    /// l'herbe n'est qu'à cent vingt. Aux seuils écrits pour un magenta plein,
    /// la touffe entière serait ressortie à trois quarts d'opacité.
    #[test]
    fn un_fond_delave_detoure_quand_meme() {
        let (w, h) = (8u32, 8u32);
        let pale = [189u8, 98, 158];
        let grass = [110u8, 130, 70];
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let c = match (x, y) {
                    (2..=5, 2..=5) => grass,
                    _ => pale,
                };
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        let cut = cut(&Picture { rgba, width: w, height: h });
        assert_eq!(at(&cut, 0, 0)[3], 0, "le fond délavé est resté");
        let leaf = at(&cut, 2, 2)[3];
        assert_eq!(leaf, 255, "l'herbe est ressortie transparente : {leaf}");
    }

    /// Ce que le liseré rose coûtait : le bord garde la couleur de la feuille
    /// et non celle du fond.
    #[test]
    fn le_bord_ne_garde_pas_la_couleur_du_fond() {
        let cut = cut(&painted());
        let [r, g, b, _] = at(&cut, 2, 2);
        assert!(g > r && g > b, "le bord tire sur le magenta : {r},{g},{b}");
        // La couleur retrouvée est celle de la feuille, à la précision de
        // l'entier près.
        for (found, want) in [r, g, b].iter().zip([120u8, 180, 60]) {
            assert!(found.abs_diff(want) < 12, "{r},{g},{b} au lieu de 120,180,60");
        }
    }

    /// Le vide autour de la feuille porte sa couleur, pour que
    /// l'échantillonneur n'aille pas chercher du magenta au bord.
    #[test]
    fn la_couleur_deborde_dans_le_vide() {
        let cut = cut(&painted());
        let [r, g, b, a] = at(&cut, 1, 1);
        assert_eq!(a, 0, "le vide est devenu visible");
        assert!(g > r && g > b, "le vide est resté magenta : {r},{g},{b}");
    }

    /// Un carrelage dont les bords ne se rejoignent pas est recousu, et ce
    /// qui en sort se rejoint.
    #[test]
    fn un_carrelage_est_recousu() {
        // Un dégradé du noir au blanc de haut en bas : le bas ne continue pas
        // du tout le haut, et deux rangées voisines se ressemblent beaucoup.
        let (w, h) = (48u32, 48u32);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let v = (y * 255 / (h - 1)) as u8;
                let n = ((x * 37 + y * 11) % 24) as u8;
                rgba.extend_from_slice(&[v.saturating_add(n), v, v.saturating_sub(n), 255]);
            }
        }
        let raw = Picture { rgba, width: w, height: h };
        let before = seam(&raw, Axis::Down);
        assert!(before > JOINED, "le carrelage d'essai se raccorde déjà : {before}");

        let sewn = tile(raw);
        let after = seam(&sewn, Axis::Down);
        assert!(after <= JOINED, "le raccord vaut encore {after} fois le grain");
        assert!(sewn.height < h, "l'image n'a pas rétréci, donc rien n'a été replié");
        assert_eq!(sewn.width, w, "on a replié un axe qui se raccordait déjà");
    }

    /// Un carrelage qui se raccorde déjà n'est pas touché : le recoudre ne
    /// ferait qu'y poser une bande floue.
    #[test]
    fn un_carrelage_qui_se_raccorde_est_laisse_tranquille() {
        let (w, h) = (48u32, 48u32);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                // Un damier, donc périodique dans les deux sens.
                let v = if (x / 6 + y / 6) % 2 == 0 { 40u8 } else { 210 };
                rgba.extend_from_slice(&[v, v, v, 255]);
            }
        }
        let before = rgba.clone();
        let sewn = tile(Picture { rgba, width: w, height: h });
        assert_eq!((sewn.width, sewn.height), (w, h));
        assert_eq!(sewn.rgba, before);
    }

    /// Le vide des bords s'en va : c'est ce qui colle la feuille à sa
    /// brindille au lieu de la laisser flotter quelques pour cent plus haut.
    #[test]
    fn le_vide_des_bords_est_retire() {
        // Un dessin étroit au milieu d'un grand carré de fond, comme en rend
        // un générateur qui cadre large.
        let (w, h) = (32u32, 32u32);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let drawn = (10..=21).contains(&x) && (6..=25).contains(&y);
                let c = if drawn { [120u8, 180, 60] } else { KEY };
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        let cut = cut(&Picture { rgba, width: w, height: h });
        assert_eq!((cut.width, cut.height), (12 + 2 * MARGIN, 20 + 2 * MARGIN));
        // Le dessin touche le bord de l'image, à la marge près.
        let drawn_at = |x: u32, y: u32| at(&cut, x, y)[3] >= DRAWN;
        assert!(drawn_at(cut.width / 2, MARGIN), "le haut n'a pas été taillé");
        assert!(drawn_at(cut.width / 2, cut.height - 1 - MARGIN), "le bas n'a pas été taillé");
        assert!(!drawn_at(cut.width / 2, 0), "la marge a été mangée");
    }

    /// Le fond est celui de l'image, et non celui qu'on avait demandé.
    #[test]
    fn le_fond_est_lu_sur_l_image() {
        assert_eq!(background(&painted()), KEY);
        // Un aplat qui a dérivé, comme en rend un générateur d'images.
        let mut drifted = painted();
        for p in drifted.rgba.chunks_exact_mut(4) {
            if [p[0], p[1], p[2]] == KEY {
                p[0] = 248;
                p[1] = 50;
                p[2] = 247;
            }
        }
        assert_eq!(background(&drifted), [248, 50, 247]);
        // Les coordonnées sont celles de l'image taillée, qui n'a plus la
        // taille de celle qu'on lui a donnée — voir [`trim`].
        let cut = cut(&drifted);
        assert_eq!(at(&cut, 0, 0)[3], 0, "le fond qui a dérivé est resté");
        let middle = at(&cut, cut.width / 2, cut.height / 2);
        assert_eq!(middle[3], 255, "la feuille a été mangée");
    }

    /// Une fleur rose sur un vert pur : le vert s'en va, le rose reste, et ni
    /// le bord ni le bois ne gardent de vert.
    #[test]
    fn une_fleur_rose_se_detoure_du_vert() {
        let (w, h) = (8u32, 8u32);
        let fond = [30u8, 215, 25];
        let (rose, bois) = ([245u8, 200, 215], [70u8, 40, 40]);
        let mut rgba = Vec::new();
        for y in 0..h {
            for x in 0..w {
                let c = match (x, y) {
                    (3..=4, 3) => rose,
                    (3..=4, 4) => bois,
                    (2..=5, 2..=5) => [
                        ((rose[0] as u16 + fond[0] as u16) / 2) as u8,
                        ((rose[1] as u16 + fond[1] as u16) / 2) as u8,
                        ((rose[2] as u16 + fond[2] as u16) / 2) as u8,
                    ],
                    _ => fond,
                };
                rgba.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
        }
        let flower = Picture { rgba, width: w, height: h };
        assert_eq!(background(&flower), fond);
        let cut = cut(&flower);
        assert_eq!(at(&cut, 0, 0)[3], 0, "le fond vert est resté");
        let (cx, cy) = (cut.width / 2, cut.height / 2);
        let petal = at(&cut, cx, cy - 1);
        assert_eq!(petal, [rose[0], rose[1], rose[2], 255], "le rose a été touché");
        let wood = at(&cut, cx, cy);
        // Le bois sombre est plus près du vert que le pétale : il n'est pas
        // pleinement opaque, mais il passe le seuil du nuanceur — voir
        // [`DRAWN`] —, et c'est ce qui se voit.
        assert_eq!(&wood[..3], &bois[..], "le bois a été touché");
        assert!(wood[3] >= DRAWN, "le bois a été percé : {wood:?}");
        // Ce qui se dessine, même à peine : le vide lointain, hors de portée
        // de l'étalement — voir [`SPREAD`] —, n'est jamais lu.
        for p in cut.rgba.chunks_exact(4).filter(|p| p[3] > 0) {
            assert!(lean(p, true) < 0, "du vert est resté : {p:?}");
        }
    }

    /// Une image sans fond à retirer garde le fond qu'on avait demandé, donc
    /// ne se fait pas manger sa propre couleur.
    #[test]
    fn une_image_sans_fond_garde_sa_couleur() {
        let green = Picture {
            rgba: vec![60, 140, 50, 255].repeat(64),
            width: 8,
            height: 8,
        };
        assert_eq!(background(&green), KEY);
        let cut = cut(&green);
        assert!(cut.rgba.chunks_exact(4).all(|p| p[3] == 255), "une image pleine a été trouée");
    }

    /// Une image qui porte déjà sa transparence n'est pas détourée une
    /// seconde fois : ce serait rendre opaque tout ce qui n'est pas
    /// exactement magenta.
    #[test]
    fn une_image_deja_detouree_garde_son_opacite() {
        let mut ready = painted();
        for (i, p) in ready.rgba.chunks_exact_mut(4).enumerate() {
            p[3] = if i % 2 == 0 { 0 } else { 200 };
        }
        let cut = cut(&ready);
        for (before, after) in ready.rgba.chunks_exact(4).zip(cut.rgba.chunks_exact(4)) {
            assert_eq!(before[3], after[3], "l'opacité a été refaite");
        }
    }
}
