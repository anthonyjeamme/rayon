//! L'albédo directionnel du lobe GGX — la table de Kulla-Conty.
//!
//! GGX « simple diffusion » a un défaut connu : un rayon qui rebondit
//! d'une micro-facette à l'autre n'est compté qu'une fois. Sur une
//! surface rugueuse, jusqu'à 40 % de l'énergie disparaît ainsi — notre
//! four spéculaire le mesure (rendement 0,60 sur la scène).
//!
//! La compensation (Kulla-Conty 2017, Turquin 2019) a besoin de savoir
//! COMBIEN le lobe simple renvoie pour chaque angle de vue et chaque
//! rugosité : c'est l'albédo directionnel E(μ, r), qu'on précalcule ici
//! par Monte-Carlo — exactement l'estimateur du shader (échantillonnage
//! VNDF, poids G2/G1, Fresnel à 1), donc la table mesure PRÉCISÉMENT ce
//! que notre code perd, pas ce qu'un papier suppose.
//!
//! Le shader multiplie ensuite le lobe par `1 + F·(1/E − 1)` : à F = 1
//! le four remonte à 1 exactement ; à F faible, la compensation s'éteint
//! avec lui (chaque rebond interne supplémentaire paie ≈ F).

/// Côté de la table carrée : (angle de vue μ) × (rugosité r).
pub const LUT_SIZE: usize = 32;

/// Le même PCG que le shader : déterminisme total, table reproductible.
fn pcg_next(state: &mut u32) -> u32 {
    *state = state.wrapping_mul(747_796_405).wrapping_add(2_891_336_453);
    let word = ((*state >> ((*state >> 28) + 4)) ^ *state).wrapping_mul(277_803_737);
    (word >> 22) ^ word
}

fn rand(state: &mut u32) -> f32 {
    pcg_next(state) as f32 * (1.0 / 4_294_967_296.0)
}

/// Miroir exact de `smith_lambda` du shader.
fn smith_lambda(z: f32, alpha: f32) -> f32 {
    let cos2 = z * z;
    let sin2 = (1.0 - cos2).max(0.0);
    let tan2 = sin2 / cos2.max(1e-8);
    0.5 * (-1.0 + (1.0 + alpha * alpha * tan2).sqrt())
}

/// Miroir exact de `sample_ggx_vndf` du shader (Heitz 2018), en espace
/// tangent, pour une vue dans le plan xz.
fn sample_vndf(ve: [f32; 3], alpha: f32, u1: f32, u2: f32) -> [f32; 3] {
    let vh = normalize([alpha * ve[0], alpha * ve[1], ve[2]]);
    let lensq = vh[0] * vh[0] + vh[1] * vh[1];
    let t1 = if lensq > 1e-12 {
        let inv = 1.0 / lensq.sqrt();
        [-vh[1] * inv, vh[0] * inv, 0.0]
    } else {
        [1.0, 0.0, 0.0]
    };
    let t2 = cross(vh, t1);
    let r = u1.sqrt();
    let phi = std::f32::consts::TAU * u2;
    let p1 = r * phi.cos();
    let mut p2 = r * phi.sin();
    let s = 0.5 * (1.0 + vh[2]);
    p2 = (1.0 - s) * (1.0 - p1 * p1).max(0.0).sqrt() + s * p2;
    let z = (1.0 - p1 * p1 - p2 * p2).max(0.0).sqrt();
    let nh = [
        p1 * t1[0] + p2 * t2[0] + z * vh[0],
        p1 * t1[1] + p2 * t2[1] + z * vh[1],
        p1 * t1[2] + p2 * t2[2] + z * vh[2],
    ];
    normalize([alpha * nh[0], alpha * nh[1], nh[2].max(1e-6)])
}

fn normalize(v: [f32; 3]) -> [f32; 3] {
    let l = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / l, v[1] / l, v[2] / l]
}

fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn reflect(i: [f32; 3], n: [f32; 3]) -> [f32; 3] {
    let d = 2.0 * (i[0] * n[0] + i[1] * n[1] + i[2] * n[2]);
    [i[0] - d * n[0], i[1] - d * n[1], i[2] - d * n[2]]
}

/// L'albédo directionnel du lobe mono-rebond pour une vue d'inclinaison
/// `mu` (= cos θ) et une rugosité `rough`, estimé par Monte-Carlo.
pub fn directional_albedo(mu: f32, rough: f32, samples: u32) -> f32 {
    let alpha = (rough * rough).max(1e-3);
    let mu = mu.clamp(1e-3, 1.0);
    let ve = [(1.0 - mu * mu).max(0.0).sqrt(), 0.0, mu];
    let mut state: u32 = 0x9e37_79b9 ^ ((mu * 4096.0) as u32) ^ (((rough * 4096.0) as u32) << 12);
    let mut sum = 0.0f64;
    for _ in 0..samples {
        let h = sample_vndf(ve, alpha, rand(&mut state), rand(&mut state));
        let l = reflect([-ve[0], -ve[1], -ve[2]], h);
        if l[2] <= 0.0 {
            continue; // réfléchi sous la surface : énergie perdue, comptée 0
        }
        let lam_v = smith_lambda(ve[2], alpha);
        let lam_l = smith_lambda(l[2], alpha);
        sum += ((1.0 + lam_v) / (1.0 + lam_v + lam_l)) as f64;
    }
    (sum / samples as f64) as f32
}

/// La table complète, ligne par ligne : `lut[r][s]`, aux CENTRES des
/// texels. L'axe horizontal n'est PAS μ mais s = √μ : E(μ) plonge et se
/// courbe au RASANT (μ → 0), et c'est exactement là qu'une esplanade vue
/// au ras du sol échantillonne la table. Sur un axe μ linéaire, la corde
/// bilinéaire passe SOUS la courbe (fonction concave) : E sous-estimée,
/// 1/E sur-compensé — le four spéculaire montait à 1,036 sur la scène
/// nocturne. L'axe en √μ dépense la moitié des texels sous μ = 0,25 et
/// aplanit la courbe interpolée. Le shader lit avec le même √ (ggx_energy).
/// Les texels vont de BORD À BORD : le premier échantillonne exactement
/// μ = 0 (resp. r = 0), le dernier exactement 1 — sinon le clamp du bord
/// rejoue l'erreur qu'on vient de chasser (4,4 % mesurés à μ = 1, r ≈ 1
/// avec des centres de texels décalés d'un demi-pas).
pub fn energy_lut(samples_per_cell: u32) -> Vec<f32> {
    let mut lut = Vec::with_capacity(LUT_SIZE * LUT_SIZE);
    for ir in 0..LUT_SIZE {
        let rough = ir as f32 / (LUT_SIZE - 1) as f32;
        for is in 0..LUT_SIZE {
            let s = is as f32 / (LUT_SIZE - 1) as f32;
            lut.push(directional_albedo(s * s, rough, samples_per_cell));
        }
    }
    lut
}

/// La lecture du shader, au bit près : bilinéaire aux centres de texels,
/// axe √μ, bords clampés. Sert au diagnostic d'erreur ci-dessous — si le
/// shader change, changer ICI aussi.
pub fn lut_lookup(lut: &[f32], mu: f32, rough: f32) -> f32 {
    let n = (LUT_SIZE - 1) as f32;
    let fx = mu.clamp(0.0, 1.0).sqrt() * n;
    let fy = rough.clamp(0.0, 1.0) * n;
    let x0 = (fx.floor() as i32).clamp(0, LUT_SIZE as i32 - 1);
    let y0 = (fy.floor() as i32).clamp(0, LUT_SIZE as i32 - 1);
    let x1 = (x0 + 1).min(LUT_SIZE as i32 - 1);
    let y1 = (y0 + 1).min(LUT_SIZE as i32 - 1);
    let tx = (fx - x0 as f32).clamp(0.0, 1.0);
    let ty = (fy - y0 as f32).clamp(0.0, 1.0);
    let at = |x: i32, y: i32| lut[y as usize * LUT_SIZE + x as usize];
    let top = at(x0, y0) * (1.0 - tx) + at(x1, y0) * tx;
    let bot = at(x0, y1) * (1.0 - tx) + at(x1, y1) * tx;
    top * (1.0 - ty) + bot * ty
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Un miroir lisse ne perd RIEN : E ≈ 1 partout.
    #[test]
    fn surface_lisse_conserve_tout() {
        for mu in [0.2, 0.5, 1.0] {
            let e = directional_albedo(mu, 0.05, 4096);
            assert!(
                e > 0.98,
                "à rugosité 0,05 et μ = {mu}, E = {e} — un quasi-miroir ne doit rien perdre"
            );
        }
    }

    /// Plus c'est rugueux, plus le mono-rebond perd — et jamais plus de
    /// la moitié aux rugosités de nos matériaux.
    #[test]
    fn la_perte_croit_avec_la_rugosite() {
        let e_low = directional_albedo(0.7, 0.2, 4096);
        let e_mid = directional_albedo(0.7, 0.55, 4096);
        let e_high = directional_albedo(0.7, 0.9, 4096);
        assert!(e_low > e_mid && e_mid > e_high, "{e_low} > {e_mid} > {e_high} attendu");
        // Les courbes publiées (Kulla-Conty) descendent vers ~0,45 aux
        // fortes rugosités : 0,48 mesuré ici est dans le rang.
        assert!(e_high > 0.40 && e_high < 0.75, "E(0,7, 0,9) = {e_high} hors plage plausible");
    }

    /// Toute la table vit dans (0, 1] : le lobe ne peut ni créer de
    /// l'énergie ni tomber à zéro.
    #[test]
    fn la_table_est_bornee() {
        for e in energy_lut(256) {
            assert!(e > 0.0 && e <= 1.0 + 1e-4, "E = {e} hors de (0, 1]");
        }
    }

    /// L'erreur d'INTERPOLATION de la table, mesurée contre la vérité
    /// Monte-Carlo sur une grille serrée. C'est elle qui fait dériver le
    /// four spéculaire : une compensation 1/E amplifie chaque pour-cent
    /// d'erreur de E. Le pire cas est le RASANT (μ petit), là où E se
    /// courbe — c'est pour lui que l'axe est en √μ. On borne l'erreur de
    /// compensation à 3 % partout au-dessus de μ = 0,02.
    #[test]
    fn l_interpolation_de_la_table_est_fidele() {
        let lut = energy_lut(4096);
        let mut worst = 0.0f32;
        let mut worst_at = (0.0f32, 0.0f32);
        for imu in 0..40 {
            // Grille serrée au rasant, ENTRE les centres de texels.
            let mu = 0.02 + (imu as f32 / 39.0).powi(2) * 0.98;
            for ir in 0..10 {
                let rough = 0.05 + ir as f32 / 9.0 * 0.9;
                let truth = directional_albedo(mu, rough, 32_768);
                let approx = lut_lookup(&lut, mu, rough);
                // L'erreur qui compte est celle de la COMPENSATION 1/E.
                let err = (truth / approx - 1.0).abs();
                if err > worst {
                    worst = err;
                    worst_at = (mu, rough);
                }
            }
        }
        eprintln!(
            "pire erreur de compensation : {:.2} % à (μ = {:.3}, r = {:.2})",
            worst * 100.0,
            worst_at.0,
            worst_at.1
        );
        assert!(
            worst < 0.03,
            "l'interpolation de la table dévie de {:.2} % à (μ = {:.3}, r = {:.2}) — \
             le four spéculaire dérivera d'autant",
            worst * 100.0,
            worst_at.0,
            worst_at.1
        );
    }
}
